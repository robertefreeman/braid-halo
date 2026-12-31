//! MP4 (H.264 + AAC-LC) output for the DITTO avatar pipeline.
//!
//! Pure Rust: `rusty_h264-encoder` for video, `rusty_aac` for audio, and a
//! hand-rolled ISO-BMFF muxer. No ffmpeg, no C, no FFI, no assembler.
//!
//! The muxer is deliberately small but correct on the three things a player
//! actually needs from a talking-head clip:
//!
//! * **faststart** — `moov` before `mdat`, so a browser can start playing
//!   before the whole file has arrived;
//! * **`colr` (nclx)** — the H.264 SPS carries no VUI, so the colour matrix is
//!   signalled in the container (BT.709 limited range, which is what the
//!   RGB→I420 conversion below produces);
//! * **audio edit list** — trims the AAC encoder's priming samples so audio
//!   lands on the same timeline as the video instead of one frame late.

use rusty_aac::{AacEncoder, AacEncoderConfig};
use rusty_h264_common::YuvFrame;
use rusty_h264_encoder::{Encoder, EncoderConfig, Preset};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

/// Encoder + muxer settings. `width`/`height` are the composited frame size;
/// odd sizes are cropped by one pixel to satisfy 4:2:0.
#[derive(Clone, Debug)]
pub struct Mp4Options {
    pub width: usize,
    pub height: usize,
    /// Frame rate. DITTO emits one frame per 640 samples at 16 kHz, i.e. 25 fps.
    pub fps: f64,
    /// Fixed quantiser (0..=51). Lower is better quality and bigger files.
    pub qp: u8,
    /// Maximum frames between IDR pictures.
    pub gop: u32,
    /// AAC target bitrate; `None` picks 96 kbps mono / 128 kbps stereo.
    pub aac_bitrate_bps: Option<u32>,
}

impl Mp4Options {
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            fps: 25.0,
            qp: 23,
            // 5 s between IDR pictures. Each IDR costs ~150 KB on a detailed
            // portrait, so a 2 s GOP nearly doubles the file for little gain
            // in a clip that is usually played start to finish.
            gop: 125,
            aac_bitrate_bps: None,
        }
    }
}

/// Interleaved PCM in [-1, 1] at its original rate and channel count.
pub struct Mp4Audio {
    pub sample_rate: u32,
    pub channels: u16,
    pub interleaved: Vec<f32>,
}

/// Streaming MP4 writer: push composited RGB24 frames, then `finish()`.
pub struct Mp4Writer {
    opts: Mp4Options,
    enc: Encoder,
    width: usize,
    height: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    samples: Vec<Vec<u8>>,
    video_bytes: usize,
    keyframes: Vec<u32>,
    sps: Option<Vec<u8>>,
    pps: Option<Vec<u8>>,
    audio_sample_rate: u32,
    audio_channels: u16,
    /// AAC encoding runs on its own thread from `new()` so it overlaps video
    /// encoding instead of serialising after the H.264 flush in `finish()`.
    aac: Option<JoinHandle<Result<(Vec<Vec<u8>>, Vec<u8>, u32, u32, u32), String>>>,
    aac_stop: Arc<AtomicBool>,
    frames_pushed: usize,
}

impl Mp4Writer {
    pub fn new(opts: Mp4Options, audio: Mp4Audio) -> Result<Self, String> {
        let width = opts.width & !1;
        let height = opts.height & !1;
        if width < 16 || height < 16 {
            return Err(format!(
                "mp4 output needs at least 16x16 even dimensions, got {}x{}",
                opts.width, opts.height
            ));
        }
        if opts.fps <= 0.0 || !opts.fps.is_finite() {
            return Err(format!("mp4 output needs a positive fps, got {}", opts.fps));
        }
        if audio.sample_rate == 0 {
            return Err("mp4 output needs a non-zero audio sample rate".into());
        }
        if audio.channels == 0 || audio.channels > 2 {
            return Err(format!(
                "mp4 output supports mono or stereo audio, got {} channels",
                audio.channels
            ));
        }

        let mut cfg = EncoderConfig::new(width, height);
        cfg.framerate = opts.fps as f32;
        cfg.gop_size = opts.gop.max(1);
        cfg.bframes = 0;
        cfg.qp = opts.qp.min(51);
        cfg.preset = Preset::Balanced;
        // Bounded per-job CPU memory: no full GOP of raw lookahead frames.
        cfg.lookahead = 0;
        cfg.mbtree = false;
        cfg.level_idc = 40;
        let enc = Encoder::new(cfg).map_err(|e| format!("h264 encoder init failed: {e}"))?;

        // Start AAC now, on its own thread, so it overlaps the video encode
        // (and, in a job, GPU rendering) instead of running serially in
        // `finish()`. The encode loop is unchanged; only its timing moves.
        let aac_stop = Arc::new(AtomicBool::new(false));
        let aac_stop_t = aac_stop.clone();
        let audio_sample_rate = audio.sample_rate;
        let audio_channels = audio.channels;
        let aac_bitrate = opts.aac_bitrate_bps;
        let aac = thread::spawn(move || encode_aac(audio, aac_bitrate, &aac_stop_t));

        Ok(Self {
            opts,
            enc,
            width,
            height,
            y: Vec::new(),
            u: Vec::new(),
            v: Vec::new(),
            samples: Vec::new(),
            video_bytes: 0,
            keyframes: Vec::new(),
            sps: None,
            pps: None,
            audio_sample_rate,
            audio_channels,
            aac: Some(aac),
            aac_stop,
            frames_pushed: 0,
        })
    }

    /// Frames accepted so far (useful for job progress).
    pub fn frames_pushed(&self) -> usize {
        self.frames_pushed
    }

    /// Feed one composited RGB24 frame (`opts.width * opts.height * 3` bytes).
    ///
    /// Frames must arrive in presentation order — the encoder is inter-frame.
    pub fn push_rgb24(&mut self, rgb: &[u8]) -> Result<(), String> {
        let expected = self.opts.width * self.opts.height * 3;
        if rgb.len() != expected {
            return Err(format!(
                "rgb24 frame is {} bytes, expected {} ({}x{})",
                rgb.len(),
                expected,
                self.opts.width,
                self.opts.height
            ));
        }
        rgb24_to_i420_bt709(
            rgb,
            self.opts.width,
            self.opts.height,
            self.width,
            self.height,
            &mut self.y,
            &mut self.u,
            &mut self.v,
        );
        let frame = YuvFrame {
            width: self.width,
            height: self.height,
            y: std::mem::take(&mut self.y),
            u: std::mem::take(&mut self.u),
            v: std::mem::take(&mut self.v),
        };
        let encoded = self
            .enc
            .try_encode(&frame)
            .map_err(|e| format!("h264 encode failed: {e}"))?;
        // Recycle the planes for the next frame instead of reallocating 1.3 MB each time.
        self.y = frame.y;
        self.u = frame.u;
        self.v = frame.v;
        self.absorb(&encoded)?;
        self.frames_pushed += 1;
        Ok(())
    }

    /// Flush the encoder, encode the audio and return the finished MP4.
    pub fn finish(mut self) -> Result<Vec<u8>, String> {
        let tail = self
            .enc
            .try_flush()
            .map_err(|e| format!("h264 flush failed: {e}"))?;
        self.absorb(&tail)?;
        if self.samples.is_empty() || self.samples.len() != self.frames_pushed {
            return Err("H.264 output frame count did not match the input".into());
        }
        let sps = self
            .sps
            .take()
            .ok_or_else(|| "h264 stream carried no SPS".to_string())?;
        let pps = self
            .pps
            .take()
            .ok_or_else(|| "h264 stream carried no PPS".to_string())?;

        let handle = self
            .aac
            .take()
            .ok_or_else(|| "aac encode thread was already joined".to_string())?;
        let (aac_samples, asc, priming, padding, bitrate) = match handle.join() {
            Ok(Ok(res)) => res,
            Ok(Err(e)) => return Err(e),
            Err(_) => return Err("aac encode thread panicked".into()),
        };

        let video = VideoTrack {
            width: self.width as u32,
            height: self.height as u32,
            fps: self.opts.fps,
            samples: std::mem::take(&mut self.samples),
            keyframes: std::mem::take(&mut self.keyframes),
            sps,
            pps,
        };
        let audio = AudioTrack {
            sample_rate: self.audio_sample_rate,
            channels: self.audio_channels,
            samples: aac_samples,
            asc,
            priming,
            padding,
            avg_bitrate: bitrate,
        };
        build_mp4(&video, &audio)
    }

    /// Split an Annex-B buffer into access units and store each as an AVCC sample.
    ///
    /// The encoder emits several access units per call (lookahead), so this
    /// cannot assume one call == one frame. SPS/PPS go to `avcC`, AUD is
    /// dropped, everything else (slices, SEI) stays in the sample.
    fn absorb(&mut self, buf: &[u8]) -> Result<(), String> {
        if buf.is_empty() {
            return Ok(());
        }
        let mut cur: Vec<u8> = Vec::new();
        let mut cur_has_vcl = false;
        let mut cur_is_key = false;
        for nal in parse_annexb(buf) {
            let is_vcl = nal.ty == 1 || nal.ty == 5;
            if is_vcl && cur_has_vcl {
                self.push_sample(&mut cur, cur_is_key);
                cur_has_vcl = false;
                cur_is_key = false;
            }
            match nal.ty {
                7 => {
                    if self.sps.is_none() {
                        self.sps = Some(nal.raw.to_vec());
                    }
                    continue;
                }
                8 => {
                    if self.pps.is_none() {
                        self.pps = Some(nal.raw.to_vec());
                    }
                    continue;
                }
                9 => continue, // access unit delimiter
                _ => {}
            }
            if is_vcl {
                cur_has_vcl = true;
                if nal.ty == 5 {
                    cur_is_key = true;
                }
            }
            cur.extend_from_slice(&(nal.raw.len() as u32).to_be_bytes());
            cur.extend_from_slice(nal.raw);
        }
        if cur_has_vcl {
            self.push_sample(&mut cur, cur_is_key);
        }
        if self.video_bytes > 32 * 1024 * 1024 {
            return Err("MP4 video exceeds 32 MiB; submit a shorter clip".into());
        }
        Ok(())
    }

    fn push_sample(&mut self, cur: &mut Vec<u8>, is_key: bool) {
        if cur.is_empty() {
            return;
        }
        if is_key {
            self.keyframes.push((self.samples.len() + 1) as u32);
        }
        self.video_bytes += cur.len();
        self.samples.push(std::mem::take(cur));
    }
}

impl Drop for Mp4Writer {
    fn drop(&mut self) {
        // Dropped without `finish()` (e.g. a cancelled job): ask the AAC
        // thread to stop at the next chunk instead of encoding the whole
        // clip detached. `finish()` takes the handle first, so a joined
        // thread is never signalled here.
        if self.aac.is_some() {
            self.aac_stop.store(true, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------------------
// Annex-B parsing
// ---------------------------------------------------------------------------

struct Nal<'a> {
    ty: u8,
    /// NAL unit bytes including the one-byte header, start code excluded.
    raw: &'a [u8],
}

fn parse_annexb(buf: &[u8]) -> Vec<Nal<'_>> {
    let mut starts: Vec<(usize, usize)> = Vec::new(); // (start-code offset, header offset)
    let mut i = 0usize;
    while i + 2 < buf.len() {
        if buf[i] == 0 && buf[i + 1] == 0 && buf[i + 2] == 1 {
            if i > 0 && buf[i - 1] == 0 {
                starts.push((i - 1, i + 3));
            } else {
                starts.push((i, i + 3));
            }
            i += 3;
        } else {
            i += 1;
        }
    }
    let mut out = Vec::with_capacity(starts.len());
    for (k, &(_, hdr)) in starts.iter().enumerate() {
        let end = starts.get(k + 1).map(|s| s.0).unwrap_or(buf.len());
        if hdr >= end {
            continue;
        }
        let mut raw_end = end;
        while raw_end > hdr && buf[raw_end - 1] == 0 {
            raw_end -= 1;
        }
        if raw_end <= hdr {
            continue;
        }
        out.push(Nal {
            ty: buf[hdr] & 0x1F,
            raw: &buf[hdr..raw_end],
        });
    }
    out
}

// ---------------------------------------------------------------------------
// RGB24 -> I420 (BT.709, limited range)
// ---------------------------------------------------------------------------

// 16.16 fixed-point BT.709 limited-range coefficients.
const Y_R: i32 = 11966;
const Y_G: i32 = 40254;
const Y_B: i32 = 4064;
const CB_R: i32 = -6594;
const CB_G: i32 = -22189;
const CB_B: i32 = 28786;
const CR_R: i32 = 28786;
const CR_G: i32 = -26145;
const CR_B: i32 = -2640;

/// Convert `src_w x src_h` RGB24 into planar I420 of `dst_w x dst_h` (the
/// even-cropped size), reusing the output vectors.
///
/// Chroma is a 2x2 box average, which is what a 4:2:0 player expects.
fn rgb24_to_i420_bt709(
    rgb: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    y: &mut Vec<u8>,
    u: &mut Vec<u8>,
    v: &mut Vec<u8>,
) {
    debug_assert!(src_w >= dst_w && src_h >= dst_h, "crop must be a subset");
    let cw = dst_w / 2;
    let ch = dst_h / 2;
    y.clear();
    u.clear();
    v.clear();
    y.resize(dst_w * dst_h, 16);
    u.resize(cw * ch, 128);
    v.resize(cw * ch, 128);

    for j in 0..dst_h {
        let row = j * src_w * 3;
        let yrow = j * dst_w;
        for i in 0..dst_w {
            let o = row + i * 3;
            let (r, g, b) = (rgb[o] as i32, rgb[o + 1] as i32, rgb[o + 2] as i32);
            y[yrow + i] = (16 + ((Y_R * r + Y_G * g + Y_B * b + 32768) >> 16)).clamp(16, 235) as u8;
        }
    }

    for cj in 0..ch {
        let r0 = (cj * 2) * src_w * 3;
        let r1 = (cj * 2 + 1) * src_w * 3;
        for ci in 0..cw {
            let o0 = r0 + ci * 6;
            let o1 = r1 + ci * 6;
            let r = (rgb[o0] as i32 + rgb[o0 + 3] as i32 + rgb[o1] as i32 + rgb[o1 + 3] as i32 + 2) >> 2;
            let g = (rgb[o0 + 1] as i32
                + rgb[o0 + 4] as i32
                + rgb[o1 + 1] as i32
                + rgb[o1 + 4] as i32
                + 2)
                >> 2;
            let b = (rgb[o0 + 2] as i32
                + rgb[o0 + 5] as i32
                + rgb[o1 + 2] as i32
                + rgb[o1 + 5] as i32
                + 2)
                >> 2;
            let idx = cj * cw + ci;
            u[idx] = (128 + ((CB_R * r + CB_G * g + CB_B * b + 32768) >> 16)).clamp(16, 240) as u8;
            v[idx] = (128 + ((CR_R * r + CR_G * g + CR_B * b + 32768) >> 16)).clamp(16, 240) as u8;
        }
    }
}

// ---------------------------------------------------------------------------
// AAC-LC
// ---------------------------------------------------------------------------

fn encode_aac(
    audio: Mp4Audio,
    bitrate_bps: Option<u32>,
    stop: &AtomicBool,
) -> Result<(Vec<Vec<u8>>, Vec<u8>, u32, u32, u32), String> {
    let bitrate = bitrate_bps.unwrap_or(if audio.channels > 1 { 128_000 } else { 96_000 });
    let mut enc = AacEncoder::new(AacEncoderConfig {
        bitrate_bps: bitrate,
        ..Default::default()
    });
    // Encode as PCM arrives so memory stays flat however long the clip is.
    enc.set_streaming(true);
    let mut samples = Vec::new();
    for chunk in audio.interleaved.chunks(4096 * usize::from(audio.channels)) {
        if stop.load(Ordering::Relaxed) {
            return Err("aac encode cancelled".into());
        }
        enc.push_pcm(chunk, audio.channels, audio.sample_rate)
            .map_err(|e| format!("aac encode failed: {e}"))?;
        loop {
            match enc.next_packet() {
                Ok(p) => samples.push(p.data),
                Err(rusty_aac::Error::Again) => break,
                Err(e) => return Err(format!("aac encode failed: {e:?}")),
            }
        }
    }
    enc.finish();
    loop {
        match enc.next_packet() {
            Ok(p) => samples.push(p.data),
            Err(rusty_aac::Error::Eof) => break,
            Err(e) => return Err(format!("aac encode failed: {e:?}")),
        }
    }
    if samples.is_empty() {
        return Err("aac encoder produced no packets".into());
    }
    let asc = rusty_aac::audio_specific_config_bytes(audio.sample_rate, audio.channels);
    Ok((
        samples,
        asc,
        enc.priming_samples(),
        enc.padding_samples().unwrap_or(0),
        bitrate,
    ))
}

// ---------------------------------------------------------------------------
// ISO-BMFF muxer
// ---------------------------------------------------------------------------

struct VideoTrack {
    width: u32,
    height: u32,
    fps: f64,
    samples: Vec<Vec<u8>>,
    keyframes: Vec<u32>,
    sps: Vec<u8>,
    pps: Vec<u8>,
}

struct AudioTrack {
    sample_rate: u32,
    channels: u16,
    samples: Vec<Vec<u8>>,
    asc: Vec<u8>,
    /// Encoder delay at the head of the stream, trimmed by the edit list.
    priming: u32,
    /// Encoder padding at the tail, excluded from the edit list duration.
    padding: u32,
    avg_bitrate: u32,
}

const MOVIE_TIMESCALE: u32 = 1000;
const VIDEO_TIMESCALE: u32 = 90_000;
const AAC_FRAME_SAMPLES: u32 = 1024;

fn push_box(out: &mut Vec<u8>, fourcc: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    out.extend_from_slice(fourcc);
    out.extend_from_slice(payload);
}

fn push_full_box(out: &mut Vec<u8>, fourcc: &[u8; 4], version: u8, flags: u32, payload: &[u8]) {
    let mut p = Vec::with_capacity(4 + payload.len());
    p.push(version);
    p.extend_from_slice(&flags.to_be_bytes()[1..]);
    p.extend_from_slice(payload);
    push_box(out, fourcc, &p);
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_matrix(out: &mut Vec<u8>) {
    for m in [
        0x0001_0000u32,
        0,
        0,
        0,
        0x0001_0000,
        0,
        0,
        0,
        0x4000_0000,
    ] {
        push_u32(out, m);
    }
}

fn push_descriptor(out: &mut Vec<u8>, tag: u8, payload: &[u8]) {
    out.push(tag);
    // Expandable length, 7 bits per byte, high bit = "more bytes".
    let mut len = payload.len();
    let mut bytes = [0u8; 4];
    let mut n = 0usize;
    loop {
        bytes[n] = (len & 0x7F) as u8;
        len >>= 7;
        n += 1;
        if len == 0 {
            break;
        }
    }
    for i in (0..n).rev() {
        out.push(if i == 0 { bytes[i] } else { bytes[i] | 0x80 });
    }
    out.extend_from_slice(payload);
}

fn build_ftyp() -> Vec<u8> {
    let mut out = Vec::new();
    let mut p = Vec::new();
    p.extend_from_slice(b"isom");
    push_u32(&mut p, 0x200);
    for brand in [b"isom", b"iso2", b"avc1", b"mp41"] {
        p.extend_from_slice(brand);
    }
    push_box(&mut out, b"ftyp", &p);
    out
}

fn build_moov(
    v: &VideoTrack,
    a: &AudioTrack,
    video_chunk_offset: u32,
    audio_chunk_offset: u32,
) -> Vec<u8> {
    let video_delta = (VIDEO_TIMESCALE as f64 / v.fps).round().max(1.0) as u32;
    let video_media_dur = video_delta as u64 * v.samples.len() as u64;
    let video_movie_dur = ((v.samples.len() as f64) * 1000.0 / v.fps).round() as u32;

    let audio_media_dur = a.samples.len() as u64 * AAC_FRAME_SAMPLES as u64;
    // Presented audio = stream minus head priming and tail padding.
    let audio_presented =
        audio_media_dur.saturating_sub(a.priming as u64 + a.padding as u64);
    let audio_movie_dur =
        ((audio_presented as f64) * 1000.0 / a.sample_rate as f64).round() as u32;

    let movie_dur = video_movie_dur.max(audio_movie_dur);

    let mut inner = Vec::new();

    // mvhd
    let mut p = Vec::new();
    push_u32(&mut p, 0); // creation
    push_u32(&mut p, 0); // modification
    push_u32(&mut p, MOVIE_TIMESCALE);
    push_u32(&mut p, movie_dur);
    push_u32(&mut p, 0x0001_0000); // rate 1.0
    push_u16(&mut p, 0x0100); // volume 1.0
    push_u16(&mut p, 0); // reserved
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_matrix(&mut p);
    for _ in 0..6 {
        push_u32(&mut p, 0); // pre_defined
    }
    push_u32(&mut p, 3); // next_track_ID
    push_full_box(&mut inner, b"mvhd", 0, 0, &p);

    // ---- video trak ----
    let mut trak = Vec::new();
    let mut p = Vec::new();
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u32(&mut p, 1); // track_ID
    push_u32(&mut p, 0);
    push_u32(&mut p, video_movie_dur);
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u16(&mut p, 0); // layer
    push_u16(&mut p, 0); // alternate_group
    push_u16(&mut p, 0); // volume (video)
    push_u16(&mut p, 0);
    push_matrix(&mut p);
    push_u32(&mut p, v.width << 16);
    push_u32(&mut p, v.height << 16);
    push_full_box(&mut trak, b"tkhd", 0, 0x0000_03, &p);

    let mut mdia = Vec::new();
    let mut p = Vec::new();
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u32(&mut p, VIDEO_TIMESCALE);
    push_u32(&mut p, video_media_dur.min(u32::MAX as u64) as u32);
    push_u16(&mut p, 0x55C4); // "und"
    push_u16(&mut p, 0);
    push_full_box(&mut mdia, b"mdhd", 0, 0, &p);

    let mut p = Vec::new();
    push_u32(&mut p, 0);
    p.extend_from_slice(b"vide");
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    p.extend_from_slice(b"braid-halo ditto video\0");
    push_full_box(&mut mdia, b"hdlr", 0, 0, &p);

    let mut minf = Vec::new();
    push_full_box(&mut minf, b"vmhd", 0, 1, &[0u8; 8]);
    push_dinf(&mut minf);
    push_stbl_video(&mut minf, v, video_delta, video_chunk_offset);
    push_box(&mut mdia, b"minf", &minf);
    push_box(&mut trak, b"mdia", &mdia);
    push_box(&mut inner, b"trak", &trak);

    // ---- audio trak ----
    let mut trak = Vec::new();
    let mut p = Vec::new();
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u32(&mut p, 2); // track_ID
    push_u32(&mut p, 0);
    push_u32(&mut p, audio_movie_dur);
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u16(&mut p, 0);
    push_u16(&mut p, 0);
    push_u16(&mut p, 0x0100); // volume 1.0
    push_u16(&mut p, 0);
    push_matrix(&mut p);
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_full_box(&mut trak, b"tkhd", 0, 0x0000_03, &p);

    // edts/elst: skip the AAC encoder's priming samples.
    let mut elst = Vec::new();
    push_u32(&mut elst, 1); // entry_count
    push_u32(&mut elst, audio_movie_dur);
    push_u32(&mut elst, a.priming);
    push_u16(&mut elst, 1); // media_rate 1.0
    push_u16(&mut elst, 0);
    let mut edts = Vec::new();
    push_full_box(&mut edts, b"elst", 0, 0, &elst);
    push_box(&mut trak, b"edts", &edts);

    let mut mdia = Vec::new();
    let mut p = Vec::new();
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u32(&mut p, a.sample_rate);
    push_u32(&mut p, audio_media_dur.min(u32::MAX as u64) as u32);
    push_u16(&mut p, 0x55C4);
    push_u16(&mut p, 0);
    push_full_box(&mut mdia, b"mdhd", 0, 0, &p);

    let mut p = Vec::new();
    push_u32(&mut p, 0);
    p.extend_from_slice(b"soun");
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    push_u32(&mut p, 0);
    p.extend_from_slice(b"braid-halo ditto audio\0");
    push_full_box(&mut mdia, b"hdlr", 0, 0, &p);

    let mut minf = Vec::new();
    push_full_box(&mut minf, b"smhd", 0, 0, &[0u8; 4]);
    push_dinf(&mut minf);
    push_stbl_audio(&mut minf, a, audio_chunk_offset);
    push_box(&mut mdia, b"minf", &minf);
    push_box(&mut trak, b"mdia", &mdia);
    push_box(&mut inner, b"trak", &trak);

    let mut moov = Vec::with_capacity(inner.len() + 8);
    push_box(&mut moov, b"moov", &inner);
    moov
}

fn push_dinf(out: &mut Vec<u8>) {
    let mut dref = Vec::new();
    push_u32(&mut dref, 1); // entry_count
    push_full_box(&mut dref, b"url ", 0, 1, &[]); // self-contained
    let mut dinf = Vec::new();
    push_full_box(&mut dinf, b"dref", 0, 0, &dref);
    push_box(out, b"dinf", &dinf);
}

fn push_stbl_video(out: &mut Vec<u8>, v: &VideoTrack, delta: u32, chunk_offset: u32) {
    let mut stbl = Vec::new();

    // stsd -> avc1 -> avcC + colr
    let mut avc1 = Vec::new();
    avc1.extend_from_slice(&[0u8; 6]); // reserved
    push_u16(&mut avc1, 1); // data_reference_index
    push_u16(&mut avc1, 0); // pre_defined
    push_u16(&mut avc1, 0); // reserved
    avc1.extend_from_slice(&[0u8; 12]); // pre_defined
    push_u16(&mut avc1, v.width as u16);
    push_u16(&mut avc1, v.height as u16);
    push_u32(&mut avc1, 0x0048_0000); // 72 dpi
    push_u32(&mut avc1, 0x0048_0000);
    push_u32(&mut avc1, 0); // reserved
    push_u16(&mut avc1, 1); // frame_count
    avc1.extend_from_slice(&[0u8; 32]); // compressorname
    push_u16(&mut avc1, 0x0018); // depth 24
    push_u16(&mut avc1, 0xFFFF); // pre_defined -1

    let mut avcc = Vec::new();
    avcc.push(1); // configurationVersion
    avcc.push(*v.sps.get(1).unwrap_or(&0x42)); // AVCProfileIndication
    avcc.push(*v.sps.get(2).unwrap_or(&0x00)); // profile_compatibility
    avcc.push(*v.sps.get(3).unwrap_or(&0x1F)); // AVCLevelIndication
    avcc.push(0xFF); // 4-byte NAL length
    avcc.push(0xE1); // 1 SPS
    push_u16(&mut avcc, v.sps.len() as u16);
    avcc.extend_from_slice(&v.sps);
    avcc.push(1); // 1 PPS
    push_u16(&mut avcc, v.pps.len() as u16);
    avcc.extend_from_slice(&v.pps);
    push_box(&mut avc1, b"avcC", &avcc);

    // colr nclx: BT.709 primaries/transfer/matrix, limited range.
    let mut colr = Vec::new();
    colr.extend_from_slice(b"nclx");
    push_u16(&mut colr, 1); // colour_primaries
    push_u16(&mut colr, 1); // transfer_characteristics
    push_u16(&mut colr, 1); // matrix_coefficients
    colr.push(0); // full_range_flag = 0
    push_box(&mut avc1, b"colr", &colr);

    let mut stsd = Vec::new();
    push_u32(&mut stsd, 1); // entry_count
    push_box(&mut stsd, b"avc1", &avc1);
    push_full_box(&mut stbl, b"stsd", 0, 0, &stsd);

    let mut stts = Vec::new();
    push_u32(&mut stts, 1);
    push_u32(&mut stts, v.samples.len() as u32);
    push_u32(&mut stts, delta);
    push_full_box(&mut stbl, b"stts", 0, 0, &stts);

    let mut stss = Vec::new();
    push_u32(&mut stss, v.keyframes.len() as u32);
    for &k in &v.keyframes {
        push_u32(&mut stss, k);
    }
    push_full_box(&mut stbl, b"stss", 0, 0, &stss);

    push_stsc_stsz_stco(&mut stbl, v.samples.iter().map(|s| s.len()), chunk_offset);
    push_box(out, b"stbl", &stbl);
}

fn push_stbl_audio(out: &mut Vec<u8>, a: &AudioTrack, chunk_offset: u32) {
    let mut stbl = Vec::new();

    let mut mp4a = Vec::new();
    mp4a.extend_from_slice(&[0u8; 6]); // reserved
    push_u16(&mut mp4a, 1); // data_reference_index
    mp4a.extend_from_slice(&[0u8; 8]); // version/revision/vendor
    push_u16(&mut mp4a, a.channels);
    push_u16(&mut mp4a, 16); // samplesize
    push_u16(&mut mp4a, 0); // pre_defined
    push_u16(&mut mp4a, 0); // reserved
    // High AAC rates are carried in AudioSpecificConfig and mdhd.
    push_u32(&mut mp4a, a.sample_rate.checked_mul(65_536).unwrap_or(0));

    // esds
    let mut dsi = Vec::new();
    push_descriptor(&mut dsi, 0x05, &a.asc);
    let mut dcd = Vec::new();
    dcd.push(0x40); // objectTypeIndication: MPEG-4 audio
    dcd.push(0x15); // streamType = audio, upStream = 0
    dcd.extend_from_slice(&[0, 0, 0]); // bufferSizeDB
    push_u32(&mut dcd, a.avg_bitrate);
    push_u32(&mut dcd, a.avg_bitrate);
    dcd.extend_from_slice(&dsi);
    let mut es = Vec::new();
    push_u16(&mut es, 1); // ES_ID
    es.push(0); // flags
    push_descriptor(&mut es, 0x04, &dcd);
    push_descriptor(&mut es, 0x06, &[0x02]); // SLConfigDescr
    let mut esds = Vec::new();
    push_descriptor(&mut esds, 0x03, &es);
    push_full_box(&mut mp4a, b"esds", 0, 0, &esds);

    let mut stsd = Vec::new();
    push_u32(&mut stsd, 1);
    push_box(&mut stsd, b"mp4a", &mp4a);
    push_full_box(&mut stbl, b"stsd", 0, 0, &stsd);

    let mut stts = Vec::new();
    push_u32(&mut stts, 1);
    push_u32(&mut stts, a.samples.len() as u32);
    push_u32(&mut stts, AAC_FRAME_SAMPLES);
    push_full_box(&mut stbl, b"stts", 0, 0, &stts);

    push_stsc_stsz_stco(&mut stbl, a.samples.iter().map(|s| s.len()), chunk_offset);
    push_box(out, b"stbl", &stbl);
}

/// One chunk per track keeps the tables trivial; the samples stay contiguous.
fn push_stsc_stsz_stco<I: Iterator<Item = usize> + Clone>(
    stbl: &mut Vec<u8>,
    sizes: I,
    chunk_offset: u32,
) {
    let sizes: Vec<usize> = sizes.collect();
    let mut stsc = Vec::new();
    push_u32(&mut stsc, 1);
    push_u32(&mut stsc, 1); // first_chunk
    push_u32(&mut stsc, sizes.len() as u32); // samples_per_chunk
    push_u32(&mut stsc, 1); // sample_description_index
    push_full_box(stbl, b"stsc", 0, 0, &stsc);

    let mut stsz = Vec::new();
    push_u32(&mut stsz, 0); // sample_size = 0 -> per-sample table
    push_u32(&mut stsz, sizes.len() as u32);
    for s in &sizes {
        push_u32(&mut stsz, *s as u32);
    }
    push_full_box(stbl, b"stsz", 0, 0, &stsz);

    let mut stco = Vec::new();
    push_u32(&mut stco, 1);
    push_u32(&mut stco, chunk_offset);
    push_full_box(stbl, b"stco", 0, 0, &stco);
}

fn build_mp4(v: &VideoTrack, a: &AudioTrack) -> Result<Vec<u8>, String> {
    let video_bytes: usize = v.samples.iter().map(|s| s.len()).sum();
    let audio_bytes: usize = a.samples.iter().map(|s| s.len()).sum();
    let mdat_payload = video_bytes + audio_bytes;
    if mdat_payload + 8 > u32::MAX as usize {
        return Err("mp4 output exceeds 4 GiB; split the clip".into());
    }

    let ftyp = build_ftyp();
    // moov size does not depend on the offsets (stco entries are fixed width),
    // so build it once with dummy offsets to learn its length, then again for real.
    let probe = build_moov(v, a, 0, 0);
    let mdat_start = ftyp.len() + probe.len();
    let video_chunk_offset = (mdat_start + 8) as u32;
    let audio_chunk_offset = (mdat_start + 8 + video_bytes) as u32;
    let moov = build_moov(v, a, video_chunk_offset, audio_chunk_offset);
    if moov.len() != probe.len() {
        return Err("internal muxer error: moov size changed between passes".into());
    }

    let mut out = Vec::with_capacity(mdat_start + 8 + mdat_payload);
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    push_u32(&mut out, (mdat_payload + 8) as u32);
    out.extend_from_slice(b"mdat");
    for s in &v.samples {
        out.extend_from_slice(s);
    }
    for s in &a.samples {
        out.extend_from_slice(s);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_box<'a>(buf: &'a [u8], path: &[&[u8; 4]]) -> Option<&'a [u8]> {
        let mut rest = buf;
        let mut found: Option<&[u8]> = None;
        for want in path {
            let mut hit = None;
            let mut i = 0usize;
            while i + 8 <= rest.len() {
                let size = u32::from_be_bytes(rest[i..i + 4].try_into().unwrap()) as usize;
                if size < 8 || i + size > rest.len() {
                    break;
                }
                if &rest[i + 4..i + 8] == &want[..] {
                    hit = Some((i, size));
                    break;
                }
                i += size;
            }
            let (off, size) = hit?;
            found = Some(&rest[off..off + size]);
            rest = &rest[off + 8..off + size];
        }
        found
    }

    #[test]
    fn annexb_splits_on_vcl_boundaries() {
        // AUD, SPS, PPS, IDR slice, then a P slice: two access units.
        let mut buf = Vec::new();
        buf.extend_from_slice(&[0, 0, 0, 1, 0x09, 0xF0]);
        buf.extend_from_slice(&[0, 0, 0, 1, 0x67, 0x42, 0xC0, 0x1F]);
        buf.extend_from_slice(&[0, 0, 0, 1, 0x68, 0xCE]);
        buf.extend_from_slice(&[0, 0, 0, 1, 0x65, 0xAA, 0xBB]);
        buf.extend_from_slice(&[0, 0, 0, 1, 0x41, 0xCC]);
        let nals = parse_annexb(&buf);
        let types: Vec<u8> = nals.iter().map(|n| n.ty).collect();
        assert_eq!(types, vec![9, 7, 8, 5, 1]);
        assert_eq!(nals[3].raw, &[0x65, 0xAA, 0xBB]);
        assert_eq!(nals[4].raw, &[0x41, 0xCC]);
    }

    #[test]
    fn i420_matches_reference_points() {
        let (w, h) = (4usize, 4usize);
        let mut rgb = vec![0u8; w * h * 3];
        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&[255, 255, 255]);
        }
        let (mut y, mut u, mut v) = (Vec::new(), Vec::new(), Vec::new());
        rgb24_to_i420_bt709(&rgb, w, h, w, h, &mut y, &mut u, &mut v);
        assert!(y.iter().all(|&s| s == 235), "white luma should be 235");
        assert!(u.iter().all(|&s| s == 128) && v.iter().all(|&s| s == 128));

        for px in rgb.chunks_exact_mut(3) {
            px.copy_from_slice(&[0, 0, 0]);
        }
        rgb24_to_i420_bt709(&rgb, w, h, w, h, &mut y, &mut u, &mut v);
        assert!(y.iter().all(|&s| s == 16), "black luma should be 16");
    }

    #[test]
    fn mp4_is_faststart_with_colr_and_edit_list() {
        let (w, h) = (64usize, 64usize);
        let opts = Mp4Options::new(w, h);
        let audio = Mp4Audio {
            sample_rate: 16_000,
            channels: 1,
            interleaved: vec![0.0; 16_000],
        };
        let mut writer = Mp4Writer::new(opts, audio).expect("writer");
        let frame = vec![128u8; w * h * 3];
        for _ in 0..8 {
            writer.push_rgb24(&frame).expect("push");
        }
        let mp4 = writer.finish().expect("finish");

        assert_eq!(&mp4[4..8], b"ftyp");
        // faststart: moov must precede mdat.
        let moov_at = mp4
            .windows(4)
            .position(|w| w == b"moov")
            .expect("moov present");
        let mdat_at = mp4
            .windows(4)
            .position(|w| w == b"mdat")
            .expect("mdat present");
        assert!(moov_at < mdat_at, "moov must come before mdat");

        assert!(find_box(&mp4, &[b"moov", b"trak", b"mdia", b"minf", b"stbl", b"stsd"]).is_some());
        assert!(mp4.windows(4).any(|w| w == b"colr"), "colr box missing");
        assert!(mp4.windows(4).any(|w| w == b"elst"), "audio edit list missing");
        assert!(mp4.windows(4).any(|w| w == b"avcC"), "avcC missing");
        assert!(mp4.windows(4).any(|w| w == b"esds"), "esds missing");
    }

    #[test]
    fn rejects_odd_or_tiny_sizes_and_bad_audio() {
        let audio = || Mp4Audio {
            sample_rate: 16_000,
            channels: 1,
            interleaved: vec![0.0; 1024],
        };
        assert!(Mp4Writer::new(Mp4Options::new(8, 8), audio()).is_err());
        assert!(Mp4Writer::new(
            Mp4Options::new(64, 64),
            Mp4Audio {
                sample_rate: 16_000,
                channels: 6,
                interleaved: vec![0.0; 1024],
            }
        )
        .is_err());
    }
}
