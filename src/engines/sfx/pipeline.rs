//! Stable Audio 3 Small-SFX text-to-sound-effect pipeline:
//!   prompt -> Gemma BPE -> T5Gemma encoder -> conditioner -> 8-step rectified-flow ping-pong sampling on the HIP DiT
//!   -> SAME-S decoder -> peak-normalise / limit -> 44.1 kHz stereo 16-bit WAV.
//! The request maths (canvas padding, schedule length, noise draw order, output length) mirrors sa3.cpp so that a seed
//! reproduces its output.

use super::ffi::{self, Conditioner, Decoder, Dit, TextEncoder, COND_DIM, CTX_TOKENS, IO, MAX_FRAMES, SAMPLES_PER_FRAME, TE_DIM, TE_LEN, TIME_DIM};
use super::rng::{TorchCudaRandn, DEFAULT_RNG_CUDA_BLOCKS};
use super::sampler::{make_schedule, pingpong_step, time_features};
use super::tokenizer::Tokenizer;
use rand::Rng;
use serde::Serialize;
use std::path::Path;
use std::time::Instant;

pub const SAMPLE_RATE: u32 = 44_100;
/// Tail padding added to the generated canvas and cropped afterwards (upstream default 6 s; 3 s chosen in A0).
pub const DEFAULT_PADDING_SEC: f64 = 3.0;
pub const DEFAULT_STEPS: usize = 8;
pub const MAX_STEPS: usize = 64;

pub struct SfxRequest {
    pub prompt: String,
    pub duration_seconds: f64,
    pub seed: Option<u64>,
    pub steps: Option<usize>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SfxMetrics {
    pub seed: u64,
    pub steps: usize,
    pub prompt_tokens: usize,
    pub latent_frames: usize,
    pub text_enc_sec: f64,
    pub dit_sec: f64,
    pub decoder_sec: f64,
    pub total_sec: f64,
    pub audio_duration_sec: f64,
    pub rtf: f64,
}

pub struct SfxPipeline {
    tokenizer: Tokenizer,
    te: TextEncoder,
    cond: Conditioner,
    dit: Dit,
    dec: Decoder,
    default_steps: usize,
    hidden: Vec<f32>,
    cross: Vec<f32>,
    glob: Vec<f32>,
}

/// Latent geometry for a request, as sa3.cpp derives it for text-to-audio.
#[derive(Debug, PartialEq, Eq)]
pub struct Geometry {
    pub target_samples: usize,
    /// frames the requested duration needs, rounded up to even (SAME-S needs an even count)
    pub eff_frames: usize,
    /// frames the schedule is shifted for: the requested duration, not rounded
    pub schedule_frames: usize,
    /// generated canvas = requested duration + tail padding
    pub canvas_frames: usize,
}

pub fn geometry(duration_seconds: f64, padding_sec: f64) -> Result<Geometry, String> {
    let target = (duration_seconds * SAMPLE_RATE as f64).round();
    if !(target >= 1.0) || target > (MAX_FRAMES * SAMPLES_PER_FRAME) as f64 {
        return Err("duration is out of range".to_string());
    }
    let target_samples = target as usize;
    let schedule_frames = target_samples.div_ceil(SAMPLES_PER_FRAME).max(1);
    let eff_frames = schedule_frames + (schedule_frames & 1);
    let conditioned_secs = target_samples as f64 / SAMPLE_RATE as f64;
    let canvas_samples = ((conditioned_secs + padding_sec) * SAMPLE_RATE as f64) as usize;
    let canvas = canvas_samples.div_ceil(SAMPLES_PER_FRAME);
    let canvas = (canvas + 1) / 2 * 2;
    let canvas_frames = eff_frames + canvas.saturating_sub(eff_frames);
    if canvas_frames > MAX_FRAMES {
        return Err(format!("duration plus {padding_sec} s padding needs {canvas_frames} latent frames; the engine supports {MAX_FRAMES}"));
    }
    Ok(Geometry { target_samples, eff_frames, schedule_frames, canvas_frames })
}

/// Longest requested duration (seconds) whose padded canvas fits the engine.
pub fn max_supported_duration(padding_sec: f64) -> f64 {
    (MAX_FRAMES * SAMPLES_PER_FRAME) as f64 / SAMPLE_RATE as f64 - padding_sec - 0.1
}

pub fn encode_wav_pcm16(interleaved: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_len = (interleaved.len() * 2) as u32;
    let mut v = Vec::with_capacity(44 + data_len as usize);
    v.extend_from_slice(b"RIFF");
    v.extend_from_slice(&(36 + data_len).to_le_bytes());
    v.extend_from_slice(b"WAVEfmt ");
    v.extend_from_slice(&16u32.to_le_bytes());
    v.extend_from_slice(&1u16.to_le_bytes());
    v.extend_from_slice(&2u16.to_le_bytes());
    v.extend_from_slice(&sample_rate.to_le_bytes());
    v.extend_from_slice(&(sample_rate * 4).to_le_bytes());
    v.extend_from_slice(&4u16.to_le_bytes());
    v.extend_from_slice(&16u16.to_le_bytes());
    v.extend_from_slice(b"data");
    v.extend_from_slice(&data_len.to_le_bytes());
    for s in interleaved {
        v.extend_from_slice(&s.to_le_bytes());
    }
    v
}

impl SfxPipeline {
    /// `tune_cache`: file (on a writable volume) where tuned matmul algorithms persist across restarts and idle evictions.
    pub fn load(dir: &Path, default_steps: Option<usize>, tune_cache: Option<&Path>) -> Result<Self, String> {
        if let Some(parent) = tune_cache.and_then(|p| p.parent()) {
            let _ = std::fs::create_dir_all(parent);
        }
        ffi::set_tune_cache(tune_cache);
        let tokenizer = Tokenizer::load(&dir.join("sfx_tok.bin"))?;
        let te = TextEncoder::load(&dir.join("sfx_te_f16.safetensors"), &dir.join("sfx_te_f16.safetensors.embed.f16"))?;
        let cond = Conditioner::load(&dir.join("sfx_cond_f32.safetensors"))?;
        let dit = Dit::load(&dir.join("sfx_dit_f16.safetensors"))?;
        let dec = Decoder::load(&dir.join("sfx_same_dec_f16.safetensors"))?;
        Ok(Self {
            tokenizer,
            te,
            cond,
            dit,
            dec,
            default_steps: default_steps.unwrap_or(DEFAULT_STEPS).clamp(1, MAX_STEPS),
            hidden: vec![0.0; TE_LEN * TE_DIM],
            cross: vec![0.0; CTX_TOKENS * COND_DIM],
            glob: vec![0.0; COND_DIM],
        })
    }

    pub fn generate(&mut self, req: &SfxRequest) -> Result<(Vec<u8>, SfxMetrics), String> {
        let t_all = Instant::now();
        let steps = req.steps.unwrap_or(self.default_steps);
        if !(1..=MAX_STEPS).contains(&steps) {
            return Err(format!("steps must be in 1..={MAX_STEPS}"));
        }
        let geo = geometry(req.duration_seconds, DEFAULT_PADDING_SEC)?;
        let seed = req.seed.unwrap_or_else(|| rand::thread_rng().gen_range(0..100_000));
        let frames = geo.canvas_frames;

        // --- text conditioning ---
        let t0 = Instant::now();
        let mut ids = self.tokenizer.encode(req.prompt.trim());
        ids.truncate(TE_LEN);
        let n_valid = ids.len();
        if n_valid == 0 {
            return Err("prompt produced no tokens".to_string());
        }
        let mut padded = [self.tokenizer.pad_id as i32; TE_LEN];
        padded[..n_valid].copy_from_slice(&ids);
        self.te.encode(&padded, n_valid, &mut self.hidden)?;
        let secs = geo.target_samples as f32 / SAMPLE_RATE as f32;
        self.cond.assemble(&self.hidden, n_valid, secs, &mut self.cross, &mut self.glob)?;
        self.dit.set_context(&self.cross, &self.glob)?;
        let text_enc_sec = t0.elapsed().as_secs_f64();

        // --- sampling ---
        let t1 = Instant::now();
        let sigmas = make_schedule(steps, geo.schedule_frames)?;
        let n = frames * IO;
        let mut rng = TorchCudaRandn::new(seed, DEFAULT_RNG_CUDA_BLOCKS);
        let mut cm = vec![0f32; n];
        let mut noise = vec![0f32; n];
        // torch draws [io, T] in C order; the engine's latent is time-major [T, io]
        let to_time_major = |src: &[f32], dst: &mut [f32]| {
            for t in 0..frames {
                for c in 0..IO {
                    dst[t * IO + c] = src[c * frames + t];
                }
            }
        };
        let mut x = vec![0f32; n];
        rng.fill(&mut cm);
        to_time_major(&cm, &mut x);
        let mut vel = vec![0f32; n];
        let mut tf = [0f32; TIME_DIM];
        for i in 0..steps {
            time_features(sigmas[i], &mut tf);
            self.dit.velocity(&x, frames, &tf, &mut vel)?;
            rng.fill(&mut cm); // one draw per step, including the last (t_next = 0), to keep the stream aligned
            to_time_major(&cm, &mut noise);
            pingpong_step(&mut x, &vel, &noise, sigmas[i], sigmas[i + 1]);
        }
        let dit_sec = t1.elapsed().as_secs_f64();

        // --- decode + output chain ---
        let t2 = Instant::now();
        let n_total = frames * SAMPLES_PER_FRAME;
        let mut planar = vec![0f32; 2 * n_total];
        self.dec.decode(&x, frames, &mut planar)?;
        let mut pcm = vec![0i16; 2 * geo.target_samples];
        ffi::finalize_pcm16(&planar, n_total, geo.target_samples, &mut pcm)?;
        let wav = encode_wav_pcm16(&pcm, SAMPLE_RATE);
        let decoder_sec = t2.elapsed().as_secs_f64();

        let total_sec = t_all.elapsed().as_secs_f64();
        let audio_duration_sec = geo.target_samples as f64 / SAMPLE_RATE as f64;
        Ok((
            wav,
            SfxMetrics {
                seed,
                steps,
                prompt_tokens: n_valid,
                latent_frames: frames,
                text_enc_sec,
                dit_sec,
                decoder_sec,
                total_sec,
                audio_duration_sec,
                rtf: total_sec / audio_duration_sec,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn geometry_matches_sa3cpp_canvas_rules() {
        // door 5 s: 54 latent frames needed, 8 s canvas -> 88
        assert_eq!(geometry(5.0, 3.0).unwrap(), Geometry { target_samples: 220_500, eff_frames: 54, schedule_frames: 54, canvas_frames: 88 });
        // glass 2 s: 22 -> even 22, 5 s canvas -> 54
        let g = geometry(2.0, 3.0).unwrap();
        assert_eq!((g.schedule_frames, g.eff_frames, g.canvas_frames), (22, 22, 54));
        // rain 20 s: 216, 23 s canvas -> 248
        let g = geometry(20.0, 3.0).unwrap();
        assert_eq!((g.schedule_frames, g.eff_frames, g.canvas_frames), (216, 216, 248));
    }

    #[test]
    fn geometry_rejects_out_of_range() {
        assert!(geometry(0.0, 3.0).is_err());
        assert!(geometry(-1.0, 3.0).is_err());
        assert!(geometry(60.0, 3.0).is_err());
        assert!(geometry(max_supported_duration(3.0), 3.0).is_ok());
    }

    #[test]
    fn wav_header_is_well_formed() {
        let w = encode_wav_pcm16(&[1, -1, 2, -2], 44_100);
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(&w[8..16], b"WAVEfmt ");
        assert_eq!(w.len(), 44 + 8);
        assert_eq!(u32::from_le_bytes([w[24], w[25], w[26], w[27]]), 44_100);
        assert_eq!(u16::from_le_bytes([w[22], w[23]]), 2);
    }

    /// First-request latency across clip lengths, with and without the persisted tune cache. Each "process" is a fresh pipeline
    /// load (fresh hipBLASLt handle, empty in-process plan cache) with the on-disk cache either absent, present, or corrupted.
    /// Needs SFX_MODELS, SFX_GOLDEN and SFX_TUNE_DIR (a writable directory). Slow (tunes the whole table twice); run alone.
    #[test]
    fn tune_cache_first_request_latency() {
        let (Some(models), Some(golden), Some(dir)) = (std::env::var_os("SFX_MODELS"), std::env::var_os("SFX_GOLDEN"), std::env::var_os("SFX_TUNE_DIR")) else {
            eprintln!("skipped: set SFX_MODELS, SFX_GOLDEN and SFX_TUNE_DIR");
            return;
        };
        let cache = Path::new(&dir).join("sfx-gemm-tune.bin");
        let prompt = serde_json::from_slice::<serde_json::Value>(&std::fs::read(Path::new(&golden).join("door5/request.json")).unwrap()).unwrap()["prompt"].as_str().unwrap().to_string();
        let durations = [5.0, 2.0, 20.0, 3.3, 7.7, 11.0, 4.1];
        let run = |label: &str| -> Vec<(f64, f64, Vec<u8>)> {
            let t0 = std::time::Instant::now();
            let mut pipe = SfxPipeline::load(Path::new(&models), None, Some(&cache)).expect("load");
            eprintln!("[{label}] load {:.2}s", t0.elapsed().as_secs_f64());
            durations
                .iter()
                .map(|&d| {
                    let t = std::time::Instant::now();
                    let (wav, m) = pipe.generate(&SfxRequest { prompt: prompt.clone(), duration_seconds: d, seed: Some(42), steps: Some(8) }).expect("generate");
                    let wall = t.elapsed().as_secs_f64();
                    eprintln!("[{label}] {d:>5.1}s clip: first request {wall:.3}s (engine {:.3} dit {:.3} dec {:.3})", m.total_sec, m.dit_sec, m.decoder_sec);
                    (d, wall, wav)
                })
                .collect()
        };
        let _ = std::fs::remove_file(&cache);
        let none = run("no cache");
        assert!(cache.is_file(), "tune cache was not written");
        eprintln!("cache file: {} bytes", std::fs::metadata(&cache).unwrap().len());
        let warm = run("with cache");
        // identical audio either way: the stored algorithms must reproduce the tuned ones
        for (a, b) in none.iter().zip(&warm) {
            let (x, y): (Vec<i16>, Vec<i16>) = (
                a.2[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(),
                b.2[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect(),
            );
            let maxd = x.iter().zip(&y).map(|(p, q)| (*p as i32 - *q as i32).abs()).max().unwrap_or(0);
            eprintln!("{:>5.1}s: max |sample diff| tuned-vs-cached {maxd}", a.0);
            assert!(maxd <= 64, "cached algorithms changed the audio by {maxd} LSB at {}s", a.0);
        }
        // corrupt the file: must be ignored, then rewritten
        let mut raw = std::fs::read(&cache).unwrap();
        let mid = raw.len() / 2;
        raw[mid] ^= 0xff;
        std::fs::write(&cache, &raw).unwrap();
        let bad = run("corrupt cache");
        assert!(bad[0].1 > warm[0].1, "corrupt cache should have been ignored (re-tuned)");
        let after = std::fs::read(&cache).unwrap();
        assert_ne!(after, raw, "cache was not rewritten after corruption");
        let cold_sum: f64 = none.iter().map(|r| r.1).sum();
        let warm_sum: f64 = warm.iter().map(|r| r.1).sum();
        eprintln!("SUM of first-request wall: no cache {cold_sum:.2}s, with cache {warm_sum:.2}s");
        assert!(warm_sum < cold_sum * 0.6, "cache gave no real speedup");
    }

    /// End to end on the GPU against sa3.cpp's golden WAVs (SFX_MODELS = braid-format model dir, SFX_GOLDEN = golden dir).
    #[test]
    fn golden_end_to_end_wav() {
        let (Some(models), Some(golden)) = (std::env::var_os("SFX_MODELS"), std::env::var_os("SFX_GOLDEN")) else {
            eprintln!("skipped: set SFX_MODELS and SFX_GOLDEN");
            return;
        };
        let mut pipe = SfxPipeline::load(Path::new(&models), None, std::env::var_os("SFX_TUNE_CACHE").map(std::path::PathBuf::from).as_deref()).expect("load");
        for case in ["door5", "glass2", "rain20"] {
            let dir = Path::new(&golden).join(case);
            let rq: serde_json::Value = serde_json::from_slice(&std::fs::read(dir.join("request.json")).unwrap()).unwrap();
            let req = SfxRequest {
                prompt: rq["prompt"].as_str().unwrap().to_string(),
                duration_seconds: rq["duration"].as_f64().unwrap(),
                seed: Some(42),
                steps: Some(8),
            };
            let (wav, m) = pipe.generate(&req).expect("generate");
            // warm timings: the first call per shape pays matmul autotuning and scratch allocation
            let mut warm = Vec::new();
            for _ in 0..4 {
                let (_, mw) = pipe.generate(&req).expect("generate (warm)");
                warm.push(mw);
            }
            warm.sort_by(|a, b| a.total_sec.partial_cmp(&b.total_sec).unwrap());
            let med = &warm[warm.len() / 2];
            eprintln!(
                "{case}: cold total={:.3}s | warm median total={:.3}s (text {:.3} dit {:.3} dec {:.3}) best {:.3}s worst {:.3}s",
                m.total_sec, med.total_sec, med.text_enc_sec, med.dit_sec, med.decoder_sec, warm[0].total_sec, warm[warm.len() - 1].total_sec
            );
            let want = std::fs::read(dir.join("final.wav")).unwrap();
            assert_eq!(wav.len(), want.len(), "{case}: wav length");
            let a: Vec<f64> = wav[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f64).collect();
            let b: Vec<f64> = want[44..].chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]]) as f64).collect();
            let (mut dot, mut na, mut nb, mut d2) = (0f64, 0f64, 0f64, 0f64);
            for (x, y) in a.iter().zip(&b) {
                dot += x * y;
                na += x * x;
                nb += y * y;
                d2 += (x - y) * (x - y);
            }
            let cos = dot / (na * nb).sqrt();
            let snr = 10.0 * (nb / d2.max(1e-30)).log10();
            eprintln!("{case}: cos={cos:.6} snr={snr:.2} dB");
            assert!(cos > 0.995 && snr > 20.0, "{case}: cos {cos} snr {snr}");
        }
    }
}
