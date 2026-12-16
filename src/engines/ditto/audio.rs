use std::f32::consts::PI;

/// Decode a WAV byte slice into (sample_rate, mono_f32_samples in [-1.0, 1.0]).
pub fn decode_wav(bytes: &[u8]) -> Result<(u32, Vec<f32>), String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("invalid WAV header (expected RIFF/WAVE)".into());
    }
    let mut pos = 12usize;
    let mut format_tag = 0u16;
    let mut channels = 0u16;
    let mut sample_rate = 0u32;
    let mut bits_per_sample = 0u16;
    let mut data_slice: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let payload_start = pos + 8;
        let payload_end = payload_start.saturating_add(size).min(bytes.len());
        if id == b"fmt " && payload_end - payload_start >= 16 {
            let fmt = &bytes[payload_start..payload_end];
            format_tag = u16::from_le_bytes(fmt[0..2].try_into().unwrap());
            channels = u16::from_le_bytes(fmt[2..4].try_into().unwrap());
            sample_rate = u32::from_le_bytes(fmt[4..8].try_into().unwrap());
            bits_per_sample = u16::from_le_bytes(fmt[14..16].try_into().unwrap());
            if format_tag == 0xFFFE && fmt.len() >= 26 {
                // WAVE_FORMAT_EXTENSIBLE subformat
                format_tag = u16::from_le_bytes(fmt[24..26].try_into().unwrap());
            }
        } else if id == b"data" {
            data_slice = Some(&bytes[payload_start..payload_end]);
        }
        let aligned = size + (size & 1);
        pos = payload_start.saturating_add(aligned);
    }

    let data = data_slice.ok_or_else(|| "WAV missing data chunk".to_string())?;
    if channels == 0 || sample_rate == 0 {
        return Err("WAV missing valid fmt chunk".into());
    }
    let ch = channels as usize;
    let mono = match (format_tag, bits_per_sample) {
        (1, 16) => {
            let frames = data.len() / (2 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 2;
                    let s = i16::from_le_bytes(data[off..off + 2].try_into().unwrap());
                    acc += (s as f32) / 32768.0f32;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (1, 24) => {
            let frames = data.len() / (3 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 3;
                    let raw = ((data[off] as i32) << 8)
                        | ((data[off + 1] as i32) << 16)
                        | ((data[off + 2] as i32) << 24);
                    acc += (raw >> 8) as f32 / 8388608.0f32;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (1, 32) => {
            let frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    let s = i32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                    acc += (s as f64 / 2147483648.0f64) as f32;
                }
                out.push(acc / ch as f32);
            }
            out
        }
        (3, 32) => {
            let frames = data.len() / (4 * ch);
            let mut out = Vec::with_capacity(frames);
            for f in 0..frames {
                let mut acc = 0.0f32;
                for c in 0..ch {
                    let off = (f * ch + c) * 4;
                    acc += f32::from_le_bytes(data[off..off + 4].try_into().unwrap());
                }
                out.push((acc / ch as f32).clamp(-1.0, 1.0));
            }
            out
        }
        _ => {
            return Err(format!(
                "unsupported WAV format tag={format_tag} bits={bits_per_sample}"
            ))
        }
    };
    Ok((sample_rate, mono))
}

pub fn pcm16le_to_f32(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for ch in bytes.chunks_exact(2) {
        let s = i16::from_le_bytes(ch.try_into().unwrap());
        out.push((s as f32) / 32768.0f32);
    }
    out
}

/// Windowed-sinc resampler (Blackman window, +/-12 zero-crossings) to 16,000 Hz.
pub fn resample_to_16k(samples: &[f32], src_rate: u32) -> Vec<f32> {
    if src_rate == 16_000 || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = 16_000.0f64 / src_rate as f64;
    let out_len = ((samples.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = ratio.min(1.0);
    let half_taps = 12isize;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let center = (i as f64) / ratio;
        let center_idx = center.floor() as isize;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in (center_idx - half_taps)..=(center_idx + half_taps) {
            if k < 0 || k >= samples.len() as isize {
                continue;
            }
            let d = (k as f64 - center) * cutoff;
            let sinc = if d.abs() < 1e-8 {
                cutoff
            } else {
                let x = PI as f64 * d;
                cutoff * x.sin() / x
            };
            let t = (k as f64 - center) / (half_taps as f64);
            let win = 0.42 + 0.5 * (PI as f64 * t).cos() + 0.08 * (2.0 * PI as f64 * t).cos();
            let w = sinc * win.max(0.0);
            acc += (samples[k as usize] as f64) * w;
            wsum += w;
        }
        out.push(if wsum.abs() > 1e-9 {
            (acc / wsum) as f32
        } else {
            0.0
        });
    }
    out
}
