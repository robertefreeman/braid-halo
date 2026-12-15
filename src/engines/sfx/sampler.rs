//! Stable Audio 3 sampling schedule and rectified-flow ping-pong step (sa3.cpp `make_sa3_schedule`, `dist_shift_warp`,
//! `rf_pingpong_step`, `expo_features`), specialised to the small-sfx text-to-audio path: LogSNR distribution shift
//! with the model's default parameters, no CFG, no init audio.

/// LogSNR distribution-shift parameters (anchor_length, anchor_logsnr, rate, logsnr_end) of the SA3 configs.
const ANCHOR_LENGTH: f32 = 2000.0;
const ANCHOR_LOGSNR: f32 = -6.2;
const RATE: f32 = 0.0;
const LOGSNR_END: f32 = 2.0;

fn dist_shift_logsnr(t: f32, seq_len: usize) -> f32 {
    let logsnr_start = ANCHOR_LOGSNR - RATE * (seq_len as f32 / ANCHOR_LENGTH).log2();
    let logsnr = LOGSNR_END - t * (LOGSNR_END - logsnr_start);
    1.0 / (1.0 + logsnr.exp())
}

/// `steps + 1` noise levels from 1 down to 0. `seq_len` is the schedule length in latent frames (the requested
/// duration, not the padded canvas).
pub fn make_schedule(steps: usize, seq_len: usize) -> Result<Vec<f32>, String> {
    if steps < 1 {
        return Err("sampling steps must be positive".to_string());
    }
    let sigma_max = 1.0f32;
    let mut s = vec![0f32; steps + 1];
    s[0] = sigma_max;
    for i in 1..steps {
        let linear_t = sigma_max * (1.0 - i as f32 / steps as f32);
        let warped = dist_shift_logsnr(linear_t, seq_len);
        if !warped.is_finite() || !(0.0..=1.0).contains(&warped) {
            return Err("distribution shift produced an invalid timestep".to_string());
        }
        s[i] = warped;
    }
    s[steps] = 0.0;
    Ok(s)
}

/// ExpoFourierFeatures(dim, min_f, max_f): [cos, sin](t * f * 2pi) with f log-spaced.
pub fn expo_features(t: f32, out: &mut [f32], min_f: f32, max_f: f32) {
    let dim = out.len();
    let half = dim / 2;
    let (lmin, lmax) = (min_f.ln(), max_f.ln());
    let two_pi = 6.283_185_3_f32;
    for i in 0..half {
        let ramp = if half > 1 { i as f32 / (half - 1) as f32 } else { 0.0 };
        let freq = (ramp * (lmax - lmin) + lmin).exp();
        let arg = t * freq * two_pi;
        out[i] = arg.cos();
        out[half + i] = arg.sin();
    }
}

/// Timestep features fed to the DiT (256 dims, 0.5..10000).
pub fn time_features(sigma: f32, out: &mut [f32; 256]) {
    expo_features(sigma, out, 0.5, 10000.0);
}

/// x <- (1 - t_next) * (x - t_cur * v) + t_next * noise
pub fn pingpong_step(x: &mut [f32], v: &[f32], noise: &[f32], t_cur: f32, t_next: f32) {
    debug_assert!(x.len() == v.len() && x.len() == noise.len());
    for i in 0..x.len() {
        let denoised = x[i] - t_cur * v[i];
        x[i] = (1.0 - t_next) * denoised + t_next * noise[i];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_f32(p: &std::path::Path) -> Vec<f32> {
        std::fs::read(p).unwrap().chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    #[test]
    fn schedule_endpoints_and_monotonic() {
        let s = make_schedule(8, 54).unwrap();
        assert_eq!(s.len(), 9);
        assert_eq!(s[0], 1.0);
        assert_eq!(s[8], 0.0);
        for w in s.windows(2) {
            assert!(w[1] < w[0], "{:?}", s);
        }
        assert!(make_schedule(0, 54).is_err());
    }

    #[test]
    fn pingpong_matches_formula() {
        let mut x = vec![1.0f32, -2.0];
        pingpong_step(&mut x, &[0.5, 0.25], &[3.0, -1.0], 0.5, 0.25);
        assert!((x[0] - (0.75 * (1.0 - 0.25) + 0.25 * 3.0)).abs() < 1e-6);
        assert!((x[1] - (0.75 * (-2.0 - 0.125) + 0.25 * -1.0)).abs() < 1e-6);
    }

    /// Golden: sigmas.f32 (sa3.cpp), and the ping-pong chain using sa3.cpp's per-step x / v dumps with noise drawn from
    /// our Philox stream: verifies schedule + sampler + the draw order together. The schedule length is the requested
    /// duration in latent frames (door 5 s = 54, glass 2 s = 22, rain 20 s = 216).
    #[test]
    fn golden_schedule_and_step_chain() {
        let Some(golden) = std::env::var_os("SFX_GOLDEN") else {
            eprintln!("skipped: set SFX_GOLDEN");
            return;
        };
        use crate::engines::sfx::rng::{TorchCudaRandn, DEFAULT_RNG_CUDA_BLOCKS};
        for (case, frames, sched_frames) in [("door5", 88usize, 54usize), ("glass2", 54, 22), ("rain20", 248, 216)] {
            let dir = std::path::Path::new(&golden).join(case);
            let want = read_f32(&dir.join("sigmas.f32"));
            let got = make_schedule(8, sched_frames).unwrap();
            for (a, b) in got.iter().zip(&want) {
                assert!((a - b).abs() < 1e-6, "{case} sigma {a} vs {b}");
            }
            let n = frames * 256;
            let mut rng = TorchCudaRandn::new(42, DEFAULT_RNG_CUDA_BLOCKS);
            let draw = |rng: &mut TorchCudaRandn| {
                let mut cm = vec![0f32; n];
                rng.fill(&mut cm);
                let mut tm = vec![0f32; n];
                for t in 0..frames {
                    for c in 0..256 {
                        tm[t * 256 + c] = cm[c * frames + t];
                    }
                }
                tm
            };
            let _x0 = draw(&mut rng);
            let mut worst = 0f32;
            for i in 0..7 {
                let x = read_f32(&dir.join(format!("step{i}_x.f32")));
                let v = read_f32(&dir.join(format!("step{i}_v.f32")));
                let next = read_f32(&dir.join(format!("step{}_x.f32", i + 1)));
                let noise = draw(&mut rng);
                let mut y = x.clone();
                pingpong_step(&mut y, &v, &noise, want[i], want[i + 1]);
                for (a, b) in y.iter().zip(&next) {
                    worst = worst.max((a - b).abs());
                }
            }
            assert!(worst < 2e-4, "{case}: ping-pong chain max |diff| {worst}");
        }
    }
}
