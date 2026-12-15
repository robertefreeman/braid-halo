//! Reproduction of `torch.randn` on a CUDA device (Philox4x32-10 + Box-Muller), as sa3.cpp `rng.h` does it, so a seed
//! yields the same noise as Stability's reference. Draws are float32 in torch's C order.
//!
//! The kernel is a grid-stride loop of 256-thread blocks; the grid is capped at SMs * (max threads per SM / 256),
//! so for tensors larger than 256 * cap elements the element-to-thread mapping depends on the GPU being matched.
//! `max_blocks` is that cap (288 = the DGX Spark, sa3.cpp's default); 0 means uncapped.

pub const DEFAULT_RNG_CUDA_BLOCKS: u32 = 288;

pub struct TorchCudaRandn {
    seed: u64,
    offset: u64,
    max_blocks: u32,
}

fn philox(mut c: [u32; 4], mut k0: u32, mut k1: u32) -> [u32; 4] {
    for _ in 0..10 {
        let p0 = 0xD251_1F53u64 * c[0] as u64;
        let p1 = 0xCD9E_8D57u64 * c[2] as u64;
        c = [((p1 >> 32) as u32) ^ c[1] ^ k0, p1 as u32, ((p0 >> 32) as u32) ^ c[3] ^ k1, p0 as u32];
        k0 = k0.wrapping_add(0x9E37_79B9);
        k1 = k1.wrapping_add(0xBB67_AE85);
    }
    c
}

/// cuRAND `_curand_box_muller`: (s * sin v, s * cos v)
fn box_muller(a: u32, b: u32) -> (f32, f32) {
    let inv = 2.328_306_4e-10_f32;
    let inv_2pi = 1.462_918_1e-9_f32;
    let u = a as f32 * inv + inv * 0.5;
    let v = b as f32 * inv_2pi + inv_2pi * 0.5;
    let s = (-2.0 * u.ln()).sqrt();
    (s * v.sin(), s * v.cos())
}

impl TorchCudaRandn {
    pub fn new(seed: u64, max_blocks: u32) -> Self {
        Self { seed, offset: 0, max_blocks }
    }

    /// One `torch.randn` call of `out.len()` elements (C order).
    pub fn fill(&mut self, out: &mut [f32]) {
        let numel = out.len() as u64;
        if numel == 0 {
            return;
        }
        let block = 256u64;
        let mut grid = numel.div_ceil(block);
        if self.max_blocks > 0 && grid > self.max_blocks as u64 {
            grid = self.max_blocks as u64;
        }
        let stride = block * grid;
        let trips = (numel - 1) / (4 * stride) + 1;
        let (k0, k1) = (self.seed as u32, (self.seed >> 32) as u32);
        for idx in 0..stride {
            for j in 0..trips {
                let ctr = self.offset / 4 + j;
                let r = philox([ctr as u32, (ctr >> 32) as u32, idx as u32, (idx >> 32) as u32], k0, k1);
                let (n0, n1) = box_muller(r[0], r[1]);
                let (n2, n3) = box_muller(r[2], r[3]);
                let n = [n0, n1, n2, n3];
                for (k, v) in n.iter().enumerate() {
                    let li = idx + (j * 4 + k as u64) * stride;
                    if li < numel {
                        out[li as usize] = *v;
                    }
                }
            }
        }
        self.offset += trips * 4;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_seed_sensitive() {
        let mut a = vec![0f32; 1000];
        let mut b = vec![0f32; 1000];
        let mut c = vec![0f32; 1000];
        TorchCudaRandn::new(42, 288).fill(&mut a);
        TorchCudaRandn::new(42, 288).fill(&mut b);
        TorchCudaRandn::new(43, 288).fill(&mut c);
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn roughly_standard_normal() {
        let mut v = vec![0f32; 22528];
        TorchCudaRandn::new(7, 288).fill(&mut v);
        let n = v.len() as f64;
        let mean = v.iter().map(|x| *x as f64).sum::<f64>() / n;
        let var = v.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>() / n;
        assert!(mean.abs() < 0.03, "mean {mean}");
        assert!((var - 1.0).abs() < 0.05, "var {var}");
    }

    #[test]
    fn successive_calls_advance_the_generator() {
        let mut g = TorchCudaRandn::new(42, 288);
        let mut a = vec![0f32; 256];
        let mut b = vec![0f32; 256];
        g.fill(&mut a);
        g.fill(&mut b);
        assert_ne!(a, b);
    }

    /// The first torch draw for seed 42 is the golden noise0 latent (sa3.cpp dump), laid out time-major.
    #[test]
    fn golden_initial_noise_matches_sa3cpp() {
        let Some(golden) = std::env::var_os("SFX_GOLDEN") else {
            eprintln!("skipped: set SFX_GOLDEN");
            return;
        };
        for (case, frames) in [("door5", 88usize), ("glass2", 54), ("rain20", 248)] {
            let raw = std::fs::read(std::path::Path::new(&golden).join(case).join("noise0.f32")).unwrap();
            let want: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            assert_eq!(want.len(), frames * 256);
            let mut cm = vec![0f32; frames * 256];
            TorchCudaRandn::new(42, DEFAULT_RNG_CUDA_BLOCKS).fill(&mut cm);
            let mut maxdiff = 0f32;
            for t in 0..frames {
                for c in 0..256 {
                    maxdiff = maxdiff.max((cm[c * frames + t] - want[t * 256 + c]).abs());
                }
            }
            assert!(maxdiff < 1e-5, "{case}: max |diff| {maxdiff}");
        }
    }
}
