use std::f32::consts::TAU;

const PHILOX_M0: u32 = 0xD2511F53;
const PHILOX_M1: u32 = 0xCD9E8D57;
const PHILOX_W0: u32 = 0x9E3779B9;
const PHILOX_W1: u32 = 0xBB67AE85;
const INV_2POW32: f32 = 2.3283064365386963e-10;
const INV_2POW32_TWO_PI: f32 = 1.4629180792671596e-09;

#[inline]
fn mul_hi_lo(lhs: u32, rhs: u32) -> (u32, u32) {
    let prod = (lhs as u64) * (rhs as u64);
    ((prod >> 32) as u32, prod as u32)
}

#[inline]
fn philox_4x32_10(mut c: [u32; 4], seed: u64) -> [u32; 4] {
    let mut k0 = seed as u32;
    let mut k1 = (seed >> 32) as u32;
    for _ in 0..10 {
        let (hi0, lo0) = mul_hi_lo(PHILOX_M0, c[0]);
        let (hi1, lo1) = mul_hi_lo(PHILOX_M1, c[2]);
        c = [hi1 ^ c[1] ^ k0, lo1, hi0 ^ c[3] ^ k1, lo0];
        k0 = k0.wrapping_add(PHILOX_W0);
        k1 = k1.wrapping_add(PHILOX_W1);
    }
    c
}

#[inline]
fn box_muller(u0: u32, u1: u32) -> (f32, f32) {
    let r_in = (u0 as f32) * INV_2POW32 + (INV_2POW32 * 0.5);
    let angle = (u1 as f32) * INV_2POW32_TWO_PI + (INV_2POW32_TWO_PI * 0.5);
    let _ = TAU; // keep parity with torch_random.cpp constants
    let radius = (-2.0f32 * r_in.ln()).sqrt();
    (radius * angle.sin(), radius * angle.cos())
}

/// Exact match to engine::sampling::torch_cuda_tensor_iterator_offset_blocks
/// with default TorchCudaSamplingPolicy (multiprocessor_count=1, max_threads_per_multiprocessor=256).
pub fn tensor_iterator_offset_blocks(total_elements: usize) -> u64 {
    if total_elements == 0 {
        return 0;
    }
    let stride = 256u64;
    let unroll = 4u64;
    ((total_elements as u64 - 1) / (stride * unroll)) + 1
}

/// Exact match to engine::sampling::generate_torch_cuda_tensor_iterator_randn
/// with default TorchCudaSamplingPolicy (1x256, F32).
pub fn generate_torch_cuda_tensor_iterator_randn(
    count: usize,
    seed: u64,
    offset_blocks: u64,
) -> Vec<f32> {
    let mut out = vec![0.0f32; count];
    if count == 0 {
        return out;
    }
    let stride = 256usize;
    let unroll = 4usize;
    let total = count;
    let loop_count = (total + stride * unroll - 1) / (stride * unroll);

    for seq in 0..stride {
        for lp in 0..loop_count {
            let first = lp * unroll * stride + seq;
            if first >= total {
                continue;
            }
            let off = offset_blocks + lp as u64;
            let r = philox_4x32_10(
                [off as u32, (off >> 32) as u32, seq as u32, (seq >> 32) as u32],
                seed,
            );
            let (n0, n1) = box_muller(r[0], r[1]);
            let (n2, n3) = box_muller(r[2], r[3]);
            out[first] = n0;
            let second = first + stride;
            if second < total {
                out[second] = n1;
            }
            let third = second + stride;
            if third < total {
                out[third] = n2;
            }
            let fourth = third + stride;
            if fourth < total {
                out[fourth] = n3;
            }
        }
    }
    out
}

/// Parallel version of calling `generate_torch_cuda_tensor_iterator_randn` sequentially
/// across `num_chunks` chunks, advancing `offset_blocks` by
/// `tensor_iterator_offset_blocks(count_per_chunk)` per chunk.
/// Produces bit-identical output ordered `0..num_chunks`.
pub fn generate_torch_cuda_tensor_iterator_randn_chunks(
    count_per_chunk: usize,
    num_chunks: usize,
    seed: u64,
    start_offset_blocks: u64,
) -> Vec<Vec<f32>> {
    if num_chunks == 0 {
        return Vec::new();
    }
    let stride_blocks = tensor_iterator_offset_blocks(count_per_chunk);
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(num_chunks);
    if num_chunks == 1 || threads <= 1 {
        return (0..num_chunks)
            .map(|i| {
                let off = start_offset_blocks + (i as u64) * stride_blocks;
                generate_torch_cuda_tensor_iterator_randn(count_per_chunk, seed, off)
            })
            .collect();
    }

    let per_thread = (num_chunks + threads - 1) / threads;
    let mut chunks = vec![Vec::new(); num_chunks];
    std::thread::scope(|s| {
        for (t_idx, slice) in chunks.chunks_mut(per_thread).enumerate() {
            let base = t_idx * per_thread;
            s.spawn(move || {
                for (local, slot) in slice.iter_mut().enumerate() {
                    let i = base + local;
                    let off = start_offset_blocks + (i as u64) * stride_blocks;
                    *slot = generate_torch_cuda_tensor_iterator_randn(
                        count_per_chunk,
                        seed,
                        off,
                    );
                }
            });
        }
    });
    chunks
}

/// Exact match to engine::sampling::generate_torch_cuda_uniform.
pub fn generate_torch_cuda_uniform(count: usize, seed: u64) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    for idx in 0..count {
        let i = idx as u64;
        let r = philox_4x32_10([0, 0, i as u32, (i >> 32) as u32], seed);
        out.push((r[0] as f32) * INV_2POW32 + (INV_2POW32 * 0.5));
    }
    out
}
