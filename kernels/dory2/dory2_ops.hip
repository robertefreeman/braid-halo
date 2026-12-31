#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace halo_dory2_ops {
namespace {

constexpr int kWave = 32;
constexpr float kRmsEps = 1.0e-5f;
constexpr float kL2Eps = 1.0e-6f;
constexpr int kGqaSplits = 32;
constexpr int kGqaPartialStride = 130;  // [0]=m, [1]=l, [2..129]=acc[0..127]

using d2_bf16x16 = short __attribute__((ext_vector_type(16)));
using d2_f32x8 = float __attribute__((ext_vector_type(8)));
using d2_s16x2 = short __attribute__((ext_vector_type(2)));

static constexpr uint16_t kE2M1Bf16[16] = {
    0x0000u, 0x3F00u, 0x3F80u, 0x3FC0u, 0x4000u, 0x4040u, 0x4080u, 0x40C0u,
    0x8000u, 0xBF00u, 0xBF80u, 0xBFC0u, 0xC000u, 0xC040u, 0xC080u, 0xC0C0u
};

__device__ __forceinline__ float dot2_bf16(uint32_t a_bits, uint32_t b_bits, float acc) {
    d2_s16x2 va, vb;
    __builtin_memcpy(&va, &a_bits, 4);
    __builtin_memcpy(&vb, &b_bits, 4);
    return __builtin_amdgcn_fdot2_f32_bf16(va, vb, acc, false);
}

__device__ __forceinline__ void init_e2m1_pair_lds(uint32_t* s_pair, int tid) {
    const int i0 = tid;
    const int i1 = tid + 128;
    s_pair[i0] = static_cast<uint32_t>(kE2M1Bf16[i0 & 0xFu]) |
                 (static_cast<uint32_t>(kE2M1Bf16[i0 >> 4]) << 16);
    s_pair[i1] = static_cast<uint32_t>(kE2M1Bf16[i1 & 0xFu]) |
                 (static_cast<uint32_t>(kE2M1Bf16[i1 >> 4]) << 16);
}

__device__ __forceinline__ void init_q6_bf16_lds(uint16_t* s_q6, int tid) {
    if (tid < 64) {
        hip_bfloat16 b(static_cast<float>(tid - 32));
        uint16_t bits;
        __builtin_memcpy(&bits, &b, 2);
        s_q6[tid] = bits;
    }
}

__device__ __forceinline__ float half_wave_max(float v) {
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) v = fmaxf(v, __shfl_xor(v, d, 32));
    return v;
}

__device__ __forceinline__ float half_wave_sum(float v) {
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) v += __shfl_xor(v, d, 32);
    return v;
}

__device__ __forceinline__ short f32_to_bf16_bits(float v) {
    hip_bfloat16 b(v);
    short out;
    __builtin_memcpy(&out, &b, sizeof(short));
    return out;
}

__device__ __forceinline__ float wave_sum(float x) {
    for (int d = kWave / 2; d; d >>= 1) x += __shfl_xor(x, d, kWave);
    return x;
}

__device__ __forceinline__ float bf16f(const hip_bfloat16 x) {
    return static_cast<float>(x);
}

__device__ __forceinline__ float decode_ue4m4(uint8_t b) {
    const uint32_t e = b >> 4;
    const uint32_t m = b & 15u;
    if (e == 0) return static_cast<float>(m) * (1.0f / 1024.0f);
    const uint32_t bits = ((e + 120u) << 23) | (m << 19);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float decode_e2m1(uint32_t nib) {
    static constexpr float kE2M1[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kE2M1[nib & 0xFu];
}

__device__ __forceinline__ float apply_epilogue(float acc, int row, int epilogue,
                                                const hip_bfloat16* gate,
                                                const hip_bfloat16* y_cur) {
    if (epilogue == 1) {  // relu2
        const float r = acc > 0.0f ? acc : 0.0f;
        return r * r;
    }
    if (epilogue == 2) {  // residual add
        return bf16f(y_cur[row]) + acc;
    }
    if (epilogue == 3) {  // gated residual add
        return bf16f(y_cur[row]) + acc * bf16f(gate[row]);
    }
    if (epilogue == 4) {  // gated store
        return acc * bf16f(gate[row]);
    }
    return acc;
}

// ---------------------------------------------------------------------------
// Zero-LDS L1/L2 Direct-Load U4A16 (g=32 asymmetric) GEMVs
// ---------------------------------------------------------------------------
template <int Epilogue>
__global__ __launch_bounds__(128) void u4a16_g32_gemv_4row_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * num_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);

        float g_dot = 0.0f;
        float x_sum = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q0 = static_cast<float>((w >> (8 * j)) & 0x0Fu);
                const float q1 = static_cast<float>((w >> (8 * j + 4)) & 0x0Fu);
                const float x0 = bf16f(xp[2 * j]);
                const float x1 = bf16f(xp[2 * j + 1]);
                g_dot = fmaf(q0, x0, g_dot);
                g_dot = fmaf(q1, x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
}

template <int Epilogue>
__global__ __launch_bounds__(128) void u4a16_g32_gemv_1row_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int num_groups = cols >> 5;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * num_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = tid; g < num_groups; g += 128) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);

        float g_dot = 0.0f;
        float x_sum = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q0 = static_cast<float>((w >> (8 * j)) & 0x0Fu);
                const float q1 = static_cast<float>((w >> (8 * j + 4)) & 0x0Fu);
                const float x0 = bf16f(xp[2 * j]);
                const float x1 = bf16f(xp[2 * j + 1]);
                g_dot = fmaf(q0, x0, g_dot);
                g_dot = fmaf(q1, x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        y[row] = hip_bfloat16(apply_epilogue(tot, row, Epilogue, gate, y));
    }
}

// ---------------------------------------------------------------------------
// Zero-LDS L1/L2 Direct-Load W8A16 (per-row symmetric INT8) GEMVs
// ---------------------------------------------------------------------------
template <int Epilogue>
__global__ __launch_bounds__(128) void w8a16_gemv_4row_kernel(
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    float acc = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 x0 = x_vec[chunk * 2];
        const uint4 x1 = x_vec[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc);
            acc = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc);
        }
    }
    acc = wave_sum(acc) * scale[row];
    if (lane == 0) y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
}

template <int Epilogue>
__global__ __launch_bounds__(128) void w8a16_gemv_1row_kernel(
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    for (int chunk = tid; chunk < vec16_cols; chunk += 128) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 x0 = x_vec[chunk * 2];
        const uint4 x1 = x_vec[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc);
            acc = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc);
        }
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale[row];
        y[row] = hip_bfloat16(apply_epilogue(tot, row, Epilogue, gate, y));
    }
}

// ---------------------------------------------------------------------------
// Zero-LDS L1/L2 Direct-Load BF16 GEMVs
// ---------------------------------------------------------------------------
template <int Epilogue>
__global__ __launch_bounds__(128) void bf16_gemv_4row_kernel(
    const hip_bfloat16* __restrict__ w,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    float acc = 0.0f;
    const int vec8_cols = cols >> 3;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = lane; c < vec8_cols; c += 32) {
        const uint4 wv = weights[c];
        const uint4 xv = x_vec[c];
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc = dot2_bf16(wp[i], xp[i], acc);
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
}

template <int Epilogue>
__global__ __launch_bounds__(128) void bf16_gemv_c256_kernel(
    const hip_bfloat16* __restrict__ w,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows) {
    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;

    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * 256);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    #pragma unroll
    for (int c = sub_lane; c < 32; c += 8) {
        const uint4 wv = weights[c];
        const uint4 xv = x_vec[c];
        const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* xp = reinterpret_cast<const uint32_t*>(&xv);
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc = dot2_bf16(wp[i], xp[i], acc);
    }
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);
    if (sub_lane == 0) y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
}

template <int Epilogue>
__global__ __launch_bounds__(128) void bf16_gemv_1row_kernel(
    const hip_bfloat16* __restrict__ w,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc = 0.0f;
    const int vec8_cols = cols >> 3;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = tid; c < vec8_cols; c += 128) {
        const uint4 wv = weights[c];
        const uint4 xv = x_vec[c];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&wv);
        const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(bf16f(wp[i]), bf16f(xp[i]), acc);
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        y[row] = hip_bfloat16(apply_epilogue(tot, row, Epilogue, gate, y));
    }
}

// ---------------------------------------------------------------------------
// Zero-LDS LM Head GEMVs (output float* logits)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void w8a16_lm_head_gemv_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, float* __restrict__ logits,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    float acc = 0.0f;
    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        const uint4 x0 = x_vec[chunk * 2];
        const uint4 x1 = x_vec[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc);
            acc = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc);
        }
    }
    acc = wave_sum(acc) * scale[row];
    if (lane == 0) logits[row] = acc;
}

__global__ __launch_bounds__(128) void bf16_lm_head_gemv_kernel(
    const hip_bfloat16* __restrict__ w, const hip_bfloat16* __restrict__ x,
    float* __restrict__ logits, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    float acc = 0.0f;
    const int vec8_cols = cols >> 3;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = lane; c < vec8_cols; c += 32) {
        const uint4 wv = weights[c];
        const uint4 xv = x_vec[c];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&wv);
        const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc = fmaf(bf16f(wp[i]), bf16f(xp[i]), acc);
    }
    acc = wave_sum(acc);
    if (lane == 0) logits[row] = acc;
}

__global__ __launch_bounds__(128) void u4a16_g32_lm_head_gemv_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales,
    const __half* __restrict__ mins, const hip_bfloat16* __restrict__ x,
    float* __restrict__ logits, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * num_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        float g_dot = 0.0f, x_sum = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float q0 = static_cast<float>((w >> (8 * j)) & 0x0Fu);
                const float q1 = static_cast<float>((w >> (8 * j + 4)) & 0x0Fu);
                const float x0 = bf16f(xp[2 * j]);
                const float x1 = bf16f(xp[2 * j + 1]);
                g_dot = fmaf(q0, x0, g_dot);
                g_dot = fmaf(q1, x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = wave_sum(acc);
    if (lane == 0) logits[row] = acc;
}

// ---------------------------------------------------------------------------
// Vectorized Dequantization to BF16 for batched hipBLASLt prefill
// ---------------------------------------------------------------------------
__global__ void w8a16_dequant_bf16_kernel(const int8_t* __restrict__ w,
                                          const float* __restrict__ scale,
                                          hip_bfloat16* __restrict__ out,
                                          size_t num_vec16, int vec16_cols) {
    const size_t chunk = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (chunk >= num_vec16) return;
    const int row = static_cast<int>(chunk / static_cast<size_t>(vec16_cols));
    const float sc = scale[row];
    const int4 packed = reinterpret_cast<const int4*>(w)[chunk];
    const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
    uint4 o0, o1;
    hip_bfloat16* op0 = reinterpret_cast<hip_bfloat16*>(&o0);
    hip_bfloat16* op1 = reinterpret_cast<hip_bfloat16*>(&o1);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        op0[i] = hip_bfloat16(static_cast<float>(q[i]) * sc);
        op1[i] = hip_bfloat16(static_cast<float>(q[i + 8]) * sc);
    }
    uint4* out_v = reinterpret_cast<uint4*>(out);
    out_v[chunk * 2] = o0;
    out_v[chunk * 2 + 1] = o1;
}

__global__ void u4a16_g32_dequant_bf16_kernel(const uint8_t* __restrict__ qw,
                                              const __half* __restrict__ scales,
                                              const __half* __restrict__ mins,
                                              hip_bfloat16* __restrict__ out,
                                              size_t num_groups) {
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= num_groups) return;
    const uint4 packed = reinterpret_cast<const uint4*>(qw)[g];
    const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
    const float sc = __half2float(scales[g]);
    const float mn = __half2float(mins[g]);
    uint4* out_v = reinterpret_cast<uint4*>(out) + g * 4;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t w = words[u];
        uint4 ov;
        hip_bfloat16* op = reinterpret_cast<hip_bfloat16*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            op[2 * j] = hip_bfloat16(fmaf(static_cast<float>((w >> (8 * j)) & 0x0Fu), sc, mn));
            op[2 * j + 1] = hip_bfloat16(fmaf(static_cast<float>((w >> (8 * j + 4)) & 0x0Fu), sc, mn));
        }
        out_v[u] = ov;
    }
}

// ---------------------------------------------------------------------------
// Norms, conditioning, seam, state_update, elementwise
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256) void rmsnorm_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float wsum[8];
    float sum = 0.0f;
    const size_t base = static_cast<size_t>(row) * cols;
    if ((cols & 7) == 0) {
        const int vcols = cols >> 3;
        const auto* xv = reinterpret_cast<const uint4*>(x + base);
        const auto* wv = reinterpret_cast<const uint4*>(weight);
        auto* yv = reinterpret_cast<uint4*>(y + base);
        for (int c = tid; c < vcols; c += 256) {
            const uint4 xp = xv[c];
            const hip_bfloat16* xh = reinterpret_cast<const hip_bfloat16*>(&xp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = bf16f(xh[i]);
                sum += v * v;
            }
        }
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(cols) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int c = tid; c < vcols; c += 256) {
            const uint4 xp = xv[c];
            const uint4 wp = wv[c];
            const hip_bfloat16* xh = reinterpret_cast<const hip_bfloat16*>(&xp);
            const hip_bfloat16* wh = reinterpret_cast<const hip_bfloat16*>(&wp);
            uint4 yp;
            hip_bfloat16* yh = reinterpret_cast<hip_bfloat16*>(&yp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) yh[i] = hip_bfloat16(bf16f(xh[i]) * inv * bf16f(wh[i]));
            yv[c] = yp;
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float v = bf16f(x[base + c]);
            sum += v * v;
        }
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(cols) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int c = tid; c < cols; c += 256) {
            y[base + c] = hip_bfloat16(bf16f(x[base + c]) * inv * bf16f(weight[c]));
        }
    }
}

__global__ __launch_bounds__(256) void rmsnorm_film_bf16_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ weight,
    const hip_bfloat16* __restrict__ scale,
    const hip_bfloat16* __restrict__ shift,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float wsum[8];
    float sum = 0.0f;
    const size_t base = static_cast<size_t>(row) * cols;
    if ((cols & 7) == 0) {
        const int vcols = cols >> 3;
        const auto* xv = reinterpret_cast<const uint4*>(x + base);
        const auto* wv = reinterpret_cast<const uint4*>(weight);
        const auto* scv = reinterpret_cast<const uint4*>(scale);
        const auto* shv = reinterpret_cast<const uint4*>(shift);
        auto* yv = reinterpret_cast<uint4*>(y + base);
        for (int c = tid; c < vcols; c += 256) {
            const uint4 xp = xv[c];
            const hip_bfloat16* xh = reinterpret_cast<const hip_bfloat16*>(&xp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float v = bf16f(xh[i]);
                sum += v * v;
            }
        }
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(cols) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int c = tid; c < vcols; c += 256) {
            const uint4 xp = xv[c];
            const uint4 wp = wv[c];
            const uint4 scp = scv[c];
            const uint4 shp = shv[c];
            const hip_bfloat16* xh = reinterpret_cast<const hip_bfloat16*>(&xp);
            const hip_bfloat16* wh = reinterpret_cast<const hip_bfloat16*>(&wp);
            const hip_bfloat16* sch = reinterpret_cast<const hip_bfloat16*>(&scp);
            const hip_bfloat16* shh = reinterpret_cast<const hip_bfloat16*>(&shp);
            uint4 yp;
            hip_bfloat16* yh = reinterpret_cast<hip_bfloat16*>(&yp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float n = bf16f(xh[i]) * inv * bf16f(wh[i]);
                yh[i] = hip_bfloat16(fmaf(n, bf16f(sch[i]), bf16f(shh[i])));
            }
            yv[c] = yp;
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float v = bf16f(x[base + c]);
            sum += v * v;
        }
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(cols) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int c = tid; c < cols; c += 256) {
            const float n = bf16f(x[base + c]) * inv * bf16f(weight[c]);
            y[base + c] = hip_bfloat16(fmaf(n, bf16f(scale[c]), bf16f(shift[c])));
        }
    }
}

__global__ void adapter_gate_mul_kernel(const hip_bfloat16* __restrict__ x,
                                        const hip_bfloat16* __restrict__ gate,
                                        hip_bfloat16* __restrict__ y,
                                        int rows, int rank) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * rank) return;
    const int c = i % rank;
    y[i] = hip_bfloat16(bf16f(x[i]) * bf16f(gate[c]));
}

__global__ void relu2_bf16_kernel(hip_bfloat16* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = bf16f(x[i]);
    const float r = v > 0.0f ? v : 0.0f;
    x[i] = hip_bfloat16(r * r);
}

__global__ void residual_add_kernel(hip_bfloat16* __restrict__ y,
                                    const hip_bfloat16* __restrict__ x, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = hip_bfloat16(bf16f(y[i]) + bf16f(x[i]));
}

__global__ void gated_residual_add_kernel(hip_bfloat16* __restrict__ y,
                                          const hip_bfloat16* __restrict__ x,
                                          const hip_bfloat16* __restrict__ gate,
                                          int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int c = i % cols;
    y[i] = hip_bfloat16(fmaf(bf16f(x[i]), bf16f(gate[c]), bf16f(y[i])));
}

__global__ __launch_bounds__(256) void seam_entry_kernel(
    const hip_bfloat16* __restrict__ state,
    const hip_bfloat16* __restrict__ input_h,
    const hip_bfloat16* __restrict__ entry_norm,
    const hip_bfloat16* __restrict__ entry_scale,
    const hip_bfloat16* __restrict__ entry_shift,
    const hip_bfloat16* __restrict__ input_mix,
    hip_bfloat16* __restrict__ loop_input,
    hip_bfloat16* __restrict__ out_h,
    int rows, int cols, int k) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t base = static_cast<size_t>(row) * cols;
    __shared__ float wsum[8];
    float sum = 0.0f;
    if ((cols & 7) == 0) {
        const int vcols = cols >> 3;
        const auto* sv = reinterpret_cast<const uint4*>(state + base);
        const auto* ihv = reinterpret_cast<const uint4*>(input_h + base);
        auto* liv = reinterpret_cast<uint4*>(loop_input + base);
        auto* ohv = reinterpret_cast<uint4*>(out_h + base);
        for (int c = tid; c < vcols; c += 256) {
            const uint4 sp = sv[c];
            const uint4 ip = ihv[c];
            const hip_bfloat16* sh = reinterpret_cast<const hip_bfloat16*>(&sp);
            const hip_bfloat16* ih = reinterpret_cast<const hip_bfloat16*>(&ip);
            uint4 lp;
            hip_bfloat16* lh = reinterpret_cast<hip_bfloat16*>(&lp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float li = bf16f(sh[i]) + bf16f(ih[i]);
                lh[i] = hip_bfloat16(li);
                if (k != 0) sum += li * li;
            }
            liv[c] = lp;
            if (k == 0) ohv[c] = lp;
        }
        if (k == 0) return;
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(cols) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        const auto* env = reinterpret_cast<const uint4*>(entry_norm);
        const auto* esv = reinterpret_cast<const uint4*>(entry_scale);
        const auto* ehv = reinterpret_cast<const uint4*>(entry_shift);
        const auto* imv = reinterpret_cast<const uint4*>(input_mix);
        for (int c = tid; c < vcols; c += 256) {
            const uint4 lp = liv[c];
            const uint4 ip = ihv[c];
            const uint4 enp = env[c];
            const uint4 esp = esv[c];
            const uint4 ehp = ehv[c];
            const uint4 imp = imv[c];
            const hip_bfloat16* lh = reinterpret_cast<const hip_bfloat16*>(&lp);
            const hip_bfloat16* ih = reinterpret_cast<const hip_bfloat16*>(&ip);
            const hip_bfloat16* enh = reinterpret_cast<const hip_bfloat16*>(&enp);
            const hip_bfloat16* esh = reinterpret_cast<const hip_bfloat16*>(&esp);
            const hip_bfloat16* ehh = reinterpret_cast<const hip_bfloat16*>(&ehp);
            const hip_bfloat16* imh = reinterpret_cast<const hip_bfloat16*>(&imp);
            uint4 op;
            hip_bfloat16* oh = reinterpret_cast<hip_bfloat16*>(&op);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float n = bf16f(lh[i]) * inv * bf16f(enh[i]);
                const float mod = fmaf(n, bf16f(esh[i]), bf16f(ehh[i]));
                oh[i] = hip_bfloat16(fmaf(bf16f(ih[i]), bf16f(imh[i]), mod));
            }
            ohv[c] = op;
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float li = bf16f(state[base + c]) + bf16f(input_h[base + c]);
            loop_input[base + c] = hip_bfloat16(li);
            if (k == 0) out_h[base + c] = hip_bfloat16(li);
            else sum += li * li;
        }
        if (k == 0) return;
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(cols) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int c = tid; c < cols; c += 256) {
            const float li = bf16f(loop_input[base + c]);
            const float n = li * inv * bf16f(entry_norm[c]);
            const float mod = fmaf(n, bf16f(entry_scale[c]), bf16f(entry_shift[c]));
            out_h[base + c] = hip_bfloat16(fmaf(bf16f(input_h[base + c]), bf16f(input_mix[c]), mod));
        }
    }
}

__global__ void state_update_exit_kernel(hip_bfloat16* __restrict__ state,
                                         const hip_bfloat16* __restrict__ new_h,
                                         const hip_bfloat16* __restrict__ proj_out,
                                         const float* __restrict__ proj_bias,
                                         const float* __restrict__ alpha,
                                         const hip_bfloat16* __restrict__ exit_gate,
                                         int rows, int cols) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    const int c = i % cols;
    const float st = bf16f(state[i]);
    const float nh = bf16f(new_h[i]);
    const float logit = bf16f(proj_out[i]) + proj_bias[c];
    const float beta = (1.0f / (1.0f + expf(-logit))) * alpha[c];
    const float new_state = fmaf(beta, nh - st, st);
    const float eg = bf16f(exit_gate[c]);
    state[i] = hip_bfloat16(fmaf(eg, new_state - st, st));
}

// ---------------------------------------------------------------------------
// Gated DeltaProduct (GDP) kernels
// ---------------------------------------------------------------------------
__global__ void gdp_conv1d_silu_decode_kernel(const hip_bfloat16* __restrict__ in_row,
                                                float* __restrict__ conv_state,
                                                const float* __restrict__ conv_w,
                                                hip_bfloat16* __restrict__ conv_out,
                                                int conv_dim) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float* st = conv_state + static_cast<size_t>(c) * 3;
    const float s0 = st[0];
    const float s1 = st[1];
    const float s2 = st[2];
    const float x = bf16f(in_row[c]);
    st[0] = s1;
    st[1] = s2;
    st[2] = x;

    const float* w = conv_w + static_cast<size_t>(c) * 4;
    const float v = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * x;
    conv_out[c] = hip_bfloat16(v / (1.0f + expf(-v)));
}

__global__ void gdp_conv1d_silu_prefill_split_kernel(
    const hip_bfloat16* __restrict__ v_mat,
    const hip_bfloat16* __restrict__ k_mat,
    const hip_bfloat16* __restrict__ q_mat,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    hip_bfloat16* __restrict__ conv_out,
    int n_tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kVTotal = 9216;
    constexpr int kKTotal = 1536;
    constexpr int kQTotal = 512;
    constexpr int kConvDim = 11264;
    if (c >= kConvDim) return;

    const hip_bfloat16* src = nullptr;
    int src_stride = 0;
    int src_col = 0;
    if (c < kVTotal) {
        src = v_mat;
        src_stride = kVTotal;
        src_col = c;
    } else if (c < kVTotal + kKTotal) {
        src = k_mat;
        src_stride = kKTotal;
        src_col = c - kVTotal;
    } else {
        src = q_mat;
        src_stride = kQTotal;
        src_col = c - (kVTotal + kKTotal);
    }

    float* st = conv_state + static_cast<size_t>(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const float* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int t = 0; t < n_tokens; ++t) {
        const float x = bf16f(src[static_cast<size_t>(t) * src_stride + src_col]);
        const float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        conv_out[static_cast<size_t>(t) * kConvDim + c] = hip_bfloat16(v / (1.0f + expf(-v)));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

__global__ __launch_bounds__(32) void gdp_recurrent_kernel(
    const hip_bfloat16* __restrict__ conv_out,
    const hip_bfloat16* __restrict__ b_proj,
    const hip_bfloat16* __restrict__ a_proj,
    const float* __restrict__ neg_A,
    const float* __restrict__ dt_bias,
    float* __restrict__ state,
    hip_bfloat16* __restrict__ out,
    int n_tokens) {
    const int hv = blockIdx.x;
    const int v_qtr = blockIdx.y;
    const int lane = threadIdx.x;
    if (hv >= 96 || v_qtr >= 4) return;

    const int h = hv / 12;
    const int v_idx = v_qtr * 8 + (lane >> 2);
    const int k_qtr = lane & 3;
    const int k_off = k_qtr * 16;

    constexpr int kM = 3;
    constexpr int kV = 32;
    constexpr int kK = 64;
    constexpr int kKsub = 16;
    constexpr int kVdim = 96 * kV;
    constexpr int kKdim = 8 * kK;
    constexpr int kConvDim = kM * kVdim + (kM + 1) * kKdim;

    __shared__ float s_kq[kK];
    float* sh = state + static_cast<size_t>(hv) * kV * kK + static_cast<size_t>(v_idx) * kK + k_off;

    float reg_h[kKsub];
    #pragma unroll
    for (int i = 0; i < kKsub; ++i) reg_h[i] = sh[i];

    const float nA = neg_A[hv];
    const float dtb = dt_bias[hv];

    for (int t = 0; t < n_tokens; ++t) {
        const hip_bfloat16* crow = conv_out + static_cast<size_t>(t) * kConvDim;
        const float ax = bf16f(a_proj[static_cast<size_t>(t) * 96 + hv]) + dtb;
        const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
        const float decay = expf(nA * sp);
        #pragma unroll
        for (int i = 0; i < kKsub; ++i) reg_h[i] *= decay;

        for (int s = 0; s < kM; ++s) {
            const hip_bfloat16* kptr = crow + kM * kVdim + s * kKdim + h * kK;
            const float k0 = bf16f(kptr[lane]);
            const float k1 = bf16f(kptr[lane + 32]);
            const float k_norm = rsqrtf(wave_sum(k0 * k0 + k1 * k1) + kL2Eps);
            s_kq[lane] = k0 * k_norm;
            s_kq[lane + 32] = k1 * k_norm;

            const float bv = bf16f(b_proj[static_cast<size_t>(t) * (kM * 96) + s * 96 + hv]);
            const float beta = 1.0f / (1.0f + expf(-bv));
            const float v_val = bf16f(crow[s * kVdim + hv * kV + v_idx]);

            float mem = 0.0f;
            #pragma unroll
            for (int i = 0; i < kKsub; ++i) mem = fmaf(reg_h[i], s_kq[k_off + i], mem);
            mem += __shfl_xor(mem, 1, 32);
            mem += __shfl_xor(mem, 2, 32);
            const float delta = (v_val - mem) * beta;
            #pragma unroll
            for (int i = 0; i < kKsub; ++i) reg_h[i] = fmaf(delta, s_kq[k_off + i], reg_h[i]);
        }

        const hip_bfloat16* qptr = crow + kM * kVdim + kM * kKdim + h * kK;
        const float q0 = bf16f(qptr[lane]);
        const float q1 = bf16f(qptr[lane + 32]);
        const float q_norm = rsqrtf(wave_sum(q0 * q0 + q1 * q1) + kL2Eps) * 0.125f;
        s_kq[lane] = q0 * q_norm;
        s_kq[lane + 32] = q1 * q_norm;

        float o_val = 0.0f;
        #pragma unroll
        for (int i = 0; i < kKsub; ++i) o_val = fmaf(reg_h[i], s_kq[k_off + i], o_val);
        o_val += __shfl_xor(o_val, 1, 32);
        o_val += __shfl_xor(o_val, 2, 32);
        if (k_qtr == 0) out[static_cast<size_t>(t) * kVdim + hv * kV + v_idx] = hip_bfloat16(o_val);
    }

    #pragma unroll
    for (int i = 0; i < kKsub; ++i) sh[i] = reg_h[i];
}

__global__ __launch_bounds__(256) void gdp_gated_group_rmsnorm_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ z,
    const hip_bfloat16* __restrict__ weight,
    hip_bfloat16* __restrict__ out,
    int rows, int dim, int group_size) {
    const int row = blockIdx.x;
    const int grp = blockIdx.y;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t base = static_cast<size_t>(row) * dim + static_cast<size_t>(grp) * group_size;
    const int g_off = grp * group_size;

    __shared__ float wsum[8];
    float sum = 0.0f;
    if ((group_size & 7) == 0) {
        const int vgs = group_size >> 3;
        const auto* xv = reinterpret_cast<const uint4*>(x + base);
        const auto* zv = reinterpret_cast<const uint4*>(z + base);
        const auto* wv = reinterpret_cast<const uint4*>(weight + g_off);
        auto* ov = reinterpret_cast<uint4*>(out + base);
        for (int c = tid; c < vgs; c += 256) {
            const uint4 xp = xv[c];
            const uint4 zp = zv[c];
            const hip_bfloat16* xh = reinterpret_cast<const hip_bfloat16*>(&xp);
            const hip_bfloat16* zh = reinterpret_cast<const hip_bfloat16*>(&zp);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float xval = bf16f(xh[i]);
                const float zval = bf16f(zh[i]);
                const float y = xval * (zval / (1.0f + expf(-zval)));
                sum += y * y;
            }
        }
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(group_size) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int c = tid; c < vgs; c += 256) {
            const uint4 xp = xv[c];
            const uint4 zp = zv[c];
            const uint4 wp = wv[c];
            const hip_bfloat16* xh = reinterpret_cast<const hip_bfloat16*>(&xp);
            const hip_bfloat16* zh = reinterpret_cast<const hip_bfloat16*>(&zp);
            const hip_bfloat16* wh = reinterpret_cast<const hip_bfloat16*>(&wp);
            uint4 op;
            hip_bfloat16* oh = reinterpret_cast<hip_bfloat16*>(&op);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float xval = bf16f(xh[i]);
                const float zval = bf16f(zh[i]);
                const float y = xval * (zval / (1.0f + expf(-zval)));
                oh[i] = hip_bfloat16(y * inv * bf16f(wh[i]));
            }
            ov[c] = op;
        }
    } else {
        for (int c = tid; c < group_size; c += 256) {
            const float xv = bf16f(x[base + c]);
            const float zv = bf16f(z[base + c]);
            const float y = xv * (zv / (1.0f + expf(-zv)));
            sum += y * y;
        }
        sum = wave_sum(sum);
        if (lane == 0) wsum[warp] = sum;
        __syncthreads();
        if (warp == 0) {
            float t = (lane < 8) ? wsum[lane] : 0.0f;
            t += __shfl_xor(t, 4, 32);
            t += __shfl_xor(t, 2, 32);
            t += __shfl_xor(t, 1, 32);
            if (lane == 0) wsum[0] = rsqrtf(t / static_cast<float>(group_size) + kRmsEps);
        }
        __syncthreads();
        const float inv = wsum[0];
        for (int c = tid; c < group_size; c += 256) {
            const float xv = bf16f(x[base + c]);
            const float zv = bf16f(z[base + c]);
            const float y = xv * (zv / (1.0f + expf(-zv)));
            out[base + c] = hip_bfloat16(y * inv * bf16f(weight[g_off + c]));
        }
    }
}

// ---------------------------------------------------------------------------
// NoPE GQA Attention (24 Q heads, 8 KV heads, D = 128)
// ---------------------------------------------------------------------------
__global__ void kv_write_one_kernel(const hip_bfloat16* __restrict__ k,
                                    const hip_bfloat16* __restrict__ v,
                                    hip_bfloat16* __restrict__ k_cache,
                                    hip_bfloat16* __restrict__ v_cache,
                                    const int32_t* __restrict__ pos_dev,
                                    int kv_heads, int max_seq, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kv_heads * head_dim;
    if (i >= total) return;
    const int kvh = i / head_dim;
    const int d = i % head_dim;
    const int p = *pos_dev;
    const size_t dst = (static_cast<size_t>(kvh) * max_seq + p) * head_dim + d;
    k_cache[dst] = k[i];
    v_cache[dst] = v[i];
}

__global__ void kv_write_batch_kernel(const hip_bfloat16* __restrict__ k,
                                      const hip_bfloat16* __restrict__ v,
                                      hip_bfloat16* __restrict__ k_cache,
                                      hip_bfloat16* __restrict__ v_cache,
                                      int pos0, int n_tokens, int kv_heads,
                                      int max_seq, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * kv_heads * head_dim;
    if (i >= total) return;
    const int d = i % head_dim;
    const int rem = i / head_dim;
    const int kvh = rem % kv_heads;
    const int t = rem / kv_heads;
    const size_t dst = (static_cast<size_t>(kvh) * max_seq + (pos0 + t)) * head_dim + d;
    k_cache[dst] = k[i];
    v_cache[dst] = v[i];
}

__global__ void kv_write_batch_dev_kernel(const hip_bfloat16* __restrict__ k,
                                          const hip_bfloat16* __restrict__ v,
                                          hip_bfloat16* __restrict__ k_cache,
                                          hip_bfloat16* __restrict__ v_cache,
                                          const int32_t* __restrict__ pos0_dev, int n_tokens,
                                          int kv_heads, int max_seq, int head_dim) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = n_tokens * kv_heads * head_dim;
    if (i >= total) return;
    const int pos0 = *pos0_dev;
    const int d = i % head_dim;
    const int rem = i / head_dim;
    const int kvh = rem % kv_heads;
    const int t = rem / kv_heads;
    const size_t dst = (static_cast<size_t>(kvh) * max_seq + (pos0 + t)) * head_dim + d;
    k_cache[dst] = k[i];
    v_cache[dst] = v[i];
}

__global__ __launch_bounds__(32) void gqa_decode_splitk_s1_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ seq_len,
    float* __restrict__ partial_buf,
    int max_seq) {
    const int split = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x;
    if (kvh >= 8) return;

    const int len = *seq_len;
    const int chunk = (len + kGqaSplits - 1) / kGqaSplits;
    const int t0 = split * chunk;
    const int t1 = (t0 + chunk < len) ? (t0 + chunk) : len;

    if (t0 >= len) {
        for (int g = 0; g < 3; ++g) {
            const int head = kvh * 3 + g;
            float* p_out = partial_buf + static_cast<size_t>(head * kGqaSplits + split) * kGqaPartialStride;
            if (lane == 0) {
                p_out[0] = -1.0e30f;
                p_out[1] = 0.0f;
            }
        }
        return;
    }

    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;
    float qf[3][4];
    float acc[3][4];
    float m[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
    float l[3] = {0.0f, 0.0f, 0.0f};

    const uint2* q4 = reinterpret_cast<const uint2*>(q);
    for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        const uint2 qp = q4[head * 32 + lane];
        const hip_bfloat16* qh = reinterpret_cast<const hip_bfloat16*>(&qp);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            qf[g][u] = bf16f(qh[u]) * kScaleLog2E;
            acc[g][u] = 0.0f;
        }
    }

    const uint2* k4 = reinterpret_cast<const uint2*>(k_cache) + static_cast<size_t>(kvh) * max_seq * 32;
    const uint2* v4 = reinterpret_cast<const uint2*>(v_cache) + static_cast<size_t>(kvh) * max_seq * 32;

    for (int t = t0; t < t1; ++t) {
        const size_t idx4 = static_cast<size_t>(t) * 32 + lane;
        const uint2 kp = k4[idx4];
        const uint2 vp = v4[idx4];
        const hip_bfloat16* kh = reinterpret_cast<const hip_bfloat16*>(&kp);
        const hip_bfloat16* vh = reinterpret_cast<const hip_bfloat16*>(&vp);

        float kf[4], vf[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            kf[u] = bf16f(kh[u]);
            vf[u] = bf16f(vh[u]);
        }

        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) dot = fmaf(qf[g][u], kf[u], dot);
            dot = wave_sum(dot);
            const float nm = fmaxf(m[g], dot);
            const float os = exp2f(m[g] - nm);
            const float ns = exp2f(dot - nm);
            #pragma unroll
            for (int u = 0; u < 4; ++u) acc[g][u] = fmaf(ns, vf[u], acc[g][u] * os);
            l[g] = l[g] * os + ns;
            m[g] = nm;
        }
    }

    for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        float* p_out = partial_buf + static_cast<size_t>(head * kGqaSplits + split) * kGqaPartialStride;
        if (lane == 0) {
            p_out[0] = m[g];
            p_out[1] = l[g];
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            p_out[2 + lane * 4 + u] = acc[g][u];
        }
    }
}

__global__ __launch_bounds__(128) void gqa_decode_splitk_s2_kernel(
    const float* __restrict__ partial_buf,
    hip_bfloat16* __restrict__ out,
    int q_heads) {
    const int head = blockIdx.x;
    const int d = threadIdx.x;
    if (head >= q_heads) return;

    const float* base = partial_buf + static_cast<size_t>(head * kGqaSplits) * kGqaPartialStride;
    float m_max = -1.0e30f;
    for (int s = 0; s < kGqaSplits; ++s) {
        const float ms = base[s * kGqaPartialStride + 0];
        if (ms > m_max) m_max = ms;
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int s = 0; s < kGqaSplits; ++s) {
        const float* ps = base + s * kGqaPartialStride;
        const float ls = ps[1];
        if (ls > 0.0f) {
            const float w = exp2f(ps[0] - m_max);
            l_sum += ls * w;
            acc += ps[2 + d] * w;
        }
    }
    out[head * 128 + d] = hip_bfloat16(l_sum > 0.0f ? (acc / l_sum) : 0.0f);
}

// 3Q-per-KV Causal Prefill Attention: grid=(n_tokens, 8), loads K/V once for all 3 Q heads.
__global__ __launch_bounds__(32) void gqa_prefill_causal_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ out,
    int pos0, int n_tokens, int max_seq) {
    const int t = blockIdx.x;
    const int kvh = blockIdx.y;
    const int lane = threadIdx.x;
    if (t >= n_tokens || kvh >= 8) return;

    const int limit = pos0 + t + 1;
    constexpr float kScaleLog2E = 0.08838834764831845f * 1.4426950408889634f;

    float qf[3][4];
    float acc[3][4];
    float m[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
    float l[3] = {0.0f, 0.0f, 0.0f};

    const uint2* q4 = reinterpret_cast<const uint2*>(q + static_cast<size_t>(t) * 24 * 128);
    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        const uint2 qp = q4[head * 32 + lane];
        const hip_bfloat16* qh = reinterpret_cast<const hip_bfloat16*>(&qp);
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            qf[g][u] = bf16f(qh[u]) * kScaleLog2E;
            acc[g][u] = 0.0f;
        }
    }

    const uint2* k4 = reinterpret_cast<const uint2*>(k_cache) + static_cast<size_t>(kvh) * max_seq * 32;
    const uint2* v4 = reinterpret_cast<const uint2*>(v_cache) + static_cast<size_t>(kvh) * max_seq * 32;

    for (int s = 0; s < limit; ++s) {
        const size_t idx4 = static_cast<size_t>(s) * 32 + lane;
        const uint2 kp = k4[idx4];
        const uint2 vp = v4[idx4];
        const hip_bfloat16* kh = reinterpret_cast<const hip_bfloat16*>(&kp);
        const hip_bfloat16* vh = reinterpret_cast<const hip_bfloat16*>(&vp);
        float kf[4], vf[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            kf[u] = bf16f(kh[u]);
            vf[u] = bf16f(vh[u]);
        }
        #pragma unroll
        for (int g = 0; g < 3; ++g) {
            float dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) dot = fmaf(qf[g][u], kf[u], dot);
            dot = wave_sum(dot);
            const float nm = fmaxf(m[g], dot);
            const float os = exp2f(m[g] - nm);
            const float ns = exp2f(dot - nm);
            #pragma unroll
            for (int u = 0; u < 4; ++u) acc[g][u] = fmaf(ns, vf[u], acc[g][u] * os);
            l[g] = l[g] * os + ns;
            m[g] = nm;
        }
    }

    #pragma unroll
    for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        hip_bfloat16* out_row = out + (static_cast<size_t>(t) * 24 + head) * 128 + lane * 4;
        const float inv_l = l[g] > 0.0f ? (1.0f / l[g]) : 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) out_row[u] = hip_bfloat16(acc[g][u] * inv_l);
    }
}

template <int Epilogue>
__device__ __forceinline__ void dummy_unused_guard() {}

template <int Epilogue>
void dispatch_u4(const uint8_t* qw, const __half* scales, const __half* mins,
                 const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                 int rows, int cols, hipStream_t stream) {
    if ((Epilogue == 0 || Epilogue == 4) && rows <= 1024 && cols >= 1024) {
        u4a16_g32_gemv_1row_kernel<Epilogue><<<dim3(rows), dim3(128), 0, stream>>>(
            qw, scales, mins, x, gate, y, rows, cols);
    } else {
        u4a16_g32_gemv_4row_kernel<Epilogue><<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
            qw, scales, mins, x, gate, y, rows, cols);
    }
}

template <int Epilogue>
void dispatch_w8(const int8_t* w, const float* scale, const hip_bfloat16* x,
                 const hip_bfloat16* gate, hip_bfloat16* y,
                 int rows, int cols, hipStream_t stream) {
    if ((Epilogue == 0 || Epilogue == 4) && rows <= 1024 && cols >= 1024) {
        w8a16_gemv_1row_kernel<Epilogue><<<dim3(rows), dim3(128), 0, stream>>>(
            w, scale, x, gate, y, rows, cols);
    } else {
        w8a16_gemv_4row_kernel<Epilogue><<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
            w, scale, x, gate, y, rows, cols);
    }
}

template <int Epilogue>
void dispatch_bf16(const hip_bfloat16* w, const hip_bfloat16* x,
                   const hip_bfloat16* gate, hip_bfloat16* y,
                   int rows, int cols, hipStream_t stream) {
    if (cols == 256) {
        bf16_gemv_c256_kernel<Epilogue><<<dim3((rows + 15) / 16), dim3(128), 0, stream>>>(
            w, x, gate, y, rows);
    } else if ((Epilogue == 0 || Epilogue == 4) && rows <= 1024 && cols >= 1024) {
        bf16_gemv_1row_kernel<Epilogue><<<dim3(rows), dim3(128), 0, stream>>>(
            w, x, gate, y, rows, cols);
    } else {
        bf16_gemv_4row_kernel<Epilogue><<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
            w, x, gate, y, rows, cols);
    }
}

// ---------------------------------------------------------------------------
// Small-M (M = 2..6) Direct-Load GEMMs (reads weights once, zero d_dequant)
// ---------------------------------------------------------------------------
template <int M, int Epilogue>
__global__ __launch_bounds__(128) void u4a16_g32_gemm_smallm_4row_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const int vec8_cols = cols >> 3;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * num_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);

        float g_dot[M];
        float x_sum[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            g_dot[m] = 0.0f;
            x_sum[m] = 0.0f;
        }

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            float qf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                qf[2 * j] = static_cast<float>((w >> (8 * j)) & 0x0Fu);
                qf[2 * j + 1] = static_cast<float>((w >> (8 * j + 4)) & 0x0Fu);
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xval = bf16f(xp[i]);
                    g_dot[m] = fmaf(qf[i], xval, g_dot[m]);
                    x_sum[m] += xval;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(g_dot[m], sc, fmaf(x_sum[m], mn, acc[m]));
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = wave_sum(acc[m]);
        if (lane == 0) {
            hip_bfloat16* ym = y + static_cast<size_t>(m) * rows;
            ym[row] = hip_bfloat16(apply_epilogue(acc[m], row, Epilogue, gate, ym));
        }
    }
}

template <int M, int Epilogue>
__global__ __launch_bounds__(128) void w8a16_gemm_smallm_4row_kernel(
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    const int vec8_cols = cols >> 3;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        float qf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = static_cast<float>(q[i]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 x0 = x_vec[static_cast<size_t>(m) * vec8_cols + chunk * 2];
            const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[m] = fmaf(qf[i], bf16f(xv0[i]), acc[m]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = static_cast<float>(q[i + 8]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 x1 = x_vec[static_cast<size_t>(m) * vec8_cols + chunk * 2 + 1];
            const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[m] = fmaf(qf[i], bf16f(xv1[i]), acc[m]);
        }
    }

    const float sc = scale[row];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float v = wave_sum(acc[m]) * sc;
        if (lane == 0) {
            hip_bfloat16* ym = y + static_cast<size_t>(m) * rows;
            ym[row] = hip_bfloat16(apply_epilogue(v, row, Epilogue, gate, ym));
        }
    }
}

template <int M, int Epilogue>
__global__ __launch_bounds__(128) void bf16_gemm_smallm_4row_kernel(
    const hip_bfloat16* __restrict__ w,
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ gate,
    hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int vec8_cols = cols >> 3;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int c = lane; c < vec8_cols; c += 32) {
        const uint4 wv = weights[c];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] = bf16f(wp[i]);

        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + c];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[m] = fmaf(wf[i], bf16f(xp[i]), acc[m]);
        }
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = wave_sum(acc[m]);
        if (lane == 0) {
            hip_bfloat16* ym = y + static_cast<size_t>(m) * rows;
            ym[row] = hip_bfloat16(apply_epilogue(acc[m], row, Epilogue, gate, ym));
        }
    }
}

template <int M>
__global__ __launch_bounds__(128) void u4a16_g32_lm_head_smallm_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales,
    const __half* __restrict__ mins, const hip_bfloat16* __restrict__ x,
    float* __restrict__ logits, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const int vec8_cols = cols >> 3;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * num_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        float g_dot[M], x_sum[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) { g_dot[m] = 0.0f; x_sum[m] = 0.0f; }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t w = words[u];
            float qf[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                qf[2 * j] = static_cast<float>((w >> (8 * j)) & 0x0Fu);
                qf[2 * j + 1] = static_cast<float>((w >> (8 * j + 4)) & 0x0Fu);
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xval = bf16f(xp[i]);
                    g_dot[m] = fmaf(qf[i], xval, g_dot[m]);
                    x_sum[m] += xval;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(g_dot[m], sc, fmaf(x_sum[m], mn, acc[m]));
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = wave_sum(acc[m]);
        if (lane == 0) logits[static_cast<size_t>(m) * rows + row] = acc[m];
    }
}

template <int M>
__global__ __launch_bounds__(128) void w8a16_lm_head_smallm_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, float* __restrict__ logits,
    int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const auto* weights = reinterpret_cast<const int4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    const int vec16_cols = cols >> 4;
    const int vec8_cols = cols >> 3;

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 packed = weights[chunk];
        const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
        float qf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = static_cast<float>(q[i]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 x0 = x_vec[static_cast<size_t>(m) * vec8_cols + chunk * 2];
            const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[m] = fmaf(qf[i], bf16f(xv0[i]), acc[m]);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) qf[i] = static_cast<float>(q[i + 8]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 x1 = x_vec[static_cast<size_t>(m) * vec8_cols + chunk * 2 + 1];
            const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[m] = fmaf(qf[i], bf16f(xv1[i]), acc[m]);
        }
    }
    const float sc = scale[row];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float v = wave_sum(acc[m]) * sc;
        if (lane == 0) logits[static_cast<size_t>(m) * rows + row] = v;
    }
}

template <int M>
__global__ __launch_bounds__(128) void bf16_lm_head_smallm_kernel(
    const hip_bfloat16* __restrict__ w, const hip_bfloat16* __restrict__ x,
    float* __restrict__ logits, int rows, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int vec8_cols = cols >> 3;
    const auto* weights = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * cols);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int c = lane; c < vec8_cols; c += 32) {
        const uint4 wv = weights[c];
        const hip_bfloat16* wp = reinterpret_cast<const hip_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) wf[i] = bf16f(wp[i]);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + c];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[m] = fmaf(wf[i], bf16f(xp[i]), acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = wave_sum(acc[m]);
        if (lane == 0) logits[static_cast<size_t>(m) * rows + row] = acc[m];
    }
}

__global__ void gdp_conv1d_silu_prefill_split_ckpt_kernel(
    const hip_bfloat16* __restrict__ v_mat,
    const hip_bfloat16* __restrict__ k_mat,
    const hip_bfloat16* __restrict__ q_mat,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    hip_bfloat16* __restrict__ conv_out,
    float* __restrict__ conv_ckpts,
    int n_tokens) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int kVTotal = 9216;
    constexpr int kKTotal = 1536;
    constexpr int kQTotal = 512;
    constexpr int kConvDim = 11264;
    if (c >= kConvDim) return;

    const hip_bfloat16* src = nullptr;
    int src_stride = 0;
    int src_col = 0;
    if (c < kVTotal) {
        src = v_mat;
        src_stride = kVTotal;
        src_col = c;
    } else if (c < kVTotal + kKTotal) {
        src = k_mat;
        src_stride = kKTotal;
        src_col = c - kVTotal;
    } else {
        src = q_mat;
        src_stride = kQTotal;
        src_col = c - (kVTotal + kKTotal);
    }

    float* st = conv_state + static_cast<size_t>(c) * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const float* w = conv_w + static_cast<size_t>(c) * 4;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    for (int t = 0; t < n_tokens; ++t) {
        const float x = bf16f(src[static_cast<size_t>(t) * src_stride + src_col]);
        const float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        conv_out[static_cast<size_t>(t) * kConvDim + c] = hip_bfloat16(v / (1.0f + expf(-v)));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_ckpts != nullptr) {
            float* ck = conv_ckpts + (static_cast<size_t>(t) * kConvDim + c) * 3;
            ck[0] = s0;
            ck[1] = s1;
            ck[2] = s2;
        }
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

template <int M>
void dispatch_u4_smallm_ep(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                           int rows, int cols, int epilogue, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (epilogue == 1) u4a16_g32_gemm_smallm_4row_kernel<M, 1><<<grid, block, 0, stream>>>(qw, scales, mins, x, gate, y, rows, cols);
    else if (epilogue == 2) u4a16_g32_gemm_smallm_4row_kernel<M, 2><<<grid, block, 0, stream>>>(qw, scales, mins, x, gate, y, rows, cols);
    else if (epilogue == 3) u4a16_g32_gemm_smallm_4row_kernel<M, 3><<<grid, block, 0, stream>>>(qw, scales, mins, x, gate, y, rows, cols);
    else if (epilogue == 4) u4a16_g32_gemm_smallm_4row_kernel<M, 4><<<grid, block, 0, stream>>>(qw, scales, mins, x, gate, y, rows, cols);
    else u4a16_g32_gemm_smallm_4row_kernel<M, 0><<<grid, block, 0, stream>>>(qw, scales, mins, x, gate, y, rows, cols);
}

template <int M>
void dispatch_w8_smallm_ep(const int8_t* w, const float* scale, const hip_bfloat16* x,
                           const hip_bfloat16* gate, hip_bfloat16* y,
                           int rows, int cols, int epilogue, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (epilogue == 1) w8a16_gemm_smallm_4row_kernel<M, 1><<<grid, block, 0, stream>>>(w, scale, x, gate, y, rows, cols);
    else if (epilogue == 2) w8a16_gemm_smallm_4row_kernel<M, 2><<<grid, block, 0, stream>>>(w, scale, x, gate, y, rows, cols);
    else if (epilogue == 3) w8a16_gemm_smallm_4row_kernel<M, 3><<<grid, block, 0, stream>>>(w, scale, x, gate, y, rows, cols);
    else if (epilogue == 4) w8a16_gemm_smallm_4row_kernel<M, 4><<<grid, block, 0, stream>>>(w, scale, x, gate, y, rows, cols);
    else w8a16_gemm_smallm_4row_kernel<M, 0><<<grid, block, 0, stream>>>(w, scale, x, gate, y, rows, cols);
}

template <int M>
void dispatch_bf16_smallm_ep(const hip_bfloat16* w, const hip_bfloat16* x,
                             const hip_bfloat16* gate, hip_bfloat16* y,
                             int rows, int cols, int epilogue, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (epilogue == 1) bf16_gemm_smallm_4row_kernel<M, 1><<<grid, block, 0, stream>>>(w, x, gate, y, rows, cols);
    else if (epilogue == 2) bf16_gemm_smallm_4row_kernel<M, 2><<<grid, block, 0, stream>>>(w, x, gate, y, rows, cols);
    else if (epilogue == 3) bf16_gemm_smallm_4row_kernel<M, 3><<<grid, block, 0, stream>>>(w, x, gate, y, rows, cols);
    else if (epilogue == 4) bf16_gemm_smallm_4row_kernel<M, 4><<<grid, block, 0, stream>>>(w, x, gate, y, rows, cols);
    else bf16_gemm_smallm_4row_kernel<M, 0><<<grid, block, 0, stream>>>(w, x, gate, y, rows, cols);
}

}  // namespace

// ---------------------------------------------------------------------------
// Host launch wrappers
// ---------------------------------------------------------------------------
void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, hipStream_t stream) {
    dispatch_u4<0>(qw, scales, mins, x, nullptr, y, rows, cols, stream);
}

void launch_u4a16_g32_gemv_relu2(const uint8_t* qw, const __half* scales, const __half* mins,
                                 const hip_bfloat16* x, hip_bfloat16* y,
                                 int rows, int cols, hipStream_t stream) {
    dispatch_u4<1>(qw, scales, mins, x, nullptr, y, rows, cols, stream);
}

void launch_u4a16_g32_gemv_add(const uint8_t* qw, const __half* scales, const __half* mins,
                               const hip_bfloat16* x, hip_bfloat16* y,
                               int rows, int cols, hipStream_t stream) {
    dispatch_u4<2>(qw, scales, mins, x, nullptr, y, rows, cols, stream);
}

void launch_u4a16_g32_gemv_gated_add(const uint8_t* qw, const __half* scales, const __half* mins,
                                     const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                     int rows, int cols, hipStream_t stream) {
    dispatch_u4<3>(qw, scales, mins, x, gate, y, rows, cols, stream);
}

void launch_u4a16_g32_gemv_gated_store(const uint8_t* qw, const __half* scales, const __half* mins,
                                       const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                       int rows, int cols, hipStream_t stream) {
    dispatch_u4<4>(qw, scales, mins, x, gate, y, rows, cols, stream);
}

void launch_w8a16_gemv(const int8_t* w, const float* scale, const hip_bfloat16* x,
                       hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_w8<0>(w, scale, x, nullptr, y, rows, cols, stream);
}

void launch_w8a16_gemv_relu2(const int8_t* w, const float* scale, const hip_bfloat16* x,
                             hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_w8<1>(w, scale, x, nullptr, y, rows, cols, stream);
}

void launch_w8a16_gemv_add(const int8_t* w, const float* scale, const hip_bfloat16* x,
                           hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_w8<2>(w, scale, x, nullptr, y, rows, cols, stream);
}

void launch_w8a16_gemv_gated_add(const int8_t* w, const float* scale, const hip_bfloat16* x,
                                 const hip_bfloat16* gate, hip_bfloat16* y,
                                 int rows, int cols, hipStream_t stream) {
    dispatch_w8<3>(w, scale, x, gate, y, rows, cols, stream);
}

void launch_w8a16_gemv_gated_store(const int8_t* w, const float* scale, const hip_bfloat16* x,
                                   const hip_bfloat16* gate, hip_bfloat16* y,
                                   int rows, int cols, hipStream_t stream) {
    dispatch_w8<4>(w, scale, x, gate, y, rows, cols, stream);
}

void launch_bf16_gemv(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* y,
                      int rows, int cols, hipStream_t stream) {
    dispatch_bf16<0>(w, x, nullptr, y, rows, cols, stream);
}

void launch_bf16_gemv_relu2(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* y,
                            int rows, int cols, hipStream_t stream) {
    dispatch_bf16<1>(w, x, nullptr, y, rows, cols, stream);
}

void launch_bf16_gemv_add(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* y,
                          int rows, int cols, hipStream_t stream) {
    dispatch_bf16<2>(w, x, nullptr, y, rows, cols, stream);
}

void launch_bf16_gemv_gated_add(const hip_bfloat16* w, const hip_bfloat16* x,
                                const hip_bfloat16* gate, hip_bfloat16* y,
                                int rows, int cols, hipStream_t stream) {
    dispatch_bf16<3>(w, x, gate, y, rows, cols, stream);
}

void launch_bf16_gemv_gated_store(const hip_bfloat16* w, const hip_bfloat16* x,
                                  const hip_bfloat16* gate, hip_bfloat16* y,
                                  int rows, int cols, hipStream_t stream) {
    dispatch_bf16<4>(w, x, gate, y, rows, cols, stream);
}

void launch_w8a16_lm_head(const int8_t* w, const float* scale, const hip_bfloat16* x,
                          float* logits, int rows, int cols, hipStream_t stream) {
    w8a16_lm_head_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
        w, scale, x, logits, rows, cols);
}

void launch_bf16_lm_head(const hip_bfloat16* w, const hip_bfloat16* x,
                         float* logits, int rows, int cols, hipStream_t stream) {
    bf16_lm_head_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
        w, x, logits, rows, cols);
}

void launch_u4a16_g32_lm_head(const uint8_t* qw, const __half* scales, const __half* mins,
                              const hip_bfloat16* x, float* logits,
                              int rows, int cols, hipStream_t stream) {
    u4a16_g32_lm_head_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
        qw, scales, mins, x, logits, rows, cols);
}

void launch_w8a16_dequant_bf16(const int8_t* w, const float* scale, hip_bfloat16* out,
                               size_t num_vec16, int vec16_cols, hipStream_t stream) {
    w8a16_dequant_bf16_kernel<<<dim3(static_cast<unsigned int>((num_vec16 + 255) / 256)), dim3(256), 0, stream>>>(
        w, scale, out, num_vec16, vec16_cols);
}

void launch_u4a16_g32_dequant_bf16(const uint8_t* qw, const __half* scales, const __half* mins,
                                   hip_bfloat16* out, size_t num_groups, hipStream_t stream) {
    u4a16_g32_dequant_bf16_kernel<<<dim3(static_cast<unsigned int>((num_groups + 255) / 256)), dim3(256), 0, stream>>>(
        qw, scales, mins, out, num_groups);
}

void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight, hip_bfloat16* y,
                    int rows, int cols, hipStream_t stream) {
    rmsnorm_bf16_kernel<<<dim3(rows), dim3(256), 0, stream>>>(x, weight, y, rows, cols);
}

void launch_rmsnorm_film(const hip_bfloat16* x, const hip_bfloat16* weight,
                         const hip_bfloat16* scale, const hip_bfloat16* shift,
                         hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    rmsnorm_film_bf16_kernel<<<dim3(rows), dim3(256), 0, stream>>>(x, weight, scale, shift, y, rows, cols);
}

void launch_adapter_gate_mul(const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                             int rows, int rank, hipStream_t stream) {
    adapter_gate_mul_kernel<<<dim3((rows * rank + 255) / 256), dim3(256), 0, stream>>>(x, gate, y, rows, rank);
}

void launch_relu2(hip_bfloat16* x, int n, hipStream_t stream) {
    relu2_bf16_kernel<<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(x, n);
}

void launch_residual_add(hip_bfloat16* y, const hip_bfloat16* x, int n, hipStream_t stream) {
    residual_add_kernel<<<dim3((n + 255) / 256), dim3(256), 0, stream>>>(y, x, n);
}

void launch_gated_residual_add(hip_bfloat16* y, const hip_bfloat16* x,
                               const hip_bfloat16* gate, int rows, int cols, hipStream_t stream) {
    gated_residual_add_kernel<<<dim3((rows * cols + 255) / 256), dim3(256), 0, stream>>>(
        y, x, gate, rows, cols);
}

void launch_seam_entry(const hip_bfloat16* state, const hip_bfloat16* input_h,
                       const hip_bfloat16* entry_norm, const hip_bfloat16* entry_scale,
                       const hip_bfloat16* entry_shift, const hip_bfloat16* input_mix,
                       hip_bfloat16* loop_input, hip_bfloat16* out_h,
                       int rows, int cols, int k, hipStream_t stream) {
    seam_entry_kernel<<<dim3(rows), dim3(256), 0, stream>>>(
        state, input_h, entry_norm, entry_scale, entry_shift, input_mix, loop_input, out_h, rows, cols, k);
}

void launch_state_update_exit(hip_bfloat16* state, const hip_bfloat16* new_h,
                              const hip_bfloat16* proj_out, const float* proj_bias,
                              const float* alpha, const hip_bfloat16* exit_gate,
                              int rows, int cols, hipStream_t stream) {
    state_update_exit_kernel<<<dim3((rows * cols + 255) / 256), dim3(256), 0, stream>>>(
        state, new_h, proj_out, proj_bias, alpha, exit_gate, rows, cols);
}

void launch_gdp_conv1d_silu_decode(const hip_bfloat16* in_row, float* conv_state,
                                   const float* conv_w, hip_bfloat16* conv_out,
                                   int conv_dim, hipStream_t stream) {
    gdp_conv1d_silu_decode_kernel<<<dim3((conv_dim + 255) / 256), dim3(256), 0, stream>>>(
        in_row, conv_state, conv_w, conv_out, conv_dim);
}

void launch_gdp_conv1d_silu_prefill_split(const hip_bfloat16* v_mat,
                                          const hip_bfloat16* k_mat,
                                          const hip_bfloat16* q_mat,
                                          float* conv_state, const float* conv_w,
                                          hip_bfloat16* conv_out, int n_tokens,
                                          hipStream_t stream) {
    gdp_conv1d_silu_prefill_split_kernel<<<dim3((11264 + 255) / 256), dim3(256), 0, stream>>>(
        v_mat, k_mat, q_mat, conv_state, conv_w, conv_out, n_tokens);
}

void launch_gdp_recurrent(const hip_bfloat16* conv_out, const hip_bfloat16* b_proj,
                          const hip_bfloat16* a_proj, const float* neg_A,
                          const float* dt_bias, float* state, hip_bfloat16* out,
                          int n_tokens, hipStream_t stream) {
    gdp_recurrent_kernel<<<dim3(96, 4), dim3(32), 0, stream>>>(
        conv_out, b_proj, a_proj, neg_A, dt_bias, state, out, n_tokens);
}

void launch_gdp_gated_group_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* z,
                                    const hip_bfloat16* weight, hip_bfloat16* out,
                                    int rows, int dim, int group_size, hipStream_t stream) {
    gdp_gated_group_rmsnorm_kernel<<<dim3(rows, dim / group_size), dim3(256), 0, stream>>>(
        x, z, weight, out, rows, dim, group_size);
}

void launch_kv_write_one(const hip_bfloat16* k, const hip_bfloat16* v,
                         hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                         const int32_t* pos_dev, int kv_heads, int max_seq,
                         int head_dim, hipStream_t stream) {
    kv_write_one_kernel<<<dim3((kv_heads * head_dim + 255) / 256), dim3(256), 0, stream>>>(
        k, v, k_cache, v_cache, pos_dev, kv_heads, max_seq, head_dim);
}

void launch_kv_write_batch(const hip_bfloat16* k, const hip_bfloat16* v,
                           hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                           int pos0, int n_tokens, int kv_heads, int max_seq,
                           int head_dim, hipStream_t stream) {
    const int total = n_tokens * kv_heads * head_dim;
    kv_write_batch_kernel<<<dim3((total + 255) / 256), dim3(256), 0, stream>>>(
        k, v, k_cache, v_cache, pos0, n_tokens, kv_heads, max_seq, head_dim);
}

void launch_kv_write_batch_dev(const hip_bfloat16* k, const hip_bfloat16* v,
                               hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                               const int32_t* pos0_dev, int n_tokens, int kv_heads, int max_seq,
                               int head_dim, hipStream_t stream) {
    const int total = n_tokens * kv_heads * head_dim;
    kv_write_batch_dev_kernel<<<dim3((total + 255) / 256), dim3(256), 0, stream>>>(
        k, v, k_cache, v_cache, pos0_dev, n_tokens, kv_heads, max_seq, head_dim);
}

void launch_gqa_decode(const hip_bfloat16* q, const hip_bfloat16* k_cache,
                       const hip_bfloat16* v_cache, const int32_t* seq_len,
                       float* partial_buf, hip_bfloat16* out,
                       int q_heads, int max_seq, hipStream_t stream) {
    gqa_decode_splitk_s1_kernel<<<dim3(kGqaSplits, 8), dim3(32), 0, stream>>>(
        q, k_cache, v_cache, seq_len, partial_buf, max_seq);
    gqa_decode_splitk_s2_kernel<<<dim3(q_heads), dim3(128), 0, stream>>>(
        partial_buf, out, q_heads);
}

void launch_gqa_prefill_causal(const hip_bfloat16* q, const hip_bfloat16* k_cache,
                               const hip_bfloat16* v_cache, hip_bfloat16* out,
                               int pos0, int n_tokens, int max_seq, hipStream_t stream);

void launch_u4a16_g32_gemm_smallm(const uint8_t* qw, const __half* scales, const __half* mins,
                                  const hip_bfloat16* x, hip_bfloat16* y,
                                  int rows, int cols, int m, int epilogue,
                                  const hip_bfloat16* gate, hipStream_t stream) {
    if (m == 2) dispatch_u4_smallm_ep<2>(qw, scales, mins, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 3) dispatch_u4_smallm_ep<3>(qw, scales, mins, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 4) dispatch_u4_smallm_ep<4>(qw, scales, mins, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 5) dispatch_u4_smallm_ep<5>(qw, scales, mins, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 6) dispatch_u4_smallm_ep<6>(qw, scales, mins, x, gate, y, rows, cols, epilogue, stream);
}

void launch_w8a16_gemm_smallm(const int8_t* w, const float* scale, const hip_bfloat16* x,
                              hip_bfloat16* y, int rows, int cols, int m, int epilogue,
                              const hip_bfloat16* gate, hipStream_t stream) {
    if (m == 2) dispatch_w8_smallm_ep<2>(w, scale, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 3) dispatch_w8_smallm_ep<3>(w, scale, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 4) dispatch_w8_smallm_ep<4>(w, scale, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 5) dispatch_w8_smallm_ep<5>(w, scale, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 6) dispatch_w8_smallm_ep<6>(w, scale, x, gate, y, rows, cols, epilogue, stream);
}

void launch_bf16_gemm_smallm(const hip_bfloat16* w, const hip_bfloat16* x,
                             hip_bfloat16* y, int rows, int cols, int m, int epilogue,
                             const hip_bfloat16* gate, hipStream_t stream) {
    if (m == 2) dispatch_bf16_smallm_ep<2>(w, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 3) dispatch_bf16_smallm_ep<3>(w, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 4) dispatch_bf16_smallm_ep<4>(w, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 5) dispatch_bf16_smallm_ep<5>(w, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 6) dispatch_bf16_smallm_ep<6>(w, x, gate, y, rows, cols, epilogue, stream);
}

void launch_u4a16_g32_lm_head_smallm(const uint8_t* qw, const __half* scales, const __half* mins,
                                     const hip_bfloat16* x, float* logits,
                                     int rows, int cols, int m, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (m == 2) u4a16_g32_lm_head_smallm_kernel<2><<<grid, block, 0, stream>>>(qw, scales, mins, x, logits, rows, cols);
    else if (m == 3) u4a16_g32_lm_head_smallm_kernel<3><<<grid, block, 0, stream>>>(qw, scales, mins, x, logits, rows, cols);
    else if (m == 4) u4a16_g32_lm_head_smallm_kernel<4><<<grid, block, 0, stream>>>(qw, scales, mins, x, logits, rows, cols);
    else if (m == 5) u4a16_g32_lm_head_smallm_kernel<5><<<grid, block, 0, stream>>>(qw, scales, mins, x, logits, rows, cols);
    else if (m == 6) u4a16_g32_lm_head_smallm_kernel<6><<<grid, block, 0, stream>>>(qw, scales, mins, x, logits, rows, cols);
}

void launch_w8a16_lm_head_smallm(const int8_t* w, const float* scale, const hip_bfloat16* x,
                                 float* logits, int rows, int cols, int m, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (m == 2) w8a16_lm_head_smallm_kernel<2><<<grid, block, 0, stream>>>(w, scale, x, logits, rows, cols);
    else if (m == 3) w8a16_lm_head_smallm_kernel<3><<<grid, block, 0, stream>>>(w, scale, x, logits, rows, cols);
    else if (m == 4) w8a16_lm_head_smallm_kernel<4><<<grid, block, 0, stream>>>(w, scale, x, logits, rows, cols);
    else if (m == 5) w8a16_lm_head_smallm_kernel<5><<<grid, block, 0, stream>>>(w, scale, x, logits, rows, cols);
    else if (m == 6) w8a16_lm_head_smallm_kernel<6><<<grid, block, 0, stream>>>(w, scale, x, logits, rows, cols);
}

void launch_bf16_lm_head_smallm(const hip_bfloat16* w, const hip_bfloat16* x,
                                 float* logits, int rows, int cols, int m, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (m == 2) bf16_lm_head_smallm_kernel<2><<<grid, block, 0, stream>>>(w, x, logits, rows, cols);
    else if (m == 3) bf16_lm_head_smallm_kernel<3><<<grid, block, 0, stream>>>(w, x, logits, rows, cols);
    else if (m == 4) bf16_lm_head_smallm_kernel<4><<<grid, block, 0, stream>>>(w, x, logits, rows, cols);
    else if (m == 5) bf16_lm_head_smallm_kernel<5><<<grid, block, 0, stream>>>(w, x, logits, rows, cols);
    else if (m == 6) bf16_lm_head_smallm_kernel<6><<<grid, block, 0, stream>>>(w, x, logits, rows, cols);
}

void launch_gdp_conv1d_silu_prefill_split_ckpt(const hip_bfloat16* v_mat,
                                               const hip_bfloat16* k_mat,
                                               const hip_bfloat16* q_mat,
                                               float* conv_state, const float* conv_w,
                                               hip_bfloat16* conv_out, float* conv_ckpts,
                                               int n_tokens, hipStream_t stream) {
    gdp_conv1d_silu_prefill_split_ckpt_kernel<<<dim3((11264 + 255) / 256), dim3(256), 0, stream>>>(
        v_mat, k_mat, q_mat, conv_state, conv_w, conv_out, conv_ckpts, n_tokens);
}

// ---------------------------------------------------------------------------
// RDNA 3.5 BF16 WMMA Causal FlashAttention-2 (24Q / 8KV, D = 128)
// ---------------------------------------------------------------------------
constexpr int kFaBR = 64;
constexpr int kFaBC = 64;
constexpr int kFaPadK = 132;
constexpr int kFaPadV = 68;

__global__ __launch_bounds__(128) void gqa_prefill_wmma_causal_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ out,
    int pos0, int n_tokens, int max_seq) {
    const int q_blk = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / 3;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int lane_m16 = lane_id & 15;
    const int half_id = lane_id >> 4;

    const int q_row_self = q_blk * kFaBR + warp_id * 16 + lane_m16;
    d2_bf16x16 q_frag[8];
    if (q_row_self < n_tokens) {
        const d2_bf16x16* q_ptr = reinterpret_cast<const d2_bf16x16*>(
            q + (static_cast<size_t>(q_row_self) * 24 + qh) * 128);
        #pragma unroll
        for (int c = 0; c < 8; ++c) q_frag[c] = q_ptr[c];
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) q_frag[c][d] = 0;
        }
    }

    __shared__ short lds_K[kFaBC][kFaPadK];
    __shared__ short lds_VT[128][kFaPadV];
    __shared__ short lds_P[4][16 * kFaPadV];

    d2_f32x8 o_acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_row[r] = -1.0e30f;
        l_row[r] = 0.0f;
    }

    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    const int q_block_end = ((q_blk + 1) * kFaBR < n_tokens) ? ((q_blk + 1) * kFaBR) : n_tokens;
    const int max_k = pos0 + q_block_end;
    const int num_kv_blocks = (max_k + kFaBC - 1) / kFaBC;
    const int q_abs_start = pos0 + q_blk * kFaBR;

    const hip_bfloat16* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * 128;
    const hip_bfloat16* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * 128;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        const int kv_local = tid >> 1;
        const int half_row = tid & 1;
        const int k_global = kv_blk * kFaBC + kv_local;

        if (k_global < max_k) {
            const uint4* k_u4 = reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(k_global) * 128);
            const uint4* v_u4 = reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(k_global) * 128);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int u4_idx = half_row * 8 + t;
                const uint4 ku = k_u4[u4_idx];
                const uint4 vu = v_u4[u4_idx];
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{ku.x, ku.y};
                k_lds_u2[1] = uint2{ku.z, ku.w};
                const short* vs = reinterpret_cast<const short*>(&vu);
                #pragma unroll
                for (int d = 0; d < 8; ++d) lds_VT[u4_idx * 8 + d][kv_local] = vs[d];
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int u4_idx = half_row * 8 + t;
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{0u, 0u};
                k_lds_u2[1] = uint2{0u, 0u};
                #pragma unroll
                for (int d = 0; d < 8; ++d) lds_VT[u4_idx * 8 + d][kv_local] = 0;
            }
        }
        __syncthreads();

        d2_f32x8 s_acc[4];
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) s_acc[n_t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            const int k_row = n_t * 16 + lane_m16;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                d2_bf16x16 k_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_K[k_row][c * 16]);
                s_acc[n_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[c], k_frag, s_acc[n_t]);
            }
        }

        const bool fast_causal = (kv_blk * kFaBC + kFaBC - 1 <= q_abs_start);
        if (fast_causal) {
            #pragma unroll
            for (int n_t = 0; n_t < 4; ++n_t) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) s_acc[n_t][r] *= kScaleLog2;
            }
        } else {
            #pragma unroll
            for (int n_t = 0; n_t < 4; ++n_t) {
                const int col_global = kv_blk * kFaBC + n_t * 16 + lane_m16;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int q_abs = q_abs_start + warp_id * 16 + half_id + r * 2;
                    const bool ok = (col_global <= q_abs && col_global < max_k);
                    s_acc[n_t][r] = ok ? (s_acc[n_t][r] * kScaleLog2) : -1.0e30f;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float m_loc = fmaxf(fmaxf(s_acc[0][r], s_acc[1][r]), fmaxf(s_acc[2][r], s_acc[3][r]));
            const float m_blk = half_wave_max(m_loc);
            const float m_new = fmaxf(m_row[r], m_blk);
            const float alpha = exp2f(m_row[r] - m_new);

            #pragma unroll
            for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;

            const float p0 = exp2f(s_acc[0][r] - m_new);
            const float p1 = exp2f(s_acc[1][r] - m_new);
            const float p2 = exp2f(s_acc[2][r] - m_new);
            const float p3 = exp2f(s_acc[3][r] - m_new);

            l_row[r] = l_row[r] * alpha + half_wave_sum(p0 + p1 + p2 + p3);
            m_row[r] = m_new;

            const int p_row = half_id + r * 2;
            lds_P[warp_id][p_row * kFaPadV + 0 * 16 + lane_m16] = f32_to_bf16_bits(p0);
            lds_P[warp_id][p_row * kFaPadV + 1 * 16 + lane_m16] = f32_to_bf16_bits(p1);
            lds_P[warp_id][p_row * kFaPadV + 2 * 16 + lane_m16] = f32_to_bf16_bits(p2);
            lds_P[warp_id][p_row * kFaPadV + 3 * 16 + lane_m16] = f32_to_bf16_bits(p3);
        }
        asm volatile("" ::: "memory");

        #pragma unroll
        for (int c_kv = 0; c_kv < 4; ++c_kv) {
            d2_bf16x16 p_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_P[warp_id][lane_m16 * kFaPadV + c_kv * 16]);
            #pragma unroll
            for (int d_t = 0; d_t < 8; ++d_t) {
                const int v_col = d_t * 16 + lane_m16;
                d2_bf16x16 v_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_VT[v_col][c_kv * 16]);
                o_acc[d_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[d_t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int q_row = q_blk * kFaBR + warp_id * 16 + half_id + r * 2;
        if (q_row >= n_tokens) continue;
        const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        hip_bfloat16* out_ptr = out + (static_cast<size_t>(q_row) * 24 + qh) * 128;
        #pragma unroll
        for (int d_t = 0; d_t < 8; ++d_t) {
            out_ptr[d_t * 16 + lane_m16] = hip_bfloat16(o_acc[d_t][r] * inv_l);
        }
    }
}

void launch_gqa_prefill_causal(const hip_bfloat16* q, const hip_bfloat16* k_cache,
                               const hip_bfloat16* v_cache, hip_bfloat16* out,
                               int pos0, int n_tokens, int max_seq, hipStream_t stream) {
    if (n_tokens >= 16) {
        gqa_prefill_wmma_causal_kernel<<<dim3((n_tokens + kFaBR - 1) / kFaBR, 24), dim3(128), 0, stream>>>(
            q, k_cache, v_cache, out, pos0, n_tokens, max_seq);
    } else {
        gqa_prefill_causal_kernel<<<dim3(n_tokens, 8), dim3(32), 0, stream>>>(
            q, k_cache, v_cache, out, pos0, n_tokens, max_seq);
    }
}

// Device-position variant of gqa_prefill_wmma_causal_kernel: identical body,
// except pos0 is read from device memory (graph-captured spec verify updates
// d_pos before launch, so a host pos0 would be baked as 0 at capture time).
// Used only for verify M = 2..4; the 64-row tile handles n_tokens < kFaBR via
// the q_row_self / q_row guards and zero-filled q_frag, exactly as on the
// host path.
__global__ __launch_bounds__(128) void gqa_prefill_wmma_causal_dev_kernel(
    const hip_bfloat16* __restrict__ q,
    const hip_bfloat16* __restrict__ k_cache,
    const hip_bfloat16* __restrict__ v_cache,
    hip_bfloat16* __restrict__ out,
    const int32_t* __restrict__ pos0_dev, int n_tokens, int max_seq) {
    const int pos0 = *pos0_dev;
    const int q_blk = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / 3;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int lane_m16 = lane_id & 15;
    const int half_id = lane_id >> 4;

    const int q_row_self = q_blk * kFaBR + warp_id * 16 + lane_m16;
    d2_bf16x16 q_frag[8];
    if (q_row_self < n_tokens) {
        const d2_bf16x16* q_ptr = reinterpret_cast<const d2_bf16x16*>(
            q + (static_cast<size_t>(q_row_self) * 24 + qh) * 128);
        #pragma unroll
        for (int c = 0; c < 8; ++c) q_frag[c] = q_ptr[c];
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) q_frag[c][d] = 0;
        }
    }

    __shared__ short lds_K[kFaBC][kFaPadK];
    __shared__ short lds_VT[128][kFaPadV];
    __shared__ short lds_P[4][16 * kFaPadV];

    d2_f32x8 o_acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) o_acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_row[r] = -1.0e30f;
        l_row[r] = 0.0f;
    }

    constexpr float kScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
    const int q_block_end = ((q_blk + 1) * kFaBR < n_tokens) ? ((q_blk + 1) * kFaBR) : n_tokens;
    const int max_k = pos0 + q_block_end;
    const int num_kv_blocks = (max_k + kFaBC - 1) / kFaBC;
    const int q_abs_start = pos0 + q_blk * kFaBR;

    const hip_bfloat16* k_base = k_cache + static_cast<size_t>(kvh) * max_seq * 128;
    const hip_bfloat16* v_base = v_cache + static_cast<size_t>(kvh) * max_seq * 128;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        const int kv_local = tid >> 1;
        const int half_row = tid & 1;
        const int k_global = kv_blk * kFaBC + kv_local;

        if (k_global < max_k) {
            const uint4* k_u4 = reinterpret_cast<const uint4*>(k_base + static_cast<size_t>(k_global) * 128);
            const uint4* v_u4 = reinterpret_cast<const uint4*>(v_base + static_cast<size_t>(k_global) * 128);
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int u4_idx = half_row * 8 + t;
                const uint4 ku = k_u4[u4_idx];
                const uint4 vu = v_u4[u4_idx];
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{ku.x, ku.y};
                k_lds_u2[1] = uint2{ku.z, ku.w};
                const short* vs = reinterpret_cast<const short*>(&vu);
                #pragma unroll
                for (int d = 0; d < 8; ++d) lds_VT[u4_idx * 8 + d][kv_local] = vs[d];
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int u4_idx = half_row * 8 + t;
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{0u, 0u};
                k_lds_u2[1] = uint2{0u, 0u};
                #pragma unroll
                for (int d = 0; d < 8; ++d) lds_VT[u4_idx * 8 + d][kv_local] = 0;
            }
        }
        __syncthreads();

        d2_f32x8 s_acc[4];
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) s_acc[n_t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            const int k_row = n_t * 16 + lane_m16;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                d2_bf16x16 k_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_K[k_row][c * 16]);
                s_acc[n_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[c], k_frag, s_acc[n_t]);
            }
        }

        const bool fast_causal = (kv_blk * kFaBC + kFaBC - 1 <= q_abs_start);
        if (fast_causal) {
            #pragma unroll
            for (int n_t = 0; n_t < 4; ++n_t) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) s_acc[n_t][r] *= kScaleLog2;
            }
        } else {
            #pragma unroll
            for (int n_t = 0; n_t < 4; ++n_t) {
                const int col_global = kv_blk * kFaBC + n_t * 16 + lane_m16;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int q_abs = q_abs_start + warp_id * 16 + half_id + r * 2;
                    const bool ok = (col_global <= q_abs && col_global < max_k);
                    s_acc[n_t][r] = ok ? (s_acc[n_t][r] * kScaleLog2) : -1.0e30f;
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const float m_loc = fmaxf(fmaxf(s_acc[0][r], s_acc[1][r]), fmaxf(s_acc[2][r], s_acc[3][r]));
            const float m_blk = half_wave_max(m_loc);
            const float m_new = fmaxf(m_row[r], m_blk);
            const float alpha = exp2f(m_row[r] - m_new);

            #pragma unroll
            for (int d = 0; d < 8; ++d) o_acc[d][r] *= alpha;

            const float p0 = exp2f(s_acc[0][r] - m_new);
            const float p1 = exp2f(s_acc[1][r] - m_new);
            const float p2 = exp2f(s_acc[2][r] - m_new);
            const float p3 = exp2f(s_acc[3][r] - m_new);

            l_row[r] = l_row[r] * alpha + half_wave_sum(p0 + p1 + p2 + p3);
            m_row[r] = m_new;

            const int p_row = half_id + r * 2;
            lds_P[warp_id][p_row * kFaPadV + 0 * 16 + lane_m16] = f32_to_bf16_bits(p0);
            lds_P[warp_id][p_row * kFaPadV + 1 * 16 + lane_m16] = f32_to_bf16_bits(p1);
            lds_P[warp_id][p_row * kFaPadV + 2 * 16 + lane_m16] = f32_to_bf16_bits(p2);
            lds_P[warp_id][p_row * kFaPadV + 3 * 16 + lane_m16] = f32_to_bf16_bits(p3);
        }
        asm volatile("" ::: "memory");

        #pragma unroll
        for (int c_kv = 0; c_kv < 4; ++c_kv) {
            d2_bf16x16 p_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_P[warp_id][lane_m16 * kFaPadV + c_kv * 16]);
            #pragma unroll
            for (int d_t = 0; d_t < 8; ++d_t) {
                const int v_col = d_t * 16 + lane_m16;
                d2_bf16x16 v_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_VT[v_col][c_kv * 16]);
                o_acc[d_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[d_t]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int q_row = q_blk * kFaBR + warp_id * 16 + half_id + r * 2;
        if (q_row >= n_tokens) continue;
        const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        hip_bfloat16* out_ptr = out + (static_cast<size_t>(q_row) * 24 + qh) * 128;
        #pragma unroll
        for (int d_t = 0; d_t < 8; ++d_t) {
            out_ptr[d_t * 16 + lane_m16] = hip_bfloat16(o_acc[d_t][r] * inv_l);
        }
    }
}

void launch_gqa_prefill_causal_dev(const hip_bfloat16* q, const hip_bfloat16* k_cache,
                                   const hip_bfloat16* v_cache, hip_bfloat16* out,
                                   const int32_t* pos0_dev, int n_tokens, int max_seq, hipStream_t stream) {
    gqa_prefill_wmma_causal_dev_kernel<<<dim3((n_tokens + kFaBR - 1) / kFaBR, 24), dim3(128), 0, stream>>>(
        q, k_cache, v_cache, out, pos0_dev, n_tokens, max_seq);
}

// ---------------------------------------------------------------------------
// Chunked WY-Transform WMMA GDP Prefill (C = 16 tokens -> L = 48 steps)
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void gdp_wy_prep_kernel(
    const hip_bfloat16* __restrict__ conv_out,
    const hip_bfloat16* __restrict__ b_proj,
    const hip_bfloat16* __restrict__ a_proj,
    const float* __restrict__ neg_A,
    const float* __restrict__ dt_bias,
    hip_bfloat16* __restrict__ wy_W,
    hip_bfloat16* __restrict__ wy_U0,
    hip_bfloat16* __restrict__ wy_Kend,
    hip_bfloat16* __restrict__ wy_Qsc,
    hip_bfloat16* __restrict__ wy_Mqk,
    float* __restrict__ wy_decay) {
    const int c = blockIdx.x;
    const int hv = blockIdx.y;
    const int tid = threadIdx.x;
    const int h = hv / 12;
    const int t0 = c * 16;

    constexpr int kM = 3;
    constexpr int kV = 32;
    constexpr int kK = 64;
    constexpr int kVdim = 96 * kV;
    constexpr int kKdim = 8 * kK;
    constexpr int kConvDim = kM * kVdim + (kM + 1) * kKdim;

    __shared__ float lds_K[48][64];
    __shared__ float lds_Q[16][64];
    __shared__ float lds_V[48][32];
    __shared__ float lds_A[48][48];
    __shared__ float lds_T[48][48];
    __shared__ float lds_beta[48];
    __shared__ float lds_G[48];

    // 1. Load K[48,64], Q[16,64], V[48,32], beta[48], G[48]
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        const int j = idx >> 6;
        const int d = idx & 63;
        const int tau = j / 3;
        const int s = j - tau * 3;
        const hip_bfloat16* kptr = conv_out + static_cast<size_t>(t0 + tau) * kConvDim + kM * kVdim + s * kKdim + h * kK;
        lds_K[j][d] = bf16f(kptr[d]);
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int tau = idx >> 6;
        const int d = idx & 63;
        const hip_bfloat16* qptr = conv_out + static_cast<size_t>(t0 + tau) * kConvDim + kM * kVdim + kM * kKdim + h * kK;
        lds_Q[tau][d] = bf16f(qptr[d]);
    }
    for (int idx = tid; idx < 48 * 32; idx += 128) {
        const int j = idx >> 5;
        const int d = idx & 31;
        const int tau = j / 3;
        const int s = j - tau * 3;
        const hip_bfloat16* vptr = conv_out + static_cast<size_t>(t0 + tau) * kConvDim + s * kVdim + hv * kV;
        lds_V[j][d] = bf16f(vptr[d]);
    }
    if (tid < 48) {
        const int tau = tid / 3;
        const int s = tid - tau * 3;
        const float bv = bf16f(b_proj[static_cast<size_t>(t0 + tau) * (kM * 96) + s * 96 + hv]);
        lds_beta[tid] = 1.0f / (1.0f + expf(-bv));
    }
    if (tid == 0) {
        const float nA = neg_A[hv];
        const float dtb = dt_bias[hv];
        float g_run = 0.0f;
        for (int tau = 0; tau < 16; ++tau) {
            const float ax = bf16f(a_proj[static_cast<size_t>(t0 + tau) * 96 + hv]) + dtb;
            const float sp = ax > 20.0f ? ax : log1pf(expf(ax));
            g_run += nA * sp;
            lds_G[3 * tau + 0] = g_run;
            lds_G[3 * tau + 1] = g_run;
            lds_G[3 * tau + 2] = g_run;
        }
        wy_decay[static_cast<size_t>(c) * 96 + hv] = expf(g_run);
    }
    __syncthreads();

    // 2. L2-normalize K[48,64] and Q[16,64] (one thread per row for tid < 64)
    if (tid < 48) {
        float n2 = 0.0f;
        for (int d = 0; d < 64; ++d) n2 = fmaf(lds_K[tid][d], lds_K[tid][d], n2);
        const float inv = rsqrtf(n2 + kL2Eps);
        for (int d = 0; d < 64; ++d) lds_K[tid][d] *= inv;
    } else if (tid < 64) {
        const int tau = tid - 48;
        float n2 = 0.0f;
        for (int d = 0; d < 64; ++d) n2 = fmaf(lds_Q[tau][d], lds_Q[tau][d], n2);
        const float inv = rsqrtf(n2 + kL2Eps) * 0.125f;
        for (int d = 0; d < 64; ++d) lds_Q[tau][d] *= inv;
    }
    __syncthreads();

    // 3. Strictly lower-triangular A[48,48] and initial T = I
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        const int j = idx / 48;
        const int i = idx - j * 48;
        lds_T[j][i] = (i == j) ? 1.0f : 0.0f;
        if (i < j) {
            float dot = 0.0f;
            for (int d = 0; d < 64; ++d) dot = fmaf(lds_K[j][d], lds_K[i][d], dot);
            lds_A[j][i] = lds_beta[j] * expf(lds_G[j] - lds_G[i]) * dot;
        } else {
            lds_A[j][i] = 0.0f;
        }
    }
    __syncthreads();

    // 4. Forward substitution T = (I + A)^{-1}
    for (int j = 1; j < 48; ++j) {
        if (tid < j) {
            float sum = 0.0f;
            for (int r = tid; r < j; ++r) {
                sum = fmaf(lds_A[j][r], lds_T[r][tid], sum);
            }
            lds_T[j][tid] = -sum;
        }
        __syncthreads();
    }

    // 5. Write W[48,64], U0[48,32], K_end[48,64], Q_sc[16,64], M_qk[16,48]
    const size_t chv = static_cast<size_t>(c) * 96 + hv;
    hip_bfloat16* W_dst = wy_W + chv * (48 * 64);
    hip_bfloat16* U0_dst = wy_U0 + chv * (48 * 32);
    hip_bfloat16* Ke_dst = wy_Kend + chv * (48 * 64);
    hip_bfloat16* Qs_dst = wy_Qsc + chv * (16 * 64);
    hip_bfloat16* Mq_dst = wy_Mqk + chv * (16 * 48);

    const float g_end = lds_G[47];
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        const int j = idx >> 6;
        const int d = idx & 63;
        float w_val = 0.0f;
        for (int i = 0; i <= j; ++i) {
            w_val = fmaf(lds_T[j][i], lds_beta[i] * expf(lds_G[i]) * lds_K[i][d], w_val);
        }
        W_dst[idx] = hip_bfloat16(w_val);
        Ke_dst[idx] = hip_bfloat16(expf(g_end - lds_G[j]) * lds_K[j][d]);
    }
    for (int idx = tid; idx < 48 * 32; idx += 128) {
        const int j = idx >> 5;
        const int d = idx & 31;
        float u_val = 0.0f;
        for (int i = 0; i <= j; ++i) {
            u_val = fmaf(lds_T[j][i], lds_beta[i] * lds_V[i][d], u_val);
        }
        U0_dst[idx] = hip_bfloat16(u_val);
    }
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        const int tau = idx >> 6;
        const int d = idx & 63;
        Qs_dst[idx] = hip_bfloat16(expf(lds_G[3 * tau + 2]) * lds_Q[tau][d]);
    }
    for (int idx = tid; idx < 16 * 48; idx += 128) {
        const int tau = idx / 48;
        const int i = idx - tau * 48;
        const int q_step = 3 * tau + 2;
        if (i <= q_step) {
            float dot = 0.0f;
            for (int d = 0; d < 64; ++d) dot = fmaf(lds_Q[tau][d], lds_K[i][d], dot);
            Mq_dst[idx] = hip_bfloat16(expf(lds_G[q_step] - lds_G[i]) * dot);
        } else {
            Mq_dst[idx] = hip_bfloat16(0.0f);
        }
    }
}

__global__ __launch_bounds__(128) void gdp_wy_scan_wmma_kernel(
    const hip_bfloat16* __restrict__ wy_W,
    const hip_bfloat16* __restrict__ wy_U0,
    const hip_bfloat16* __restrict__ wy_Kend,
    const hip_bfloat16* __restrict__ wy_Qsc,
    const hip_bfloat16* __restrict__ wy_Mqk,
    const float* __restrict__ wy_decay,
    float* __restrict__ state,
    hip_bfloat16* __restrict__ out,
    int num_chunks) {
    const int hv = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int lane_m16 = lane_id & 15;
    const int half_id = lane_id >> 4;

    __shared__ float lds_S_f32[32][64];
    __shared__ short lds_S_bf16[32][68];
    __shared__ short lds_UT_bf16[32][52];
    __shared__ short lds_KendT[64][52];

    float* sh_base = state + static_cast<size_t>(hv) * 32 * 64;
    for (int idx = tid; idx < 32 * 64; idx += 128) {
        const int v = idx >> 6;
        const int k = idx & 63;
        lds_S_f32[v][k] = sh_base[idx];
    }
    __syncthreads();

    for (int c = 0; c < num_chunks; ++c) {
        const size_t chv = static_cast<size_t>(c) * 96 + hv;
        const hip_bfloat16* W_c = wy_W + chv * (48 * 64);
        const hip_bfloat16* U0_c = wy_U0 + chv * (48 * 32);
        const hip_bfloat16* Ke_c = wy_Kend + chv * (48 * 64);
        const hip_bfloat16* Qs_c = wy_Qsc + chv * (16 * 64);
        const hip_bfloat16* Mq_c = wy_Mqk + chv * (16 * 48);
        const float decay = wy_decay[chv];

        // 1. Convert S_f32 -> S_bf16 and transpose K_end[48,64] -> lds_KendT[64,52]
        for (int idx = tid; idx < 32 * 64; idx += 128) {
            const int v = idx >> 6;
            const int k = idx & 63;
            lds_S_bf16[v][k] = f32_to_bf16_bits(lds_S_f32[v][k]);
        }
        for (int idx = tid; idx < 48 * 64; idx += 128) {
            const int j = idx >> 6;
            const int d = idx & 63;
            short bits;
            __builtin_memcpy(&bits, &Ke_c[idx], sizeof(short));
            lds_KendT[d][j] = bits;
        }
        __syncthreads();

        // 2. U[48,32] = U0 - W @ S^T (6 tiles: m_t=0..2, n_t=0..1) -> store transposed in lds_UT_bf16[32,52]
        for (int tile = warp_id; tile < 6; tile += 4) {
            const int m_t = tile >> 1;
            const int n_t = tile & 1;
            d2_f32x8 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int w_row = m_t * 16 + lane_m16;
            const int s_row = n_t * 16 + lane_m16;
            #pragma unroll
            for (int k_t = 0; k_t < 4; ++k_t) {
                d2_bf16x16 a_frag = *reinterpret_cast<const d2_bf16x16*>(W_c + w_row * 64 + k_t * 16);
                d2_bf16x16 b_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_S_bf16[s_row][k_t * 16]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc);
            }
            const int col_u = n_t * 16 + lane_m16;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row_u = m_t * 16 + half_id + r * 2;
                const float val = bf16f(U0_c[row_u * 32 + col_u]) - acc[r];
                lds_UT_bf16[col_u][row_u] = f32_to_bf16_bits(val);
            }
        }
        __syncthreads();

        // 3. O[16,32] = Q_sc @ S^T + M_qk @ U (2 tiles: n_t=0..1 on warps 0,1)
        if (warp_id < 2) {
            const int n_t = warp_id;
            d2_f32x8 o_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int q_row = lane_m16;
            const int sn_row = n_t * 16 + lane_m16;
            #pragma unroll
            for (int k_t = 0; k_t < 4; ++k_t) {
                d2_bf16x16 a_frag = *reinterpret_cast<const d2_bf16x16*>(Qs_c + q_row * 64 + k_t * 16);
                d2_bf16x16 b_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_S_bf16[sn_row][k_t * 16]);
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, o_acc);
            }
            #pragma unroll
            for (int l_t = 0; l_t < 3; ++l_t) {
                d2_bf16x16 a_frag = *reinterpret_cast<const d2_bf16x16*>(Mq_c + q_row * 48 + l_t * 16);
                d2_bf16x16 b_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_UT_bf16[sn_row][l_t * 16]);
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, o_acc);
            }
            const int col_o = hv * 32 + n_t * 16 + lane_m16;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int tau = half_id + r * 2;
                out[static_cast<size_t>(c * 16 + tau) * (96 * 32) + col_o] = hip_bfloat16(o_acc[r]);
            }
        }

        // 4. S_f32[32,64] = decay * S_f32 + U^T @ K_end (8 tiles: m_t=0..1, n_t=0..3 -> 2 tiles/warp)
        for (int tile = warp_id; tile < 8; tile += 4) {
            const int m_t = tile >> 2;
            const int n_t = tile & 3;
            d2_f32x8 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int ut_row = m_t * 16 + lane_m16;
            const int ke_col = n_t * 16 + lane_m16;
            #pragma unroll
            for (int l_t = 0; l_t < 3; ++l_t) {
                d2_bf16x16 a_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_UT_bf16[ut_row][l_t * 16]);
                d2_bf16x16 b_frag = *reinterpret_cast<const d2_bf16x16*>(&lds_KendT[ke_col][l_t * 16]);
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, s_acc);
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int sv = m_t * 16 + half_id + r * 2;
                lds_S_f32[sv][ke_col] = fmaf(decay, lds_S_f32[sv][ke_col], s_acc[r]);
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 64; idx += 128) {
        const int v = idx >> 6;
        const int k = idx & 63;
        sh_base[idx] = lds_S_f32[v][k];
    }
}

void launch_gdp_wy_prefill(const hip_bfloat16* conv_out, const hip_bfloat16* b_proj,
                           const hip_bfloat16* a_proj, const float* neg_A,
                           const float* dt_bias, float* state, hip_bfloat16* out,
                           int n_tokens, hip_bfloat16* wy_W, hip_bfloat16* wy_U0,
                           hip_bfloat16* wy_Kend, hip_bfloat16* wy_Qsc,
                           hip_bfloat16* wy_Mqk, float* wy_decay, hipStream_t stream) {
    const int num_chunks = n_tokens / 16;
    const int n_full = num_chunks * 16;
    if (num_chunks > 0) {
        gdp_wy_prep_kernel<<<dim3(num_chunks, 96), dim3(128), 0, stream>>>(
            conv_out, b_proj, a_proj, neg_A, dt_bias,
            wy_W, wy_U0, wy_Kend, wy_Qsc, wy_Mqk, wy_decay);
        gdp_wy_scan_wmma_kernel<<<dim3(96), dim3(128), 0, stream>>>(
            wy_W, wy_U0, wy_Kend, wy_Qsc, wy_Mqk, wy_decay, state, out, num_chunks);
    }
    const int n_tail = n_tokens - n_full;
    if (n_tail > 0) {
        gdp_recurrent_kernel<<<dim3(96, 4), dim3(32), 0, stream>>>(
            conv_out + static_cast<size_t>(n_full) * 11264,
            b_proj + static_cast<size_t>(n_full) * 288,
            a_proj + static_cast<size_t>(n_full) * 96,
            neg_A, dt_bias, state,
            out + static_cast<size_t>(n_full) * 3072, n_tail);
    }
}

// ---------------------------------------------------------------------------
// NVFP4_G16 (E2M1 + UE4M4 g=16 + F32 row_sc, 4.50 bpw) Kernels
// ---------------------------------------------------------------------------
namespace {

template <int Epilogue>
__global__ __launch_bounds__(128) void nvfp4_g16_gemv_4row_kernel(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ sc, const float* __restrict__ row_sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    __shared__ uint32_t s_pair[256];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_g32 = cols >> 5;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const auto* sc_row = reinterpret_cast<const uint16_t*>(sc + static_cast<size_t>(row) * (cols >> 4));
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < num_g32; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const uint16_t sc2 = sc_row[g];
        const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
        const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));

        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d0);
            }
        }
        #pragma unroll
        for (int u = 2; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d1 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d1);
            }
        }
        acc = fmaf(d0, sc0, fmaf(d1, sc1, acc));
    }
    acc = wave_sum(acc) * row_sc[row];
    if (lane == 0) y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
}

template <int Epilogue>
__global__ __launch_bounds__(128) void nvfp4_g16_gemv_c256_kernel(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ sc, const float* __restrict__ row_sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows) {
    __shared__ uint32_t s_pair[256];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    __syncthreads();

    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;

    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * 128);
    const auto* sc_row = reinterpret_cast<const uint16_t*>(sc + static_cast<size_t>(row) * 16);
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    const uint4 packed = w_row[sub_lane];
    const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
    const uint16_t sc2 = sc_row[sub_lane];
    const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
    const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));

    float d0 = 0.0f, d1 = 0.0f;
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const uint32_t w = words[u];
        const uint4 xv = x_vec[sub_lane * 4 + u];
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) d0 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d0);
    }
    #pragma unroll
    for (int u = 2; u < 4; ++u) {
        const uint32_t w = words[u];
        const uint4 xv = x_vec[sub_lane * 4 + u];
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) d1 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d1);
    }
    float acc = fmaf(d0, sc0, d1 * sc1);
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);
    if (sub_lane == 0) {
        acc *= row_sc[row];
        y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
    }
}

template <int Epilogue>
__global__ __launch_bounds__(128) void nvfp4_g16_gemv_1row_kernel(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ sc, const float* __restrict__ row_sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    __shared__ uint32_t s_pair[256];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int num_g32 = cols >> 5;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const auto* sc_row = reinterpret_cast<const uint16_t*>(sc + static_cast<size_t>(row) * (cols >> 4));
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = tid; g < num_g32; g += 128) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const uint16_t sc2 = sc_row[g];
        const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
        const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));

        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) d0 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d0);
        }
        #pragma unroll
        for (int u = 2; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) d1 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d1);
        }
        acc = fmaf(d0, sc0, fmaf(d1, sc1, acc));
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * row_sc[row];
        y[row] = hip_bfloat16(apply_epilogue(tot, row, Epilogue, gate, y));
    }
}

template <int M, int Epilogue>
__global__ __launch_bounds__(128) void nvfp4_g16_gemm_smallm_4row_kernel(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ sc, const float* __restrict__ row_sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    __shared__ uint32_t s_pair[256];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_g32 = cols >> 5;
    const int vec8_cols = cols >> 3;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const auto* sc_row = reinterpret_cast<const uint16_t*>(sc + static_cast<size_t>(row) * (cols >> 4));
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < num_g32; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const uint16_t sc2 = sc_row[g];
        const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
        const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));

        float d[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) d[m] = 0.0f;

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t w = words[u];
            const uint32_t wp0 = s_pair[w & 0xFFu];
            const uint32_t wp1 = s_pair[(w >> 8) & 0xFFu];
            const uint32_t wp2 = s_pair[(w >> 16) & 0xFFu];
            const uint32_t wp3 = s_pair[(w >> 24) & 0xFFu];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                d[m] = dot2_bf16(wp0, xw[0], d[m]);
                d[m] = dot2_bf16(wp1, xw[1], d[m]);
                d[m] = dot2_bf16(wp2, xw[2], d[m]);
                d[m] = dot2_bf16(wp3, xw[3], d[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(d[m], sc0, acc[m]);
            d[m] = 0.0f;
        }
        #pragma unroll
        for (int u = 2; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint32_t wp0 = s_pair[w & 0xFFu];
            const uint32_t wp1 = s_pair[(w >> 8) & 0xFFu];
            const uint32_t wp2 = s_pair[(w >> 16) & 0xFFu];
            const uint32_t wp3 = s_pair[(w >> 24) & 0xFFu];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                d[m] = dot2_bf16(wp0, xw[0], d[m]);
                d[m] = dot2_bf16(wp1, xw[1], d[m]);
                d[m] = dot2_bf16(wp2, xw[2], d[m]);
                d[m] = dot2_bf16(wp3, xw[3], d[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(d[m], sc1, acc[m]);
    }

    const float rsc = row_sc[row];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float v = wave_sum(acc[m]) * rsc;
        if (lane == 0) {
            hip_bfloat16* ym = y + static_cast<size_t>(m) * rows;
            ym[row] = hip_bfloat16(apply_epilogue(v, row, Epilogue, gate, ym));
        }
    }
}

__global__ __launch_bounds__(128) void nvfp4_g16_lm_head_gemv_kernel(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ sc, const float* __restrict__ row_sc,
    const hip_bfloat16* __restrict__ x, float* __restrict__ logits, int rows, int cols) {
    __shared__ uint32_t s_pair[256];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_g32 = cols >> 5;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const auto* sc_row = reinterpret_cast<const uint16_t*>(sc + static_cast<size_t>(row) * (cols >> 4));
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < num_g32; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const uint16_t sc2 = sc_row[g];
        const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
        const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));
        float d0 = 0.0f, d1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) d0 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d0);
        }
        #pragma unroll
        for (int u = 2; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) d1 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d1);
        }
        acc = fmaf(d0, sc0, fmaf(d1, sc1, acc));
    }
    acc = wave_sum(acc) * row_sc[row];
    if (lane == 0) logits[row] = acc;
}

template <int M>
__global__ __launch_bounds__(128) void nvfp4_g16_lm_head_smallm_kernel(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ sc, const float* __restrict__ row_sc,
    const hip_bfloat16* __restrict__ x, float* __restrict__ logits, int rows, int cols) {
    __shared__ uint32_t s_pair[256];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_g32 = cols >> 5;
    const int vec8_cols = cols >> 3;
    const auto* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const auto* sc_row = reinterpret_cast<const uint16_t*>(sc + static_cast<size_t>(row) * (cols >> 4));
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < num_g32; g += 32) {
        const uint4 packed = w_row[g];
        const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
        const uint16_t sc2 = sc_row[g];
        const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
        const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));
        float d[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) d[m] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const uint32_t w = words[u];
            const uint32_t wp0 = s_pair[w & 0xFFu];
            const uint32_t wp1 = s_pair[(w >> 8) & 0xFFu];
            const uint32_t wp2 = s_pair[(w >> 16) & 0xFFu];
            const uint32_t wp3 = s_pair[(w >> 24) & 0xFFu];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                d[m] = dot2_bf16(wp0, xw[0], d[m]);
                d[m] = dot2_bf16(wp1, xw[1], d[m]);
                d[m] = dot2_bf16(wp2, xw[2], d[m]);
                d[m] = dot2_bf16(wp3, xw[3], d[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            acc[m] = fmaf(d[m], sc0, acc[m]);
            d[m] = 0.0f;
        }
        #pragma unroll
        for (int u = 2; u < 4; ++u) {
            const uint32_t w = words[u];
            const uint32_t wp0 = s_pair[w & 0xFFu];
            const uint32_t wp1 = s_pair[(w >> 8) & 0xFFu];
            const uint32_t wp2 = s_pair[(w >> 16) & 0xFFu];
            const uint32_t wp3 = s_pair[(w >> 24) & 0xFFu];
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                d[m] = dot2_bf16(wp0, xw[0], d[m]);
                d[m] = dot2_bf16(wp1, xw[1], d[m]);
                d[m] = dot2_bf16(wp2, xw[2], d[m]);
                d[m] = dot2_bf16(wp3, xw[3], d[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(d[m], sc1, acc[m]);
    }
    const float rsc = row_sc[row];
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float v = wave_sum(acc[m]) * rsc;
        if (lane == 0) logits[static_cast<size_t>(m) * rows + row] = v;
    }
}

__global__ void nvfp4_g16_dequant_bf16_kernel(
    const uint8_t* __restrict__ qw, const uint8_t* __restrict__ sc, const float* __restrict__ row_sc,
    hip_bfloat16* __restrict__ out, size_t num_g32, int g32_cols) {
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= num_g32) return;
    const int row = static_cast<int>(g / static_cast<size_t>(g32_cols));
    const float rsc = row_sc[row];
    const uint4 packed = reinterpret_cast<const uint4*>(qw)[g];
    const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
    const uint16_t sc2 = reinterpret_cast<const uint16_t*>(sc)[g];
    const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu)) * rsc;
    const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8)) * rsc;

    uint4* out_v = reinterpret_cast<uint4*>(out) + g * 4;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const float s = (u < 2) ? sc0 : sc1;
        const uint32_t w = words[u];
        uint4 ov;
        hip_bfloat16* op = reinterpret_cast<hip_bfloat16*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            op[2 * j] = hip_bfloat16(decode_e2m1(w >> (8 * j)) * s);
            op[2 * j + 1] = hip_bfloat16(decode_e2m1(w >> (8 * j + 4)) * s);
        }
        out_v[u] = ov;
    }
}

// ---------------------------------------------------------------------------
// Q6A16_G32 (symmetric 6-bit + F16 g=32 scale, 6.50 bpw) Kernels
// ---------------------------------------------------------------------------
template <int Epilogue>
__global__ __launch_bounds__(128) void q6a16_g32_gemv_4row_kernel(
    const uint8_t* __restrict__ qlo, const uint8_t* __restrict__ qhi, const __half* __restrict__ sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    __shared__ uint16_t s_q6[64];
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const auto* lo_row = reinterpret_cast<const uint4*>(qlo + static_cast<size_t>(row) * (cols >> 1));
    const auto* hi_row = reinterpret_cast<const uint2*>(qhi + static_cast<size_t>(row) * (cols >> 2));
    const __half* sc_row = sc + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const uint4 lo_p = lo_row[g];
        const uint2 hi_p = hi_row[g];
        const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
        const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
        const float sc_val = __half2float(sc_row[g]);

        float g_dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t lw = lo_w[u];
            const uint32_t hw = hi_w[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q0 = ((lw >> (8 * j)) & 0xFu) | (((hw >> (4 * j)) & 0x3u) << 4);
                const uint32_t q1 = ((lw >> (8 * j + 4)) & 0xFu) | (((hw >> (4 * j + 2)) & 0x3u) << 4);
                const uint32_t wp = static_cast<uint32_t>(s_q6[q0]) | (static_cast<uint32_t>(s_q6[q1]) << 16);
                g_dot = dot2_bf16(wp, xw[j], g_dot);
            }
        }
        acc = fmaf(g_dot, sc_val, acc);
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
}

template <int Epilogue>
__global__ __launch_bounds__(128) void q6a16_g32_gemv_c256_kernel(
    const uint8_t* __restrict__ qlo, const uint8_t* __restrict__ qhi, const __half* __restrict__ sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows) {
    __shared__ uint16_t s_q6[64];
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int sub_lane = threadIdx.x & 7;
    const int row = blockIdx.x * 16 + (threadIdx.x >> 3);
    if (row >= rows) return;

    const auto* lo_row = reinterpret_cast<const uint4*>(qlo + static_cast<size_t>(row) * 128);
    const auto* hi_row = reinterpret_cast<const uint2*>(qhi + static_cast<size_t>(row) * 64);
    const __half* sc_row = sc + static_cast<size_t>(row) * 8;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    const uint4 lo_p = lo_row[sub_lane];
    const uint2 hi_p = hi_row[sub_lane];
    const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
    const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
    const float sc_val = __half2float(sc_row[sub_lane]);

    float g_dot = 0.0f;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t lw = lo_w[u];
        const uint32_t hw = hi_w[u];
        const uint4 xv = x_vec[sub_lane * 4 + u];
        const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t q0 = ((lw >> (8 * j)) & 0xFu) | (((hw >> (4 * j)) & 0x3u) << 4);
            const uint32_t q1 = ((lw >> (8 * j + 4)) & 0xFu) | (((hw >> (4 * j + 2)) & 0x3u) << 4);
            const uint32_t wp = static_cast<uint32_t>(s_q6[q0]) | (static_cast<uint32_t>(s_q6[q1]) << 16);
            g_dot = dot2_bf16(wp, xw[j], g_dot);
        }
    }
    float acc = g_dot * sc_val;
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);
    if (sub_lane == 0) y[row] = hip_bfloat16(apply_epilogue(acc, row, Epilogue, gate, y));
}

template <int Epilogue>
__global__ __launch_bounds__(128) void q6a16_g32_gemv_1row_kernel(
    const uint8_t* __restrict__ qlo, const uint8_t* __restrict__ qhi, const __half* __restrict__ sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    __shared__ uint16_t s_q6[64];
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int num_groups = cols >> 5;
    const auto* lo_row = reinterpret_cast<const uint4*>(qlo + static_cast<size_t>(row) * (cols >> 1));
    const auto* hi_row = reinterpret_cast<const uint2*>(qhi + static_cast<size_t>(row) * (cols >> 2));
    const __half* sc_row = sc + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = tid; g < num_groups; g += 128) {
        const uint4 lo_p = lo_row[g];
        const uint2 hi_p = hi_row[g];
        const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
        const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
        const float sc_val = __half2float(sc_row[g]);

        float g_dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t lw = lo_w[u];
            const uint32_t hw = hi_w[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q0 = ((lw >> (8 * j)) & 0xFu) | (((hw >> (4 * j)) & 0x3u) << 4);
                const uint32_t q1 = ((lw >> (8 * j + 4)) & 0xFu) | (((hw >> (4 * j + 2)) & 0x3u) << 4);
                const uint32_t wp = static_cast<uint32_t>(s_q6[q0]) | (static_cast<uint32_t>(s_q6[q1]) << 16);
                g_dot = dot2_bf16(wp, xw[j], g_dot);
            }
        }
        acc = fmaf(g_dot, sc_val, acc);
    }
    acc = wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        y[row] = hip_bfloat16(apply_epilogue(tot, row, Epilogue, gate, y));
    }
}

template <int M, int Epilogue>
__global__ __launch_bounds__(128) void q6a16_g32_gemm_smallm_4row_kernel(
    const uint8_t* __restrict__ qlo, const uint8_t* __restrict__ qhi, const __half* __restrict__ sc,
    const hip_bfloat16* __restrict__ x, const hip_bfloat16* __restrict__ gate, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    __shared__ uint16_t s_q6[64];
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const int vec8_cols = cols >> 3;
    const auto* lo_row = reinterpret_cast<const uint4*>(qlo + static_cast<size_t>(row) * (cols >> 1));
    const auto* hi_row = reinterpret_cast<const uint2*>(qhi + static_cast<size_t>(row) * (cols >> 2));
    const __half* sc_row = sc + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        const uint4 lo_p = lo_row[g];
        const uint2 hi_p = hi_row[g];
        const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
        const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
        const float sc_val = __half2float(sc_row[g]);

        float g_dot[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) g_dot[m] = 0.0f;

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t lw = lo_w[u];
            const uint32_t hw = hi_w[u];
            const uint32_t wp0 = static_cast<uint32_t>(s_q6[(lw & 0xFu) | ((hw & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 4) & 0xFu) | (((hw >> 2) & 0x3u) << 4)]) << 16);
            const uint32_t wp1 = static_cast<uint32_t>(s_q6[((lw >> 8) & 0xFu) | (((hw >> 4) & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 12) & 0xFu) | (((hw >> 6) & 0x3u) << 4)]) << 16);
            const uint32_t wp2 = static_cast<uint32_t>(s_q6[((lw >> 16) & 0xFu) | (((hw >> 8) & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 20) & 0xFu) | (((hw >> 10) & 0x3u) << 4)]) << 16);
            const uint32_t wp3 = static_cast<uint32_t>(s_q6[((lw >> 24) & 0xFu) | (((hw >> 12) & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 28) & 0xFu) | (((hw >> 14) & 0x3u) << 4)]) << 16);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                g_dot[m] = dot2_bf16(wp0, xw[0], g_dot[m]);
                g_dot[m] = dot2_bf16(wp1, xw[1], g_dot[m]);
                g_dot[m] = dot2_bf16(wp2, xw[2], g_dot[m]);
                g_dot[m] = dot2_bf16(wp3, xw[3], g_dot[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(g_dot[m], sc_val, acc[m]);
    }

    #pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = wave_sum(acc[m]);
        if (lane == 0) {
            hip_bfloat16* ym = y + static_cast<size_t>(m) * rows;
            ym[row] = hip_bfloat16(apply_epilogue(acc[m], row, Epilogue, gate, ym));
        }
    }
}

__global__ __launch_bounds__(128) void q6a16_g32_lm_head_gemv_kernel(
    const uint8_t* __restrict__ qlo, const uint8_t* __restrict__ qhi, const __half* __restrict__ sc,
    const hip_bfloat16* __restrict__ x, float* __restrict__ logits, int rows, int cols) {
    __shared__ uint16_t s_q6[64];
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const auto* lo_row = reinterpret_cast<const uint4*>(qlo + static_cast<size_t>(row) * (cols >> 1));
    const auto* hi_row = reinterpret_cast<const uint2*>(qhi + static_cast<size_t>(row) * (cols >> 2));
    const __half* sc_row = sc + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    for (int g = lane; g < num_groups; g += 32) {
        const uint4 lo_p = lo_row[g];
        const uint2 hi_p = hi_row[g];
        const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
        const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
        const float sc_val = __half2float(sc_row[g]);
        float g_dot = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t lw = lo_w[u];
            const uint32_t hw = hi_w[u];
            const uint4 xv = x_vec[g * 4 + u];
            const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t q0 = ((lw >> (8 * j)) & 0xFu) | (((hw >> (4 * j)) & 0x3u) << 4);
                const uint32_t q1 = ((lw >> (8 * j + 4)) & 0xFu) | (((hw >> (4 * j + 2)) & 0x3u) << 4);
                const uint32_t wp = static_cast<uint32_t>(s_q6[q0]) | (static_cast<uint32_t>(s_q6[q1]) << 16);
                g_dot = dot2_bf16(wp, xw[j], g_dot);
            }
        }
        acc = fmaf(g_dot, sc_val, acc);
    }
    acc = wave_sum(acc);
    if (lane == 0) logits[row] = acc;
}

template <int M>
__global__ __launch_bounds__(128) void q6a16_g32_lm_head_smallm_kernel(
    const uint8_t* __restrict__ qlo, const uint8_t* __restrict__ qhi, const __half* __restrict__ sc,
    const hip_bfloat16* __restrict__ x, float* __restrict__ logits, int rows, int cols) {
    __shared__ uint16_t s_q6[64];
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const int num_groups = cols >> 5;
    const int vec8_cols = cols >> 3;
    const auto* lo_row = reinterpret_cast<const uint4*>(qlo + static_cast<size_t>(row) * (cols >> 1));
    const auto* hi_row = reinterpret_cast<const uint2*>(qhi + static_cast<size_t>(row) * (cols >> 2));
    const __half* sc_row = sc + static_cast<size_t>(row) * num_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    for (int g = lane; g < num_groups; g += 32) {
        const uint4 lo_p = lo_row[g];
        const uint2 hi_p = hi_row[g];
        const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
        const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
        const float sc_val = __half2float(sc_row[g]);
        float g_dot[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) g_dot[m] = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            const uint32_t lw = lo_w[u];
            const uint32_t hw = hi_w[u];
            const uint32_t wp0 = static_cast<uint32_t>(s_q6[(lw & 0xFu) | ((hw & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 4) & 0xFu) | (((hw >> 2) & 0x3u) << 4)]) << 16);
            const uint32_t wp1 = static_cast<uint32_t>(s_q6[((lw >> 8) & 0xFu) | (((hw >> 4) & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 12) & 0xFu) | (((hw >> 6) & 0x3u) << 4)]) << 16);
            const uint32_t wp2 = static_cast<uint32_t>(s_q6[((lw >> 16) & 0xFu) | (((hw >> 8) & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 20) & 0xFu) | (((hw >> 10) & 0x3u) << 4)]) << 16);
            const uint32_t wp3 = static_cast<uint32_t>(s_q6[((lw >> 24) & 0xFu) | (((hw >> 12) & 0x3u) << 4)]) |
                                 (static_cast<uint32_t>(s_q6[((lw >> 28) & 0xFu) | (((hw >> 14) & 0x3u) << 4)]) << 16);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                g_dot[m] = dot2_bf16(wp0, xw[0], g_dot[m]);
                g_dot[m] = dot2_bf16(wp1, xw[1], g_dot[m]);
                g_dot[m] = dot2_bf16(wp2, xw[2], g_dot[m]);
                g_dot[m] = dot2_bf16(wp3, xw[3], g_dot[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = fmaf(g_dot[m], sc_val, acc[m]);
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        acc[m] = wave_sum(acc[m]);
        if (lane == 0) logits[static_cast<size_t>(m) * rows + row] = acc[m];
    }
}

__global__ void q6a16_g32_dequant_bf16_kernel(
    const uint8_t* __restrict__ qlo, const uint8_t* __restrict__ qhi, const __half* __restrict__ sc,
    hip_bfloat16* __restrict__ out, size_t num_groups) {
    const size_t g = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (g >= num_groups) return;
    const uint4 lo_p = reinterpret_cast<const uint4*>(qlo)[g];
    const uint2 hi_p = reinterpret_cast<const uint2*>(qhi)[g];
    const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
    const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
    const float sc_val = __half2float(sc[g]);
    uint4* out_v = reinterpret_cast<uint4*>(out) + g * 4;
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const uint32_t lw = lo_w[u];
        const uint32_t hw = hi_w[u];
        uint4 ov;
        hip_bfloat16* op = reinterpret_cast<hip_bfloat16*>(&ov);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q0 = static_cast<int>(((lw >> (8 * j)) & 0xFu) | (((hw >> (4 * j)) & 0x3u) << 4)) - 32;
            const int q1 = static_cast<int>(((lw >> (8 * j + 4)) & 0xFu) | (((hw >> (4 * j + 2)) & 0x3u) << 4)) - 32;
            op[2 * j] = hip_bfloat16(static_cast<float>(q0) * sc_val);
            op[2 * j + 1] = hip_bfloat16(static_cast<float>(q1) * sc_val);
        }
        out_v[u] = ov;
    }
}

template <int Epilogue>
void dispatch_nvfp4(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                    const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                    int rows, int cols, hipStream_t stream) {
    if (cols == 256) {
        nvfp4_g16_gemv_c256_kernel<Epilogue><<<dim3((rows + 15) / 16), dim3(128), 0, stream>>>(
            qw, sc, row_sc, x, gate, y, rows);
    } else if ((Epilogue == 0 || Epilogue == 4) && rows <= 1024 && cols >= 1024) {
        nvfp4_g16_gemv_1row_kernel<Epilogue><<<dim3(rows), dim3(128), 0, stream>>>(
            qw, sc, row_sc, x, gate, y, rows, cols);
    } else {
        nvfp4_g16_gemv_4row_kernel<Epilogue><<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
            qw, sc, row_sc, x, gate, y, rows, cols);
    }
}

template <int Epilogue>
void dispatch_q6(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                 const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                 int rows, int cols, hipStream_t stream) {
    if (cols == 256) {
        q6a16_g32_gemv_c256_kernel<Epilogue><<<dim3((rows + 15) / 16), dim3(128), 0, stream>>>(
            qlo, qhi, sc, x, gate, y, rows);
    } else if ((Epilogue == 0 || Epilogue == 4) && rows <= 1024 && cols >= 1024) {
        q6a16_g32_gemv_1row_kernel<Epilogue><<<dim3(rows), dim3(128), 0, stream>>>(
            qlo, qhi, sc, x, gate, y, rows, cols);
    } else {
        q6a16_g32_gemv_4row_kernel<Epilogue><<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
            qlo, qhi, sc, x, gate, y, rows, cols);
    }
}

template <int M>
void dispatch_nvfp4_smallm_ep(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                              const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                              int rows, int cols, int epilogue, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (epilogue == 1) nvfp4_g16_gemm_smallm_4row_kernel<M, 1><<<grid, block, 0, stream>>>(qw, sc, row_sc, x, gate, y, rows, cols);
    else if (epilogue == 2) nvfp4_g16_gemm_smallm_4row_kernel<M, 2><<<grid, block, 0, stream>>>(qw, sc, row_sc, x, gate, y, rows, cols);
    else if (epilogue == 3) nvfp4_g16_gemm_smallm_4row_kernel<M, 3><<<grid, block, 0, stream>>>(qw, sc, row_sc, x, gate, y, rows, cols);
    else if (epilogue == 4) nvfp4_g16_gemm_smallm_4row_kernel<M, 4><<<grid, block, 0, stream>>>(qw, sc, row_sc, x, gate, y, rows, cols);
    else nvfp4_g16_gemm_smallm_4row_kernel<M, 0><<<grid, block, 0, stream>>>(qw, sc, row_sc, x, gate, y, rows, cols);
}

template <int M>
void dispatch_q6_smallm_ep(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                           const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                           int rows, int cols, int epilogue, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    const dim3 block(128);
    if (epilogue == 1) q6a16_g32_gemm_smallm_4row_kernel<M, 1><<<grid, block, 0, stream>>>(qlo, qhi, sc, x, gate, y, rows, cols);
    else if (epilogue == 2) q6a16_g32_gemm_smallm_4row_kernel<M, 2><<<grid, block, 0, stream>>>(qlo, qhi, sc, x, gate, y, rows, cols);
    else if (epilogue == 3) q6a16_g32_gemm_smallm_4row_kernel<M, 3><<<grid, block, 0, stream>>>(qlo, qhi, sc, x, gate, y, rows, cols);
    else if (epilogue == 4) q6a16_g32_gemm_smallm_4row_kernel<M, 4><<<grid, block, 0, stream>>>(qlo, qhi, sc, x, gate, y, rows, cols);
    else q6a16_g32_gemm_smallm_4row_kernel<M, 0><<<grid, block, 0, stream>>>(qlo, qhi, sc, x, gate, y, rows, cols);
}

}  // namespace

void launch_nvfp4_g16_gemv(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                           const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_nvfp4<0>(qw, sc, row_sc, x, nullptr, y, rows, cols, stream);
}
void launch_nvfp4_g16_gemv_relu2(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                 const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_nvfp4<1>(qw, sc, row_sc, x, nullptr, y, rows, cols, stream);
}
void launch_nvfp4_g16_gemv_add(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                               const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_nvfp4<2>(qw, sc, row_sc, x, nullptr, y, rows, cols, stream);
}
void launch_nvfp4_g16_gemv_gated_add(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                     const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                     int rows, int cols, hipStream_t stream) {
    dispatch_nvfp4<3>(qw, sc, row_sc, x, gate, y, rows, cols, stream);
}
void launch_nvfp4_g16_gemv_gated_store(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                       const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                       int rows, int cols, hipStream_t stream) {
    dispatch_nvfp4<4>(qw, sc, row_sc, x, gate, y, rows, cols, stream);
}
void launch_nvfp4_g16_gemm_smallm(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                  const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols,
                                  int m, int epilogue, const hip_bfloat16* gate, hipStream_t stream) {
    if (m == 2) dispatch_nvfp4_smallm_ep<2>(qw, sc, row_sc, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 3) dispatch_nvfp4_smallm_ep<3>(qw, sc, row_sc, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 4) dispatch_nvfp4_smallm_ep<4>(qw, sc, row_sc, x, gate, y, rows, cols, epilogue, stream);
}
void launch_nvfp4_g16_lm_head(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                              const hip_bfloat16* x, float* logits, int rows, int cols, hipStream_t stream) {
    nvfp4_g16_lm_head_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
        qw, sc, row_sc, x, logits, rows, cols);
}
void launch_nvfp4_g16_lm_head_smallm(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                     const hip_bfloat16* x, float* logits, int rows, int cols, int m, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    if (m == 2) nvfp4_g16_lm_head_smallm_kernel<2><<<grid, dim3(128), 0, stream>>>(qw, sc, row_sc, x, logits, rows, cols);
    else if (m == 3) nvfp4_g16_lm_head_smallm_kernel<3><<<grid, dim3(128), 0, stream>>>(qw, sc, row_sc, x, logits, rows, cols);
    else if (m == 4) nvfp4_g16_lm_head_smallm_kernel<4><<<grid, dim3(128), 0, stream>>>(qw, sc, row_sc, x, logits, rows, cols);
}
void launch_nvfp4_g16_dequant_bf16(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                   hip_bfloat16* out, size_t num_g32, int g32_cols, hipStream_t stream) {
    nvfp4_g16_dequant_bf16_kernel<<<dim3(static_cast<unsigned int>((num_g32 + 255) / 256)), dim3(256), 0, stream>>>(
        qw, sc, row_sc, out, num_g32, g32_cols);
}

void launch_q6a16_g32_gemv(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                           const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_q6<0>(qlo, qhi, sc, x, nullptr, y, rows, cols, stream);
}
void launch_q6a16_g32_gemv_relu2(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                 const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_q6<1>(qlo, qhi, sc, x, nullptr, y, rows, cols, stream);
}
void launch_q6a16_g32_gemv_add(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                               const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream) {
    dispatch_q6<2>(qlo, qhi, sc, x, nullptr, y, rows, cols, stream);
}
void launch_q6a16_g32_gemv_gated_add(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                     const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                     int rows, int cols, hipStream_t stream) {
    dispatch_q6<3>(qlo, qhi, sc, x, gate, y, rows, cols, stream);
}
void launch_q6a16_g32_gemv_gated_store(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                       const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                       int rows, int cols, hipStream_t stream) {
    dispatch_q6<4>(qlo, qhi, sc, x, gate, y, rows, cols, stream);
}
void launch_q6a16_g32_gemm_smallm(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                  const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols,
                                  int m, int epilogue, const hip_bfloat16* gate, hipStream_t stream) {
    if (m == 2) dispatch_q6_smallm_ep<2>(qlo, qhi, sc, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 3) dispatch_q6_smallm_ep<3>(qlo, qhi, sc, x, gate, y, rows, cols, epilogue, stream);
    else if (m == 4) dispatch_q6_smallm_ep<4>(qlo, qhi, sc, x, gate, y, rows, cols, epilogue, stream);
}
void launch_q6a16_g32_lm_head(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                              const hip_bfloat16* x, float* logits, int rows, int cols, hipStream_t stream) {
    q6a16_g32_lm_head_gemv_kernel<<<dim3((rows + 3) / 4), dim3(128), 0, stream>>>(
        qlo, qhi, sc, x, logits, rows, cols);
}
void launch_q6a16_g32_lm_head_smallm(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                     const hip_bfloat16* x, float* logits, int rows, int cols, int m, hipStream_t stream) {
    const dim3 grid((rows + 3) / 4);
    if (m == 2) q6a16_g32_lm_head_smallm_kernel<2><<<grid, dim3(128), 0, stream>>>(qlo, qhi, sc, x, logits, rows, cols);
    else if (m == 3) q6a16_g32_lm_head_smallm_kernel<3><<<grid, dim3(128), 0, stream>>>(qlo, qhi, sc, x, logits, rows, cols);
    else if (m == 4) q6a16_g32_lm_head_smallm_kernel<4><<<grid, dim3(128), 0, stream>>>(qlo, qhi, sc, x, logits, rows, cols);
}
void launch_q6a16_g32_dequant_bf16(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                   hip_bfloat16* out, size_t num_groups, hipStream_t stream) {
    q6a16_g32_dequant_bf16_kernel<<<dim3(static_cast<unsigned int>((num_groups + 255) / 256)), dim3(256), 0, stream>>>(
        qlo, qhi, sc, out, num_groups);
}

__global__ __launch_bounds__(256) void argmax_f32_kernel(
    const float* __restrict__ logits, int32_t* __restrict__ out_ids, int vocab_size) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row_ptr = logits + static_cast<size_t>(row) * vocab_size;

    float best_v = -1.0e38f;
    int best_i = 0;
    for (int i = tid; i < vocab_size; i += 256) {
        const float v = row_ptr[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    __shared__ float s_val[8];
    __shared__ int s_idx[8];
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        const float ov = __shfl_xor(best_v, d, 32);
        const int oi = __shfl_xor(best_i, d, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[warp] = best_v;
        s_idx[warp] = best_i;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? s_val[lane] : -1.0e38f;
        int idx = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            const float ov = __shfl_xor(v, d, 32);
            const int oi = __shfl_xor(idx, d, 32);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[row] = idx;
    }
}

void launch_argmax_f32(const float* logits, int32_t* out_ids, int n_rows, int vocab_size, hipStream_t stream) {
    argmax_f32_kernel<<<dim3(n_rows), dim3(256), 0, stream>>>(logits, out_ids, vocab_size);
}

struct FusedProjDesc {
    int kind;       // 1=U4A16, 2=W8A16, 3=BF16, 4=NVFP4_G16, 5=Q6A16_G32
    int rows;
    int row_start;
    const void* p0;
    const void* p1;
    const void* p2;
    hip_bfloat16* out;
};

struct FusedProjBatch {
    FusedProjDesc items[6];
    int count;
    int total_rows;
};

__global__ __launch_bounds__(128) void fused_multi_gemv_kernel(
    FusedProjBatch batch, const hip_bfloat16* __restrict__ x, int cols) {
    __shared__ uint32_t s_pair[256];
    __shared__ uint16_t s_q6[64];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_row = blockIdx.x * 4 + warp;
    if (warp_row >= batch.total_rows) return;

    int idx = 0;
    for (int i = 1; i < batch.count; ++i) {
        if (warp_row >= batch.items[i].row_start) idx = i;
    }
    const FusedProjDesc d = batch.items[idx];
    const int row = warp_row - d.row_start;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc = 0.0f;
    if (d.kind == 4) {  // NVFP4_G16
        const int num_g32 = cols >> 5;
        const auto* w_row = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(d.p0) + static_cast<size_t>(row) * (cols >> 1));
        const auto* sc_row = reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(d.p1) + static_cast<size_t>(row) * (cols >> 4));
        const float* row_sc = static_cast<const float*>(d.p2);
        for (int g = lane; g < num_g32; g += 32) {
            const uint4 packed = w_row[g];
            const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
            const uint16_t sc2 = sc_row[g];
            const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
            const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t w = words[u];
                const uint4 xv = x_vec[g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) d0 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d0);
            }
            #pragma unroll
            for (int u = 2; u < 4; ++u) {
                const uint32_t w = words[u];
                const uint4 xv = x_vec[g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) d1 = dot2_bf16(s_pair[(w >> (8 * j)) & 0xFFu], xw[j], d1);
            }
            acc = fmaf(d0, sc0, fmaf(d1, sc1, acc));
        }
        acc = wave_sum(acc) * row_sc[row];
    } else if (d.kind == 5) {  // Q6A16_G32
        const int num_groups = cols >> 5;
        const auto* lo_row = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(d.p0) + static_cast<size_t>(row) * (cols >> 1));
        const auto* hi_row = reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(d.p1) + static_cast<size_t>(row) * (cols >> 2));
        const __half* sc_row = static_cast<const __half*>(d.p2) + static_cast<size_t>(row) * num_groups;
        for (int g = lane; g < num_groups; g += 32) {
            const uint4 lo_p = lo_row[g];
            const uint2 hi_p = hi_row[g];
            const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
            const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
            const float sc_val = __half2float(sc_row[g]);
            float g_dot = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t lw = lo_w[u];
                const uint32_t hw = hi_w[u];
                const uint4 xv = x_vec[g * 4 + u];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q0 = ((lw >> (8 * j)) & 0xFu) | (((hw >> (4 * j)) & 0x3u) << 4);
                    const uint32_t q1 = ((lw >> (8 * j + 4)) & 0xFu) | (((hw >> (4 * j + 2)) & 0x3u) << 4);
                    const uint32_t wp = static_cast<uint32_t>(s_q6[q0]) | (static_cast<uint32_t>(s_q6[q1]) << 16);
                    g_dot = dot2_bf16(wp, xw[j], g_dot);
                }
            }
            acc = fmaf(g_dot, sc_val, acc);
        }
        acc = wave_sum(acc);
    } else if (d.kind == 3) {  // BF16
        const int vec8_cols = cols >> 3;
        const auto* weights = reinterpret_cast<const uint4*>(
            static_cast<const hip_bfloat16*>(d.p0) + static_cast<size_t>(row) * cols);
        for (int c = lane; c < vec8_cols; c += 32) {
            const uint4 wv = weights[c];
            const uint4 xv = x_vec[c];
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(&xv);
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc = dot2_bf16(wp[i], xp[i], acc);
        }
        acc = wave_sum(acc);
    } else if (d.kind == 2) {  // W8A16
        const int vec16_cols = cols >> 4;
        const auto* weights = reinterpret_cast<const int4*>(
            static_cast<const int8_t*>(d.p0) + static_cast<size_t>(row) * cols);
        const float* scale = static_cast<const float*>(d.p1);
        for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
            const int4 packed = weights[chunk];
            const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
            const uint4 x0 = x_vec[chunk * 2];
            const uint4 x1 = x_vec[chunk * 2 + 1];
            const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
            const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc);
                acc = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc);
            }
        }
        acc = wave_sum(acc) * scale[row];
    } else if (d.kind == 1) {  // U4A16
        const int num_groups = cols >> 5;
        const auto* w_row = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(d.p0) + static_cast<size_t>(row) * (cols >> 1));
        const __half* sc_row = static_cast<const __half*>(d.p1) + static_cast<size_t>(row) * num_groups;
        const __half* mn_row = static_cast<const __half*>(d.p2) + static_cast<size_t>(row) * num_groups;
        for (int g = lane; g < num_groups; g += 32) {
            const uint4 packed = w_row[g];
            const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
            const float sc = __half2float(sc_row[g]);
            const float mn = __half2float(mn_row[g]);
            float g_dot = 0.0f, x_sum = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = words[u];
                const uint4 xv = x_vec[g * 4 + u];
                const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float q0 = static_cast<float>((w >> (8 * j)) & 0x0Fu);
                    const float q1 = static_cast<float>((w >> (8 * j + 4)) & 0x0Fu);
                    const float x0 = bf16f(xp[2 * j]);
                    const float x1 = bf16f(xp[2 * j + 1]);
                    g_dot = fmaf(q0, x0, g_dot);
                    g_dot = fmaf(q1, x1, g_dot);
                    x_sum += x0 + x1;
                }
            }
            acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
        }
        acc = wave_sum(acc);
    }

    if (lane == 0) d.out[row] = hip_bfloat16(acc);
}

template <int M>
__global__ __launch_bounds__(128) void fused_multi_gemm_smallm_kernel(
    FusedProjBatch batch, const hip_bfloat16* __restrict__ x, int cols) {
    __shared__ uint32_t s_pair[256];
    __shared__ uint16_t s_q6[64];
    init_e2m1_pair_lds(s_pair, threadIdx.x);
    init_q6_bf16_lds(s_q6, threadIdx.x);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warp_row = blockIdx.x * 4 + warp;
    if (warp_row >= batch.total_rows) return;

    int idx = 0;
    for (int i = 1; i < batch.count; ++i) {
        if (warp_row >= batch.items[i].row_start) idx = i;
    }
    const FusedProjDesc d = batch.items[idx];
    const int row = warp_row - d.row_start;
    const int vec8_cols = cols >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);

    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;

    if (d.kind == 4) {  // NVFP4_G16
        const int num_g32 = cols >> 5;
        const auto* w_row = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(d.p0) + static_cast<size_t>(row) * (cols >> 1));
        const auto* sc_row = reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(d.p1) + static_cast<size_t>(row) * (cols >> 4));
        const float rsc = static_cast<const float*>(d.p2)[row];
        for (int g = lane; g < num_g32; g += 32) {
            const uint4 packed = w_row[g];
            const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
            const uint16_t sc2 = sc_row[g];
            const float sc0 = decode_ue4m4(static_cast<uint8_t>(sc2 & 0xFFu));
            const float sc1 = decode_ue4m4(static_cast<uint8_t>(sc2 >> 8));
            float dm[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) dm[m] = 0.0f;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                const uint32_t w = words[u];
                const uint32_t wp0 = s_pair[w & 0xFFu];
                const uint32_t wp1 = s_pair[(w >> 8) & 0xFFu];
                const uint32_t wp2 = s_pair[(w >> 16) & 0xFFu];
                const uint32_t wp3 = s_pair[(w >> 24) & 0xFFu];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                    const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                    dm[m] = dot2_bf16(wp0, xw[0], dm[m]);
                    dm[m] = dot2_bf16(wp1, xw[1], dm[m]);
                    dm[m] = dot2_bf16(wp2, xw[2], dm[m]);
                    dm[m] = dot2_bf16(wp3, xw[3], dm[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) { acc[m] = fmaf(dm[m], sc0, acc[m]); dm[m] = 0.0f; }
            #pragma unroll
            for (int u = 2; u < 4; ++u) {
                const uint32_t w = words[u];
                const uint32_t wp0 = s_pair[w & 0xFFu];
                const uint32_t wp1 = s_pair[(w >> 8) & 0xFFu];
                const uint32_t wp2 = s_pair[(w >> 16) & 0xFFu];
                const uint32_t wp3 = s_pair[(w >> 24) & 0xFFu];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                    const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                    dm[m] = dot2_bf16(wp0, xw[0], dm[m]);
                    dm[m] = dot2_bf16(wp1, xw[1], dm[m]);
                    dm[m] = dot2_bf16(wp2, xw[2], dm[m]);
                    dm[m] = dot2_bf16(wp3, xw[3], dm[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(dm[m], sc1, acc[m]);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = wave_sum(acc[m]) * rsc;
    } else if (d.kind == 5) {  // Q6A16_G32
        const int num_groups = cols >> 5;
        const auto* lo_row = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(d.p0) + static_cast<size_t>(row) * (cols >> 1));
        const auto* hi_row = reinterpret_cast<const uint2*>(
            static_cast<const uint8_t*>(d.p1) + static_cast<size_t>(row) * (cols >> 2));
        const __half* sc_row = static_cast<const __half*>(d.p2) + static_cast<size_t>(row) * num_groups;
        for (int g = lane; g < num_groups; g += 32) {
            const uint4 lo_p = lo_row[g];
            const uint2 hi_p = hi_row[g];
            const uint32_t* lo_w = reinterpret_cast<const uint32_t*>(&lo_p);
            const uint16_t* hi_w = reinterpret_cast<const uint16_t*>(&hi_p);
            const float sc_val = __half2float(sc_row[g]);
            float g_dot[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) g_dot[m] = 0.0f;
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t lw = lo_w[u];
                const uint32_t hw = hi_w[u];
                const uint32_t wp0 = static_cast<uint32_t>(s_q6[(lw & 0xFu) | ((hw & 0x3u) << 4)]) |
                                     (static_cast<uint32_t>(s_q6[((lw >> 4) & 0xFu) | (((hw >> 2) & 0x3u) << 4)]) << 16);
                const uint32_t wp1 = static_cast<uint32_t>(s_q6[((lw >> 8) & 0xFu) | (((hw >> 4) & 0x3u) << 4)]) |
                                     (static_cast<uint32_t>(s_q6[((lw >> 12) & 0xFu) | (((hw >> 6) & 0x3u) << 4)]) << 16);
                const uint32_t wp2 = static_cast<uint32_t>(s_q6[((lw >> 16) & 0xFu) | (((hw >> 8) & 0x3u) << 4)]) |
                                     (static_cast<uint32_t>(s_q6[((lw >> 20) & 0xFu) | (((hw >> 10) & 0x3u) << 4)]) << 16);
                const uint32_t wp3 = static_cast<uint32_t>(s_q6[((lw >> 24) & 0xFu) | (((hw >> 12) & 0x3u) << 4)]) |
                                     (static_cast<uint32_t>(s_q6[((lw >> 28) & 0xFu) | (((hw >> 14) & 0x3u) << 4)]) << 16);
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                    const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                    g_dot[m] = dot2_bf16(wp0, xw[0], g_dot[m]);
                    g_dot[m] = dot2_bf16(wp1, xw[1], g_dot[m]);
                    g_dot[m] = dot2_bf16(wp2, xw[2], g_dot[m]);
                    g_dot[m] = dot2_bf16(wp3, xw[3], g_dot[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(g_dot[m], sc_val, acc[m]);
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = wave_sum(acc[m]);
    } else if (d.kind == 3) {  // BF16
        const auto* weights = reinterpret_cast<const uint4*>(
            static_cast<const hip_bfloat16*>(d.p0) + static_cast<size_t>(row) * cols);
        for (int c = lane; c < vec8_cols; c += 32) {
            const uint4 wv = weights[c];
            const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wv);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + c];
                const uint32_t* xw = reinterpret_cast<const uint32_t*>(&xv);
                #pragma unroll
                for (int i = 0; i < 4; ++i) acc[m] = dot2_bf16(wp[i], xw[i], acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = wave_sum(acc[m]);
    } else if (d.kind == 2) {  // W8A16
        const int vec16_cols = cols >> 4;
        const auto* weights = reinterpret_cast<const int4*>(
            static_cast<const int8_t*>(d.p0) + static_cast<size_t>(row) * cols);
        const float sc = static_cast<const float*>(d.p1)[row];
        for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
            const int4 packed = weights[chunk];
            const int8_t* q = reinterpret_cast<const int8_t*>(&packed);
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const uint4 x0 = x_vec[static_cast<size_t>(m) * vec8_cols + chunk * 2];
                const uint4 x1 = x_vec[static_cast<size_t>(m) * vec8_cols + chunk * 2 + 1];
                const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
                const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    acc[m] = fmaf(static_cast<float>(q[i]), bf16f(xv0[i]), acc[m]);
                    acc[m] = fmaf(static_cast<float>(q[i + 8]), bf16f(xv1[i]), acc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = wave_sum(acc[m]) * sc;
    } else if (d.kind == 1) {  // U4A16
        const int num_groups = cols >> 5;
        const auto* w_row = reinterpret_cast<const uint4*>(
            static_cast<const uint8_t*>(d.p0) + static_cast<size_t>(row) * (cols >> 1));
        const __half* sc_row = static_cast<const __half*>(d.p1) + static_cast<size_t>(row) * num_groups;
        const __half* mn_row = static_cast<const __half*>(d.p2) + static_cast<size_t>(row) * num_groups;
        for (int g = lane; g < num_groups; g += 32) {
            const uint4 packed = w_row[g];
            const uint32_t* words = reinterpret_cast<const uint32_t*>(&packed);
            const float sc = __half2float(sc_row[g]);
            const float mn = __half2float(mn_row[g]);
            float g_dot[M], x_sum[M];
            #pragma unroll
            for (int m = 0; m < M; ++m) { g_dot[m] = 0.0f; x_sum[m] = 0.0f; }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                const uint32_t w = words[u];
                #pragma unroll
                for (int m = 0; m < M; ++m) {
                    const uint4 xv = x_vec[static_cast<size_t>(m) * vec8_cols + g * 4 + u];
                    const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float q0 = static_cast<float>((w >> (8 * j)) & 0x0Fu);
                        const float q1 = static_cast<float>((w >> (8 * j + 4)) & 0x0Fu);
                        const float x0 = bf16f(xp[2 * j]);
                        const float x1 = bf16f(xp[2 * j + 1]);
                        g_dot[m] = fmaf(q0, x0, g_dot[m]);
                        g_dot[m] = fmaf(q1, x1, g_dot[m]);
                        x_sum[m] += x0 + x1;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M; ++m) acc[m] = fmaf(g_dot[m], sc, fmaf(x_sum[m], mn, acc[m]));
        }
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = wave_sum(acc[m]);
    }

    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            d.out[static_cast<size_t>(m) * d.rows + row] = hip_bfloat16(acc[m]);
        }
    }
}

void launch_fused_multi_gemv(const FusedProjBatch& batch, const hip_bfloat16* x, int cols, hipStream_t stream) {
    fused_multi_gemv_kernel<<<dim3((batch.total_rows + 3) / 4), dim3(128), 0, stream>>>(batch, x, cols);
}

void launch_fused_multi_gemm_smallm(const FusedProjBatch& batch, const hip_bfloat16* x, int cols, int m, hipStream_t stream) {
    const dim3 grid((batch.total_rows + 3) / 4);
    if (m == 2) fused_multi_gemm_smallm_kernel<2><<<grid, dim3(128), 0, stream>>>(batch, x, cols);
    else if (m == 3) fused_multi_gemm_smallm_kernel<3><<<grid, dim3(128), 0, stream>>>(batch, x, cols);
    else if (m == 4) fused_multi_gemm_smallm_kernel<4><<<grid, dim3(128), 0, stream>>>(batch, x, cols);
}

}  // namespace halo_dory2_ops
