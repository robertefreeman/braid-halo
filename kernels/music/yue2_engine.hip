// YuE2-3B MoT (AR + NAR) HIP Inference Engine for Strix Halo (gfx1151)
// - AR: 28-layer Qwen3-style causal decoder (H=2048, 16Q/8KV, head_dim=128, FFN=6144, QK-RMSNorm, RoPE 1e6)
//       Auto-dispatches W8A16 (HP) or U4A16 g=32 (Max-Speed) using lm_ops.hip GEMV + HIP Graph decode!
// - NAR: 28-layer flow-matching velocity transformer (native BF16 hipBLASLt GEMMs, frozen AR KV cache,
//        hybrid bidirectional FlashAttention over [K_ar | K_nar], midpoint ODE solver).

#include "halo_yue2.h"
#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// Reuse tuned GEMV / dequant kernels from lm_ops.hip (namespace halo_lm_ops)
namespace halo_lm_ops {
void launch_w8a16_gemv(const int8_t* w, const float* scale, const hip_bfloat16* x,
                       hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, hipStream_t stream);
void launch_w8a16_dequant(const int8_t* w, const float* scale, hip_bfloat16* out,
                          size_t count, int cols, hipStream_t stream);
} // namespace halo_lm_ops
using halo_lm_ops::launch_w8a16_gemv;
using halo_lm_ops::launch_u4a16_g32_gemv;
using halo_lm_ops::launch_w8a16_dequant;

#define Y2_HIP_CHECK(call)                                                      \
    do {                                                                        \
        hipError_t _e = (call);                                                 \
        if (_e != hipSuccess) {                                                 \
            std::fprintf(stderr, "[yue2] HIP error %s at %s:%d\n",              \
                         hipGetErrorString(_e), __FILE__, __LINE__);            \
            return -1;                                                          \
        }                                                                       \
    } while (0)

#define Y2_LT_CHECK(call)                                                       \
    do {                                                                        \
        hipblasStatus_t _s = (call);                                            \
        if (_s != HIPBLAS_STATUS_SUCCESS) {                                     \
            std::fprintf(stderr, "[yue2] hipBLASLt error %d at %s:%d\n",        \
                         (int)_s, __FILE__, __LINE__);                          \
            return -1;                                                          \
        }                                                                       \
    } while (0)

namespace {

constexpr int kLayers = 28;
constexpr int kHidden = 2048;
constexpr int kQHeads = 16;
constexpr int kKVHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQDim = kQHeads * kHeadDim;      // 2048
constexpr int kKVDim = kKVHeads * kHeadDim;    // 1024
constexpr int kQKVDim = kQDim + 2 * kKVDim;    // 4096
constexpr int kFfn = 6144;
constexpr int kGateUpDim = 2 * kFfn;           // 12288
constexpr int kVocab = 184704;
constexpr int kLatentDim = 64;
constexpr int kTimeFreq = 256;
constexpr float kRmsEps = 1e-6f;
constexpr float kRopeBase = 1000000.0f;
constexpr float kLog2E = 1.4426950408889634f;

__constant__ float c_rope_inv_freq[64];

__device__ __forceinline__ float y2_wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) x += __shfl_xor(x, d, 32);
    return x;
}

__device__ __forceinline__ float y2_bf16f(hip_bfloat16 x) {
    return static_cast<float>(x);
}

// ── Fused AR Decode GEMV Kernels (L1/L2 direct, zero LDS barrier for add) ──

// Fused U4A16 g=32 GEMV + Residual Add: y[row] += W[row,:] @ x (1-row/block when rows<=2048, else 4-row/block)
__global__ __launch_bounds__(128) void y2_u4a16_g32_gemv_add_1row_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int rows, int cols) {
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int n_groups = cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const __half* sc_row = scales + static_cast<size_t>(row) * n_groups;
    const __half* mn_row = mins + static_cast<size_t>(row) * n_groups;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    float acc = 0.0f;
    for (int g = tid; g < n_groups; g += 128) {
        const float sc = __half2float(sc_row[g]);
        const float mn = __half2float(mn_row[g]);
        const uint4 wpack = w_row[g];
        const uint32_t words[4] = {wpack.x, wpack.y, wpack.z, wpack.w};
        float g_dot = 0.0f, x_sum = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t word = words[widx];
            const uint4 xv = x_vec[g * 4 + widx];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t byte = (word >> (j * 8)) & 0xFFu;
                const float x0 = y2_bf16f(xp[2 * j]), x1 = y2_bf16f(xp[2 * j + 1]);
                g_dot = fmaf(static_cast<float>(byte & 0xFu), x0, g_dot);
                g_dot = fmaf(static_cast<float>(byte >> 4), x1, g_dot);
                x_sum += x0 + x1;
            }
        }
        acc = fmaf(g_dot, sc, fmaf(x_sum, mn, acc));
    }
    acc = y2_wave_sum(acc);
    __shared__ float wsum[4];
    // Zero-init so a 64-thread launch (2 warps) leaves wsum[2..4) at 0.
    if (tid < 4) wsum[tid] = 0.0f;
    __syncthreads();
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) y[row] = hip_bfloat16(y2_bf16f(y[row]) + wsum[0] + wsum[1] + wsum[2] + wsum[3]);
}

// Fused W8A16 GEMV + Residual Add (1-row/block for rows<=2048)
__global__ __launch_bounds__(128) void y2_w8a16_gemv_add_1row_kernel(
    const int8_t* __restrict__ w, const float* __restrict__ scale,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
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
            acc = fmaf(static_cast<float>(q[i]), y2_bf16f(xv0[i]), acc);
            acc = fmaf(static_cast<float>(q[i + 8]), y2_bf16f(xv1[i]), acc);
        }
    }
    acc = y2_wave_sum(acc);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) y[row] = hip_bfloat16(y2_bf16f(y[row]) + (wsum[0] + wsum[1] + wsum[2] + wsum[3]) * scale[row]);
}

// Fused U4A16 g=32 Gate+Up GEMV + SwiGLU: y[r] = silu(W_g[r]@x) * (W_u[r]@x)
__global__ __launch_bounds__(128) void y2_u4a16_g32_gate_up_swiglu_kernel(
    const uint8_t* __restrict__ qw, const __half* __restrict__ scales, const __half* __restrict__ mins,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;

    __shared__ uint4 s_x[kHidden / 8]; // 4 KiB LDS for cols=2048
    const int vec8 = cols >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = threadIdx.x; c < vec8; c += 128) s_x[c] = x_vec[c];
    __syncthreads();

    if (row >= ffn) return;
    const int n_groups = cols >> 5;
    const uint4* wg = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(row) * (cols >> 1));
    const uint4* wu = reinterpret_cast<const uint4*>(qw + static_cast<size_t>(ffn + row) * (cols >> 1));
    const __half* scg = scales + static_cast<size_t>(row) * n_groups;
    const __half* mng = mins + static_cast<size_t>(row) * n_groups;
    const __half* scu = scales + static_cast<size_t>(ffn + row) * n_groups;
    const __half* mnu = mins + static_cast<size_t>(ffn + row) * n_groups;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int g = lane; g < n_groups; g += 32) {
        const uint4 pg = wg[g], pu = wu[g];
        const uint32_t wdg[4] = {pg.x, pg.y, pg.z, pg.w};
        const uint32_t wdu[4] = {pu.x, pu.y, pu.z, pu.w};
        float gdg = 0.0f, gdu = 0.0f, xs = 0.0f;
        #pragma unroll
        for (int widx = 0; widx < 4; ++widx) {
            const uint32_t bg = wdg[widx], bu = wdu[widx];
            const uint4 xv = s_x[g * 4 + widx];
            const hip_bfloat16* xp = reinterpret_cast<const hip_bfloat16*>(&xv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t cg = (bg >> (j * 8)) & 0xFFu;
                const uint32_t cu = (bu >> (j * 8)) & 0xFFu;
                const float x0 = y2_bf16f(xp[2 * j]), x1 = y2_bf16f(xp[2 * j + 1]);
                gdg = fmaf(static_cast<float>(cg & 0xFu), x0, gdg);
                gdg = fmaf(static_cast<float>(cg >> 4), x1, gdg);
                gdu = fmaf(static_cast<float>(cu & 0xFu), x0, gdu);
                gdu = fmaf(static_cast<float>(cu >> 4), x1, gdu);
                xs += x0 + x1;
            }
        }
        acc_g = fmaf(gdg, __half2float(scg[g]), fmaf(xs, __half2float(mng[g]), acc_g));
        acc_u = fmaf(gdu, __half2float(scu[g]), fmaf(xs, __half2float(mnu[g]), acc_u));
    }
    const float gv = y2_wave_sum(acc_g);
    const float uv = y2_wave_sum(acc_u);
    if (lane == 0) y[row] = hip_bfloat16((gv / (1.0f + expf(-gv))) * uv);
}

// Fused W8A16 Gate+Up GEMV + SwiGLU
__global__ __launch_bounds__(128) void y2_w8a16_gate_up_swiglu_kernel(
    const int8_t* __restrict__ w_gu, const float* __restrict__ scale_gu,
    const hip_bfloat16* __restrict__ x, hip_bfloat16* __restrict__ y,
    int ffn, int cols) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row = blockIdx.x * 4 + warp;

    __shared__ uint4 s_x[kHidden / 8];
    const int vec8 = cols >> 3;
    const auto* x_vec = reinterpret_cast<const uint4*>(x);
    for (int c = threadIdx.x; c < vec8; c += 128) s_x[c] = x_vec[c];
    __syncthreads();

    if (row >= ffn) return;
    const auto* w_g = reinterpret_cast<const int4*>(w_gu + static_cast<size_t>(row) * cols);
    const auto* w_u = reinterpret_cast<const int4*>(w_gu + static_cast<size_t>(ffn + row) * cols);
    const int vec16_cols = cols >> 4;
    float acc_g = 0.0f, acc_u = 0.0f;
    for (int chunk = lane; chunk < vec16_cols; chunk += 32) {
        const int4 pg = w_g[chunk], pu = w_u[chunk];
        const int8_t* qg = reinterpret_cast<const int8_t*>(&pg);
        const int8_t* qu = reinterpret_cast<const int8_t*>(&pu);
        const uint4 x0 = s_x[chunk * 2], x1 = s_x[chunk * 2 + 1];
        const hip_bfloat16* xv0 = reinterpret_cast<const hip_bfloat16*>(&x0);
        const hip_bfloat16* xv1 = reinterpret_cast<const hip_bfloat16*>(&x1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float a0 = y2_bf16f(xv0[i]), a1 = y2_bf16f(xv1[i]);
            acc_g = fmaf(static_cast<float>(qg[i]), a0, acc_g);
            acc_g = fmaf(static_cast<float>(qg[i + 8]), a1, acc_g);
            acc_u = fmaf(static_cast<float>(qu[i]), a0, acc_u);
            acc_u = fmaf(static_cast<float>(qu[i + 8]), a1, acc_u);
        }
    }
    const float gv = y2_wave_sum(acc_g) * scale_gu[row];
    const float uv = y2_wave_sum(acc_u) * scale_gu[ffn + row];
    if (lane == 0) y[row] = hip_bfloat16((gv / (1.0f + expf(-gv))) * uv);
}

// ── Kernels ───────────────────────────────────────────────────────────────

__global__ void y2_u4a16_dequant_kernel(
    const uint8_t* __restrict__ qw,
    const __half* __restrict__ scales,
    const __half* __restrict__ mins,
    hip_bfloat16* __restrict__ out,
    int rows, int cols) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)rows * cols;
    if (idx >= total) return;
    int r = (int)(idx / cols);
    int c = (int)(idx % cols);
    uint8_t byte = qw[(size_t)r * (cols / 2) + (c >> 1)];
    int q = (c & 1) ? ((byte >> 4) & 0xF) : (byte & 0xF);
    int g = c >> 5;
    int ng = cols >> 5;
    float sc = __half2float(scales[(size_t)r * ng + g]);
    float mn = __half2float(mins[(size_t)r * ng + g]);
    out[idx] = hip_bfloat16(mn + sc * (float)q);
}

// Uncentered RMSNorm: y = x * rsqrt(mean(x^2) + eps) * weight
__global__ void y2_rmsnorm_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ w,
    hip_bfloat16* __restrict__ y,
    int rows, int dim, float eps) {
    int r = blockIdx.x;
    if (r >= rows) return;
    const hip_bfloat16* xr = x + (size_t)r * dim;
    hip_bfloat16* yr = y + (size_t)r * dim;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = static_cast<float>(xr[i]);
        ss += v * v;
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = ss;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    // Single-warp-safe reduction in y2_rmsnorm_kernel & y2_qkv_qknorm_rope_kernel:
    // Ensure smem[threadIdx.x] is NOT overwritten before all threads finish reading smem[0]!
    float inv = rsqrtf(smem[0] / (float)dim + eps);
    __syncthreads();
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = static_cast<float>(xr[i]) * inv * static_cast<float>(w[i]);
        yr[i] = hip_bfloat16(v);
    }
}

// Split fused QKV [T, 4096] -> Q [T, 16, 128], K [T, 8, 128], V [T, 8, 128]
// Applies per-head uncentered RMSNorm to Q & K, then full RoPE (half=64, base=1e6) at pos = pos_base + t.
// When d_pos_override != nullptr (single-token decode, T=1), writes K/V directly to k_out/v_out at row *d_pos_override!
__global__ void y2_qkv_qknorm_rope_kernel(
    const hip_bfloat16* __restrict__ qkv,
    const hip_bfloat16* __restrict__ q_norm_w,
    const hip_bfloat16* __restrict__ k_norm_w,
    hip_bfloat16* __restrict__ q_out,
    hip_bfloat16* __restrict__ k_out,
    hip_bfloat16* __restrict__ v_out,
    int T, int pos_base, const int32_t* __restrict__ d_pos_override) {
    // One block per (t, head_idx) where head_idx in [0..31]: 0..15=Q, 16..23=K, 24..31=V
    int t = blockIdx.y;
    int h = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x; // 0..127 (blockDim.x = 128)
    const hip_bfloat16* row = qkv + (size_t)t * kQKVDim;
    int kv_row = d_pos_override ? (*d_pos_override + t) : t;

    if (h >= 24) {
        int vh = h - 24;
        v_out[((size_t)kv_row * kKVHeads + vh) * kHeadDim + tid] = row[kQDim + kKVDim + vh * kHeadDim + tid];
        return;
    }

    bool is_q = (h < 16);
    const hip_bfloat16* src = is_q ? (row + h * kHeadDim) : (row + kQDim + (h - 16) * kHeadDim);
    const hip_bfloat16* nw = is_q ? q_norm_w : k_norm_w;
    float v = static_cast<float>(src[tid]);
    __shared__ float smem[128];
    smem[tid] = v * v;
    __syncthreads();
    for (int s = 64; s > 0; s >>= 1) {
        if (tid < s) smem[tid] += smem[tid + s];
        __syncthreads();
    }
    float inv = rsqrtf(smem[0] / (float)kHeadDim + kRmsEps);
    __syncthreads();
    float normed = v * inv * static_cast<float>(nw[tid]);
    smem[tid] = normed;
    __syncthreads();

    int pos = d_pos_override ? (*d_pos_override + t) : (pos_base + t);
    int j = tid & 63;
    float inv_freq = c_rope_inv_freq[j];
    float ang = (float)pos * inv_freq;
    float c = cosf(ang), s = sinf(ang);
    float x1 = smem[j], x2 = smem[j + 64];
    float out_v = (tid < 64) ? (x1 * c - x2 * s) : (x2 * c + x1 * s);

    if (is_q) {
        q_out[((size_t)t * kQHeads + h) * kHeadDim + tid] = hip_bfloat16(out_v);
    } else {
        k_out[((size_t)kv_row * kKVHeads + (h - 16)) * kHeadDim + tid] = hip_bfloat16(out_v);
    }
}

// Ultra-fast Wave32 Split-K GQA decode with 2Q-per-KV sharing (50% less KV LPDDR5X traffic!):
// Grid: (kKVHeads=8, kGqaSplits=32) = 256 wave32 blocks across 40 CUs.
// Each wave32 loads K[t] and V[t] ONCE and updates both paired Q heads (2*kvh and 2*kvh+1)
// using hardware exp2f() (v_exp_f32) with scale * log2(e) and ZERO __syncthreads()!
constexpr int kGqaSplits = 32;

__global__ __launch_bounds__(32) void y2_gqa_decode_splitk_s1(
    const hip_bfloat16* __restrict__ q,       // [16, 128]
    const hip_bfloat16* __restrict__ k_cache, // [max_ctx, 8, 128]
    const hip_bfloat16* __restrict__ v_cache, // [max_ctx, 8, 128]
    float* __restrict__ part_o,               // [16, kGqaSplits, 128]
    float* __restrict__ part_m,               // [16, kGqaSplits]
    float* __restrict__ part_l,               // [16, kGqaSplits]
    const int32_t* __restrict__ d_pos) {
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int qh0 = kvh << 1;
    const int qh1 = qh0 + 1;
    const int lane = threadIdx.x; // 0..31 -> dims [lane*4 .. lane*4+3]
    const int d4 = lane * 4;
    const int seq_len = (*d_pos) + 1;
    const int chunk = (seq_len + kGqaSplits - 1) / kGqaSplits;
    const int t0 = sp * chunk;
    const int t1 = min(seq_len, t0 + chunk);
    float* po0 = part_o + (qh0 * kGqaSplits + sp) * kHeadDim + d4;
    float* po1 = part_o + (qh1 * kGqaSplits + sp) * kHeadDim + d4;
    if (t0 >= t1) {
        if (lane == 0) {
            part_m[qh0 * kGqaSplits + sp] = -1e30f;
            part_l[qh0 * kGqaSplits + sp] = 0.0f;
            part_m[qh1 * kGqaSplits + sp] = -1e30f;
            part_l[qh1 * kGqaSplits + sp] = 0.0f;
        }
        po0[0] = 0.0f; po0[1] = 0.0f; po0[2] = 0.0f; po0[3] = 0.0f;
        po1[0] = 0.0f; po1[1] = 0.0f; po1[2] = 0.0f; po1[3] = 0.0f;
        return;
    }

    constexpr float kScaleLog2E = 0.08838834764831845f * kLog2E;
    union { uint64_t u; hip_bfloat16 b[4]; } qu0, qu1, ku, vu;
    qu0.u = *reinterpret_cast<const uint64_t*>(q + qh0 * kHeadDim + d4);
    qu1.u = *reinterpret_cast<const uint64_t*>(q + qh1 * kHeadDim + d4);
    const float q00 = y2_bf16f(qu0.b[0]) * kScaleLog2E;
    const float q01 = y2_bf16f(qu0.b[1]) * kScaleLog2E;
    const float q02 = y2_bf16f(qu0.b[2]) * kScaleLog2E;
    const float q03 = y2_bf16f(qu0.b[3]) * kScaleLog2E;
    const float q10 = y2_bf16f(qu1.b[0]) * kScaleLog2E;
    const float q11 = y2_bf16f(qu1.b[1]) * kScaleLog2E;
    const float q12 = y2_bf16f(qu1.b[2]) * kScaleLog2E;
    const float q13 = y2_bf16f(qu1.b[3]) * kScaleLog2E;

    float m0 = -1e30f, l0 = 0.0f, a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
    const size_t kv_stride = (size_t)kKVHeads * kHeadDim;
    const hip_bfloat16* k_base = k_cache + (size_t)kvh * kHeadDim + d4;
    const hip_bfloat16* v_base = v_cache + (size_t)kvh * kHeadDim + d4;

    for (int t = t0; t < t1; ++t) {
        ku.u = *reinterpret_cast<const uint64_t*>(k_base + (size_t)t * kv_stride);
        vu.u = *reinterpret_cast<const uint64_t*>(v_base + (size_t)t * kv_stride);
        const float k0 = y2_bf16f(ku.b[0]), k1 = y2_bf16f(ku.b[1]);
        const float k2 = y2_bf16f(ku.b[2]), k3 = y2_bf16f(ku.b[3]);
        const float v0 = y2_bf16f(vu.b[0]), v1 = y2_bf16f(vu.b[1]);
        const float v2 = y2_bf16f(vu.b[2]), v3 = y2_bf16f(vu.b[3]);

        float s0 = fmaf(q00, k0, fmaf(q01, k1, fmaf(q02, k2, q03 * k3)));
        float s1 = fmaf(q10, k0, fmaf(q11, k1, fmaf(q12, k2, q13 * k3)));
        s0 = y2_wave_sum(s0);
        s1 = y2_wave_sum(s1);

        const float m0_new = fmaxf(m0, s0);
        const float al0 = exp2f(m0 - m0_new);
        const float p0 = exp2f(s0 - m0_new);
        l0 = l0 * al0 + p0;
        a00 = fmaf(p0, v0, a00 * al0);
        a01 = fmaf(p0, v1, a01 * al0);
        a02 = fmaf(p0, v2, a02 * al0);
        a03 = fmaf(p0, v3, a03 * al0);
        m0 = m0_new;

        const float m1_new = fmaxf(m1, s1);
        const float al1 = exp2f(m1 - m1_new);
        const float p1 = exp2f(s1 - m1_new);
        l1 = l1 * al1 + p1;
        a10 = fmaf(p1, v0, a10 * al1);
        a11 = fmaf(p1, v1, a11 * al1);
        a12 = fmaf(p1, v2, a12 * al1);
        a13 = fmaf(p1, v3, a13 * al1);
        m1 = m1_new;
    }
    if (lane == 0) {
        part_m[qh0 * kGqaSplits + sp] = m0;
        part_l[qh0 * kGqaSplits + sp] = l0;
        part_m[qh1 * kGqaSplits + sp] = m1;
        part_l[qh1 * kGqaSplits + sp] = l1;
    }
    po0[0] = a00; po0[1] = a01; po0[2] = a02; po0[3] = a03;
    po1[0] = a10; po1[1] = a11; po1[2] = a12; po1[3] = a13;
}

__global__ __launch_bounds__(128) void y2_gqa_decode_splitk_s2(
    const float* __restrict__ part_o,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    hip_bfloat16* __restrict__ out) {
    int qh = blockIdx.x;
    int d = threadIdx.x;
    float m_max = -1e30f;
    for (int sp = 0; sp < kGqaSplits; ++sp) {
        float lp = part_l[qh * kGqaSplits + sp];
        if (lp > 0.0f) m_max = fmaxf(m_max, part_m[qh * kGqaSplits + sp]);
    }
    float l_tot = 0.0f, acc = 0.0f;
    for (int sp = 0; sp < kGqaSplits; ++sp) {
        float lp = part_l[qh * kGqaSplits + sp];
        if (lp > 0.0f) {
            float w = exp2f(part_m[qh * kGqaSplits + sp] - m_max);
            l_tot += lp * w;
            acc += part_o[(qh * kGqaSplits + sp) * kHeadDim + d] * w;
        }
    }
    out[qh * kHeadDim + d] = hip_bfloat16(acc / (l_tot + 1e-9f));
}

// Fast Tiled FlashAttention for gfx1151 (BF16 WMMA / LDS-cached K,V tiles):
// Block = 128 threads = 4 wave32s, handling BQ = 4 query rows simultaneously!
// Each KV tile of BK = 16 keys is loaded ONCE into LDS [16, 128] (4 KiB K + 4 KiB V = 8 KiB LDS),
// reused across all 4 query rows in registers -> 4x less K/V LPDDR5X traffic + 16x fewer barriers!
constexpr int kFaBQ = 4;
constexpr int kFaBK = 16;

__global__ __launch_bounds__(128) void y2_flash_attn_kernel(
    const hip_bfloat16* __restrict__ Q,      // [S_q, 16, 128]
    const hip_bfloat16* __restrict__ K_ar,   // [S_ar, 8, 128]
    const hip_bfloat16* __restrict__ V_ar,   // [S_ar, 8, 128]
    const hip_bfloat16* __restrict__ K_cur,  // [S_cur, 8, 128]
    const hip_bfloat16* __restrict__ V_cur,  // [S_cur, 8, 128]
    hip_bfloat16* __restrict__ O,            // [S_q, 16, 128]
    int S_q, int S_ar, int S_cur, int is_causal) {
    // Grid: ((S_q + 3) / 4, 16)
    int q_base = blockIdx.x * kFaBQ;
    int qh = blockIdx.y;
    int kvh = qh >> 1;
    int tid = threadIdx.x;     // 0..127
    int warp = tid >> 5;       // 0..3 -> handles query row q_base + warp!
    int lane = tid & 31;       // 0..31 -> handles 4 head_dim elements: lane*4 .. lane*4+3!
    int qi = q_base + warp;
    bool q_valid = (qi < S_q);

    const float scale = 0.08838834764831845f;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (q_valid) {
        const hip_bfloat16* qp = Q + ((size_t)qi * kQHeads + qh) * kHeadDim + lane * 4;
        q0 = static_cast<float>(qp[0]) * scale;
        q1 = static_cast<float>(qp[1]) * scale;
        q2 = static_cast<float>(qp[2]) * scale;
        q3 = static_cast<float>(qp[3]) * scale;
    }

    float m = -1e30f, l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    __shared__ hip_bfloat16 sK[kFaBK][kHeadDim];
    __shared__ hip_bfloat16 sV[kFaBK][kHeadDim];

    int total_k = is_causal ? min(S_ar + S_cur, q_base + kFaBQ) : (S_ar + S_cur);
    for (int k_base = 0; k_base < total_k; k_base += kFaBK) {
        int bk = min(kFaBK, total_k - k_base);
        // Cooperatively load bk x 128 elements (2048 bf16 = 512 uint2) with 128 threads
        for (int idx = tid; idx < bk * (kHeadDim / 4); idx += 128) {
            int j = idx >> 5;       // 0..bk-1 (since kHeadDim/4 = 32)
            int c4 = (idx & 31) * 4;
            int ki = k_base + j;
            const hip_bfloat16* kp = (ki < S_ar)
                ? (K_ar + ((size_t)ki * kKVHeads + kvh) * kHeadDim + c4)
                : (K_cur + ((size_t)(ki - S_ar) * kKVHeads + kvh) * kHeadDim + c4);
            const hip_bfloat16* vp = (ki < S_ar)
                ? (V_ar + ((size_t)ki * kKVHeads + kvh) * kHeadDim + c4)
                : (V_cur + ((size_t)(ki - S_ar) * kKVHeads + kvh) * kHeadDim + c4);
            *reinterpret_cast<uint64_t*>(&sK[j][c4]) = *reinterpret_cast<const uint64_t*>(kp);
            *reinterpret_cast<uint64_t*>(&sV[j][c4]) = *reinterpret_cast<const uint64_t*>(vp);
        }
        __syncthreads();

        if (q_valid) {
            int k_lim = is_causal ? min(bk, qi - k_base + 1) : bk;
            for (int j = 0; j < k_lim; ++j) {
                const hip_bfloat16* ks = &sK[j][lane * 4];
                const hip_bfloat16* vs = &sV[j][lane * 4];
                float dot = q0 * static_cast<float>(ks[0])
                          + q1 * static_cast<float>(ks[1])
                          + q2 * static_cast<float>(ks[2])
                          + q3 * static_cast<float>(ks[3]);
                // Pure wave32 shuffle reduction — ZERO __syncthreads() inside the KV loop!
                for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
                if (k_base + j == 0) {
                    m = dot;
                    l = 1.0f;
                    a0 = static_cast<float>(vs[0]);
                    a1 = static_cast<float>(vs[1]);
                    a2 = static_cast<float>(vs[2]);
                    a3 = static_cast<float>(vs[3]);
                } else {
                    float m_new = fmaxf(m, dot);
                    float alpha = expf(m - m_new);
                    float p = expf(dot - m_new);
                    l = l * alpha + p;
                    a0 = a0 * alpha + p * static_cast<float>(vs[0]);
                    a1 = a1 * alpha + p * static_cast<float>(vs[1]);
                    a2 = a2 * alpha + p * static_cast<float>(vs[2]);
                    a3 = a3 * alpha + p * static_cast<float>(vs[3]);
                    m = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = 1.0f / (l + 1e-9f);
        hip_bfloat16* op = O + ((size_t)qi * kQHeads + qh) * kHeadDim + lane * 4;
        op[0] = hip_bfloat16(a0 * inv_l);
        op[1] = hip_bfloat16(a1 * inv_l);
        op[2] = hip_bfloat16(a2 * inv_l);
        op[3] = hip_bfloat16(a3 * inv_l);
    }
}

using y2_bf16x16 = short __attribute__((ext_vector_type(16)));
using y2_f32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float y2_half_wave_max(float v) {
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        v = fmaxf(v, __shfl_xor(v, d, 32));
    }
    return v;
}

__device__ __forceinline__ float y2_half_wave_sum(float v) {
    #pragma unroll
    for (int d = 8; d >= 1; d >>= 1) {
        v += __shfl_xor(v, d, 32);
    }
    return v;
}

__device__ __forceinline__ short y2_f32_to_bf16_bits(float v) {
    hip_bfloat16 b(v);
    short out;
    __builtin_memcpy(&out, &b, sizeof(short));
    return out;
}

// ── Fused BF16 WMMA FlashAttention-2 for NAR GQA (16 Q heads / 8 KV heads, D=128) ──
// Grid: ((N_nar + 63) / 64, 16) -> 4 warps/block = 64 Q rows per block, BC = 64 KV cols/tile.
// Zero pack/unpack kernels, zero materialized O(T^2) score/prob buffers in GTT!
// Uses native RDNA3.5 __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32 with online log2 softmax.
constexpr int kNarFaBR = 64;
constexpr int kNarFaBC = 64;
constexpr int kNarFaPadK = 132;  // 128 + 4 bf16 (8B aligned, zero bank conflicts)
constexpr int kNarFaPadV = 68;   // 64 + 4 bf16 (8B aligned)

__global__ __launch_bounds__(128) void y2_nar_wmma_flash_attn_kernel(
    const hip_bfloat16* __restrict__ Q,      // [N_nar, 16, 128]
    const hip_bfloat16* __restrict__ K_ar,   // [S_ar, 8, 128]
    const hip_bfloat16* __restrict__ V_ar,   // [S_ar, 8, 128]
    const hip_bfloat16* __restrict__ K_nar,  // [N_nar, 8, 128]
    const hip_bfloat16* __restrict__ V_nar,  // [N_nar, 8, 128]
    hip_bfloat16* __restrict__ O,            // [N_nar, 16, 128]
    int N_nar, int S_ar) {
    const int q_blk = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh >> 1;
    const int tid = threadIdx.x;       // 0..127
    const int warp_id = tid >> 5;      // 0..3
    const int lane_id = tid & 31;      // 0..31
    const int lane_m16 = lane_id & 15; // 0..15
    const int half_id = lane_id >> 4;  // 0 or 1

    const int S_k = S_ar + N_nar;
    const int q_row_self = q_blk * kNarFaBR + warp_id * 16 + lane_m16;

    // Load Q[16, 128] for this warp directly into 8 bf16x16 register fragments (128/16 = 8 tiles)
    y2_bf16x16 q_frag[8];
    if (q_row_self < N_nar) {
        const y2_bf16x16* q_ptr = reinterpret_cast<const y2_bf16x16*>(
            Q + ((size_t)q_row_self * kQHeads + qh) * kHeadDim);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            q_frag[c] = q_ptr[c];
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            #pragma unroll
            for (int d = 0; d < 16; ++d) q_frag[c][d] = 0;
        }
    }

    // Total LDS: 64*132*2 (16896 B) + 128*68*2 (17408 B) + 4*16*68*2 (8704 B) = 43,008 B (42 KiB <= 64 KiB)
    __shared__ short lds_K[kNarFaBC][kNarFaPadK];
    __shared__ short lds_VT[kHeadDim][kNarFaPadV];
    __shared__ short lds_P[4][16 * kNarFaPadV];

    y2_f32x8 o_acc[8];
    #pragma unroll
    for (int d = 0; d < 8; ++d) {
        o_acc[d] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    float m_row[8];
    float l_row[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        m_row[r] = -1e30f;
        l_row[r] = 0.0f;
    }

    constexpr float kScaleLog2 = 0.08838834764831845f * kLog2E;
    const int num_kv_blocks = (S_k + kNarFaBC - 1) / kNarFaBC;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        // 128 threads load 64 KV rows x 128 bf16: 2 threads per row, each handles 64 bf16 = 8 uint4!
        const int kv_local = tid >> 1;  // 0..63
        const int half_row = tid & 1;   // 0 or 1
        const int k_global = kv_blk * kNarFaBC + kv_local;

        if (k_global < S_k) {
            const hip_bfloat16* k_src = (k_global < S_ar)
                ? (K_ar + ((size_t)k_global * kKVHeads + kvh) * kHeadDim)
                : (K_nar + ((size_t)(k_global - S_ar) * kKVHeads + kvh) * kHeadDim);
            const hip_bfloat16* v_src = (k_global < S_ar)
                ? (V_ar + ((size_t)k_global * kKVHeads + kvh) * kHeadDim)
                : (V_nar + ((size_t)(k_global - S_ar) * kKVHeads + kvh) * kHeadDim);
            const uint4* k_u4 = reinterpret_cast<const uint4*>(k_src);
            const uint4* v_u4 = reinterpret_cast<const uint4*>(v_src);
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
                for (int d = 0; d < 8; ++d) {
                    lds_VT[u4_idx * 8 + d][kv_local] = vs[d];
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int u4_idx = half_row * 8 + t;
                uint2* k_lds_u2 = reinterpret_cast<uint2*>(&lds_K[kv_local][u4_idx * 8]);
                k_lds_u2[0] = uint2{0u, 0u};
                k_lds_u2[1] = uint2{0u, 0u};
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    lds_VT[u4_idx * 8 + d][kv_local] = 0;
                }
            }
        }
        __syncthreads();

        // 1. S = Q @ K^T -> 4 tiles of [16, 16] per warp
        y2_f32x8 s_acc[4];
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            s_acc[n_t] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            const int k_row = n_t * 16 + lane_m16;
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                y2_bf16x16 k_frag = *reinterpret_cast<const y2_bf16x16*>(&lds_K[k_row][c * 16]);
                s_acc[n_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(q_frag[c], k_frag, s_acc[n_t]);
            }
        }

        // Mask out-of-bounds KV columns & scale into log2 domain
        #pragma unroll
        for (int n_t = 0; n_t < 4; ++n_t) {
            const int col_global = kv_blk * kNarFaBC + n_t * 16 + lane_m16;
            const bool col_ok = (col_global < S_k);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                s_acc[n_t][r] = col_ok ? (s_acc[n_t][r] * kScaleLog2) : -1e30f;
            }
        }

        // 2. Online softmax per row r=0..7 across half-wave
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float m_loc = fmaxf(fmaxf(s_acc[0][r], s_acc[1][r]), fmaxf(s_acc[2][r], s_acc[3][r]));
            float m_blk = y2_half_wave_max(m_loc);
            float m_new = fmaxf(m_row[r], m_blk);
            float alpha = exp2f(m_row[r] - m_new);

            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o_acc[d][r] *= alpha;
            }

            float p0 = exp2f(s_acc[0][r] - m_new);
            float p1 = exp2f(s_acc[1][r] - m_new);
            float p2 = exp2f(s_acc[2][r] - m_new);
            float p3 = exp2f(s_acc[3][r] - m_new);

            l_row[r] = l_row[r] * alpha + y2_half_wave_sum(p0 + p1 + p2 + p3);
            m_row[r] = m_new;

            const int p_row = half_id + r * 2;
            lds_P[warp_id][p_row * kNarFaPadV + 0 * 16 + lane_m16] = y2_f32_to_bf16_bits(p0);
            lds_P[warp_id][p_row * kNarFaPadV + 1 * 16 + lane_m16] = y2_f32_to_bf16_bits(p1);
            lds_P[warp_id][p_row * kNarFaPadV + 2 * 16 + lane_m16] = y2_f32_to_bf16_bits(p2);
            lds_P[warp_id][p_row * kNarFaPadV + 3 * 16 + lane_m16] = y2_f32_to_bf16_bits(p3);
        }
        asm volatile("" ::: "memory");

        // 3. O += P @ V -> 8 tiles of [16, 16] along D=128
        #pragma unroll
        for (int c_kv = 0; c_kv < 4; ++c_kv) {
            y2_bf16x16 p_frag = *reinterpret_cast<const y2_bf16x16*>(&lds_P[warp_id][lane_m16 * kNarFaPadV + c_kv * 16]);
            #pragma unroll
            for (int d_t = 0; d_t < 8; ++d_t) {
                const int v_col = d_t * 16 + lane_m16;
                y2_bf16x16 v_frag = *reinterpret_cast<const y2_bf16x16*>(&lds_VT[v_col][c_kv * 16]);
                o_acc[d_t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(p_frag, v_frag, o_acc[d_t]);
            }
        }
        __syncthreads();
    }

    // Write normalized output O[q_row, qh, 0..127]
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int q_row = q_blk * kNarFaBR + warp_id * 16 + half_id + r * 2;
        if (q_row >= N_nar) continue;
        const float inv_l = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        hip_bfloat16* out_ptr = O + ((size_t)q_row * kQHeads + qh) * kHeadDim;
        #pragma unroll
        for (int d_t = 0; d_t < 8; ++d_t) {
            out_ptr[d_t * 16 + lane_m16] = hip_bfloat16(o_acc[d_t][r] * inv_l);
        }
    }
}

// ── Elementwise / ODE Helper Kernels ──────────────────────────────────────

__global__ void y2_swiglu_kernel(
    const hip_bfloat16* __restrict__ gate_up, // [T, 2*FFN]
    hip_bfloat16* __restrict__ out,           // [T, FFN]
    int T, int ffn) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * ffn;
    if (idx >= total) return;
    int t = (int)(idx / ffn);
    int j = (int)(idx % ffn);
    float g = static_cast<float>(gate_up[(size_t)t * (2 * ffn) + j]);
    float u = static_cast<float>(gate_up[(size_t)t * (2 * ffn) + ffn + j]);
        // Note: __expf(-g) overflows to +inf for g < -88 -> 1/(1+inf) = 0; use expf for exactness
        float silu = g / (1.0f + expf(-g));
        out[idx] = hip_bfloat16(silu * u);
}

__global__ void y2_add_inplace_kernel(hip_bfloat16* __restrict__ a, const hip_bfloat16* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = hip_bfloat16(static_cast<float>(a[i]) + static_cast<float>(b[i]));
}

__global__ void y2_bf16_to_f32_kernel(const hip_bfloat16* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<float>(in[i]);
}

__global__ void y2_pad_f32_to_bf16_kernel(
    const float* __restrict__ state, hip_bfloat16* __restrict__ x_nar, int T_lat) {
    int N_nar = T_lat + 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N_nar * kLatentDim;
    if (idx >= total) return;
    int r = (int)(idx / kLatentDim);
    int c = (int)(idx % kLatentDim);
    float v = (r >= 1 && r <= T_lat) ? state[(size_t)(r - 1) * kLatentDim + c] : 0.0f;
    x_nar[idx] = hip_bfloat16(v);
}

__global__ void y2_add_bias_time_pos_kernel(
    hip_bfloat16* __restrict__ x,           // [N_nar, 2048]
    const hip_bfloat16* __restrict__ bias,  // [2048]
    const hip_bfloat16* __restrict__ t_emb, // [2048]
    const hip_bfloat16* __restrict__ pe,    // [max_frames, 2048]
    int N_nar) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N_nar * kHidden;
    if (idx >= total) return;
    int r = (int)(idx / kHidden);
    int c = (int)(idx % kHidden);
    float v = static_cast<float>(x[idx]) + static_cast<float>(bias[c])
            + static_cast<float>(t_emb[c]) + static_cast<float>(pe[(size_t)r * kHidden + c]);
    x[idx] = hip_bfloat16(v);
}

__global__ void y2_slice_add_bias_f32_kernel(
    const hip_bfloat16* __restrict__ in_bf16, // [N_nar, 64]
    const hip_bfloat16* __restrict__ bias,    // [64]
    float* __restrict__ out_f32,              // [T_lat, 64]
    int T_lat) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T_lat * kLatentDim;
    if (idx >= total) return;
    int r = (int)(idx / kLatentDim);
    int c = (int)(idx % kLatentDim);
    float v = static_cast<float>(in_bf16[(size_t)(r + 1) * kLatentDim + c]) + static_cast<float>(bias[c]);
    out_f32[idx] = v;
}

__global__ void y2_axpy_f32_kernel(
    const float* __restrict__ base, const float* __restrict__ vel, float* __restrict__ dst, float alpha, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = base[i] + alpha * vel[i];
}

__global__ void y2_ab_step_f32_kernel(
    float* __restrict__ state,
    const float* __restrict__ h0, const float* __restrict__ h1, const float* __restrict__ h2,
    float w0, float w1, float w2, float scale, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = w0 * h0[i];
    if (h1) v += w1 * h1[i];
    if (h2) v += w2 * h2[i];
    state[i] += scale * v;
}

static std::vector<float> y2_ab_weights(const std::vector<double>& nodes, double start, double end) {
    const double mid = 0.5 * (start + end);
    const double half = 0.5 * (start - end);
    const double pts[2] = {mid - half / std::sqrt(3.0), mid + half / std::sqrt(3.0)};
    std::vector<float> w(nodes.size(), 0.0f);
    for (size_t i = 0; i < nodes.size(); ++i) {
        double sum = 0.0;
        for (double x : pts) {
            double val = 1.0;
            for (size_t j = 0; j < nodes.size(); ++j) {
                if (j != i) val *= (x - nodes[j]) / (nodes[i] - nodes[j]);
            }
            sum += val;
        }
        w[i] = static_cast<float>(0.5 * sum);
    }
    return w;
}

__global__ void y2_time_embed_sin_kernel(float t_shifted, hip_bfloat16* __restrict__ out) {
    int j = threadIdx.x; // 0..127
    float freq = expf(-logf(10000.0f) * (float)j / 128.0f);
    float arg = t_shifted * freq;
    out[j] = hip_bfloat16(cosf(arg));
    out[j + 128] = hip_bfloat16(sinf(arg));
}

// Single-row BF16 linear y[N] = x[K] * W[N, K]^T + bias[N] (avoids hipBLASLt M=1 edge cases)
__global__ void y2_bf16_matvec_bias_kernel(
    const hip_bfloat16* __restrict__ x,
    const hip_bfloat16* __restrict__ W,
    const hip_bfloat16* __restrict__ bias,
    hip_bfloat16* __restrict__ y,
    int N, int K, int apply_silu) {
    int r = blockIdx.x;
    if (r >= N) return;
    const hip_bfloat16* wr = W + (size_t)r * K;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        acc += static_cast<float>(x[i]) * static_cast<float>(wr[i]);
    }
    __shared__ float smem[256];
    smem[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) smem[threadIdx.x] += smem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float v = smem[0] + (bias ? static_cast<float>(bias[r]) : 0.0f);
        if (apply_silu) v = v / (1.0f + expf(-v));
        y[r] = hip_bfloat16(v);
    }
}

// ── Weight structs ────────────────────────────────────────────────────────

struct QLinear {
    bool is_u4 = false;
    int rows = 0, cols = 0;
    int8_t* w8 = nullptr;
    float* s8 = nullptr;
    uint8_t* u4_qw = nullptr;
    __half* u4_sc = nullptr;
    __half* u4_mn = nullptr;
};

struct ArLayerW {
    hip_bfloat16* in_norm = nullptr;
    QLinear qkv;
    hip_bfloat16* q_norm = nullptr;
    hip_bfloat16* k_norm = nullptr;
    QLinear o_proj;
    hip_bfloat16* post_norm = nullptr;
    QLinear gate_up;
    QLinear down_proj;
};

struct NarLayerW {
    hip_bfloat16* in_norm = nullptr;
    hip_bfloat16* qkv = nullptr;
    hip_bfloat16* q_norm = nullptr;
    hip_bfloat16* k_norm = nullptr;
    hip_bfloat16* o_proj = nullptr;
    hip_bfloat16* pre_mlp_norm = nullptr;
    hip_bfloat16* gate_up = nullptr;
    hip_bfloat16* down_proj = nullptr;
};

static int load_raw_gpu(const HaloStFile& st, const std::string& name, void** dst, size_t* out_bytes = nullptr) {
    const HaloStTensorMeta* m = st.tensor(name);
    if (!m) {
        std::fprintf(stderr, "[yue2] missing tensor: %s\n", name.c_str());
        return -1;
    }
    const size_t nbytes = static_cast<size_t>(m->off1 - m->off0);
    Y2_HIP_CHECK(hipMalloc(dst, nbytes));
    Y2_HIP_CHECK(hipMemcpy(*dst, st.data_base + m->off0, nbytes, hipMemcpyHostToDevice));
    if (out_bytes) *out_bytes = nbytes;
    return 0;
}

static int load_qlinear(const HaloStFile& st, const std::string& base, QLinear& q, int rows, int cols) {
    q.rows = rows;
    q.cols = cols;
    if (st.meta.find(base + ".scales") != st.meta.end()) {
        q.is_u4 = true;
        if (load_raw_gpu(st, base + ".qweight", (void**)&q.u4_qw) != 0) return -1;
        if (load_raw_gpu(st, base + ".scales", (void**)&q.u4_sc) != 0) return -1;
        if (load_raw_gpu(st, base + ".mins", (void**)&q.u4_mn) != 0) return -1;
    } else {
        q.is_u4 = false;
        if (load_raw_gpu(st, base + ".weight", (void**)&q.w8) != 0) return -1;
        if (load_raw_gpu(st, base + ".scale", (void**)&q.s8) != 0) return -1;
    }
    return 0;
}

static void free_qlinear(QLinear& q) {
    if (q.w8) (void)hipFree(q.w8);
    if (q.s8) (void)hipFree(q.s8);
    if (q.u4_qw) (void)hipFree(q.u4_qw);
    if (q.u4_sc) (void)hipFree(q.u4_sc);
    if (q.u4_mn) (void)hipFree(q.u4_mn);
    q = {};
}

struct Y2GemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t layA = nullptr;
    hipblasLtMatrixLayout_t layB = nullptr;
    hipblasLtMatrixLayout_t layC = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};

static inline uint64_t y2_gemm_key(int M, int N, int K) {
    return (static_cast<uint64_t>(M) << 42) | (static_cast<uint64_t>(N) << 21) | static_cast<uint64_t>(K);
}

} // namespace

struct HaloYue2Engine {
    hipStream_t stream = nullptr;
    hipblasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;
    std::unordered_map<uint64_t, Y2GemmPlan> gemm_cache;
    int max_ctx = 8192;
    int vocab_start = 0;
    int vocab_count = kVocab;
    std::string last_err;

    // AR weights
    HaloStFile st_ar;
    const hip_bfloat16* embed_mmap = nullptr; // [kVocab, kHidden] BF16 demand-paged via mmap
    ArLayerW ar_layers[kLayers];
    hip_bfloat16* final_norm = nullptr;
    QLinear lm_head;

    // NAR weights
    NarLayerW nar_layers[kLayers];
    hip_bfloat16* vae2llm_w = nullptr;
    hip_bfloat16* vae2llm_b = nullptr;
    hip_bfloat16* llm2vae_w = nullptr;
    hip_bfloat16* llm2vae_b = nullptr;
    hip_bfloat16* time_w0 = nullptr;
    hip_bfloat16* time_b0 = nullptr;
    hip_bfloat16* time_w2 = nullptr;
    hip_bfloat16* time_b2 = nullptr;
    hip_bfloat16* latent_pe = nullptr;

    // KV cache: [kLayers, max_ctx, kKVDim]
    hip_bfloat16* k_cache = nullptr;
    hip_bfloat16* v_cache = nullptr;

    // Reusable scratch
    hip_bfloat16* d_dequant = nullptr; // max linear: [12288, 2048] = 50 MB
    hip_bfloat16* d_h = nullptr;
    hip_bfloat16* d_norm = nullptr;
    hip_bfloat16* d_qkv = nullptr;
    hip_bfloat16* d_q = nullptr;
    hip_bfloat16* d_k = nullptr;
    hip_bfloat16* d_v = nullptr;
    hip_bfloat16* d_attn = nullptr;
    hip_bfloat16* d_gate_up = nullptr;
    hip_bfloat16* d_mlp = nullptr;
    hip_bfloat16* d_logits_bf16 = nullptr;
    float* d_logits = nullptr;
    float* d_gqa_part_o = nullptr;
    float* d_gqa_part_m = nullptr;
    float* d_gqa_part_l = nullptr;
    int32_t* d_tok_id = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_ids_buf = nullptr;
    size_t cap_ids = 0;
    size_t cap_seq = 0;

    // NAR ODE scratch
    hip_bfloat16* d_t_sin = nullptr;
    hip_bfloat16* d_t_h = nullptr;
    hip_bfloat16* d_t_emb = nullptr;
    hip_bfloat16* d_x_nar = nullptr;
    hip_bfloat16* d_vel_bf16 = nullptr;
    float* d_state = nullptr;
    float* d_mid = nullptr;
    float* d_vel = nullptr;
    float* d_ab_hist[3] = {nullptr, nullptr, nullptr};
    size_t cap_nar = 0;

    // HIP Graph for single-token AR decode
    hipGraph_t dec_graph = nullptr;
    hipGraphExec_t dec_exec = nullptr;
    int graph_vocab_start = -1;
    int graph_vocab_count = -1;

    int ensure_seq(size_t T) {
        if (T <= cap_seq) return 0;
        auto realloc_bf16 = [](hip_bfloat16** p, size_t n) -> int {
            if (*p) (void)hipFree(*p);
            Y2_HIP_CHECK(hipMalloc(p, n * sizeof(hip_bfloat16)));
            return 0;
        };
        if (realloc_bf16(&d_h, T * kHidden) != 0) return -1;
        if (realloc_bf16(&d_norm, T * kHidden) != 0) return -1;
        if (realloc_bf16(&d_qkv, T * kQKVDim) != 0) return -1;
        if (realloc_bf16(&d_q, T * kQDim) != 0) return -1;
        if (realloc_bf16(&d_k, T * kKVDim) != 0) return -1;
        if (realloc_bf16(&d_v, T * kKVDim) != 0) return -1;
        if (realloc_bf16(&d_attn, T * kQDim) != 0) return -1;
        if (realloc_bf16(&d_gate_up, T * kGateUpDim) != 0) return -1;
        if (realloc_bf16(&d_mlp, T * kFfn) != 0) return -1;
        cap_seq = T;
        return 0;
    }

    int ensure_nar(size_t T_lat) {
        if (T_lat <= cap_nar) return 0;
        size_t N_nar = T_lat + 2;
        if (d_x_nar) (void)hipFree(d_x_nar);
        if (d_vel_bf16) (void)hipFree(d_vel_bf16);
        if (d_state) (void)hipFree(d_state);
        if (d_mid) (void)hipFree(d_mid);
        if (d_vel) (void)hipFree(d_vel);
        for (int i = 0; i < 3; ++i) { if (d_ab_hist[i]) (void)hipFree(d_ab_hist[i]); }
        Y2_HIP_CHECK(hipMalloc(&d_x_nar, N_nar * kLatentDim * sizeof(hip_bfloat16)));
        Y2_HIP_CHECK(hipMalloc(&d_vel_bf16, N_nar * kLatentDim * sizeof(hip_bfloat16)));
        Y2_HIP_CHECK(hipMalloc(&d_state, T_lat * kLatentDim * sizeof(float)));
        Y2_HIP_CHECK(hipMalloc(&d_mid, T_lat * kLatentDim * sizeof(float)));
        Y2_HIP_CHECK(hipMalloc(&d_vel, T_lat * kLatentDim * sizeof(float)));
        for (int i = 0; i < 3; ++i) {
            Y2_HIP_CHECK(hipMalloc(&d_ab_hist[i], T_lat * kLatentDim * sizeof(float)));
        }
        cap_nar = T_lat;
        return 0;
    }

    // Row-major Y[M, N] = X[M, K] * W^T where W is [N, K] row-major (BF16), with cached hipBLASLt plans
    int gemm_bf16_nt(const hip_bfloat16* X, const hip_bfloat16* W, hip_bfloat16* Y, int M, int N, int K) {
        const uint64_t key = y2_gemm_key(M, N, K);
        auto it = gemm_cache.find(key);
        if (it == gemm_cache.end()) {
            Y2GemmPlan p{};
            hipblasLtMatmulPreference_t pref = nullptr;
            hipblasOperation_t transT = HIPBLAS_OP_T, transN = HIPBLAS_OP_N;
            Y2_LT_CHECK(hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
            Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &transT, sizeof(transT)));
            Y2_LT_CHECK(hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN)));
            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&p.layA, HIP_R_16BF, K, N, K));
            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&p.layB, HIP_R_16BF, K, M, K));
            Y2_LT_CHECK(hipblasLtMatrixLayoutCreate(&p.layC, HIP_R_16BF, N, M, N));
            Y2_LT_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
            Y2_LT_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes)));

            hipblasLtMatmulHeuristicResult_t heur{};
            int returned = 0;
            Y2_LT_CHECK(hipblasLtMatmulAlgoGetHeuristic(lt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, 1, &heur, &returned));
            (void)hipblasLtMatmulPreferenceDestroy(pref);
            if (returned == 0) {
                (void)hipblasLtMatrixLayoutDestroy(p.layC);
                (void)hipblasLtMatrixLayoutDestroy(p.layB);
                (void)hipblasLtMatrixLayoutDestroy(p.layA);
                (void)hipblasLtMatmulDescDestroy(p.desc);
                std::fprintf(stderr, "[yue2] no hipBLASLt heuristic for M=%d N=%d K=%d\n", M, N, K);
                return -1;
            }
            p.algo = heur.algo;
            it = gemm_cache.emplace(key, p).first;
        }
        const Y2GemmPlan& p = it->second;
        float alpha = 1.0f, beta = 0.0f;
        Y2_LT_CHECK(hipblasLtMatmul(lt, p.desc, &alpha, W, p.layA, X, p.layB, &beta, Y, p.layC, Y, p.layC,
                                    &p.algo, lt_ws, lt_ws_bytes, stream));
        return 0;
    }

    int run_qlinear_gemv_add(const QLinear& q, const hip_bfloat16* x, hip_bfloat16* y) {
        if (q.is_u4) {
            // cols<=2048 => n_groups<=64, so 64 threads cover every group;
            // threads 64..127 would do no work. Keep 128 for wider rows.
            const int threads = (q.cols <= 2048) ? 64 : 128;
            hipLaunchKernelGGL(y2_u4a16_g32_gemv_add_1row_kernel, dim3(q.rows), dim3(threads), 0, stream,
                               q.u4_qw, q.u4_sc, q.u4_mn, x, y, q.rows, q.cols);
        } else {
            hipLaunchKernelGGL(y2_w8a16_gemv_add_1row_kernel, dim3(q.rows), dim3(128), 0, stream,
                               q.w8, q.s8, x, y, q.rows, q.cols);
        }
        return 0;
    }

    int run_qlinear_gate_up_swiglu(const QLinear& q, const hip_bfloat16* x, hip_bfloat16* y) {
        const int ffn = q.rows / 2;
        if (q.is_u4) {
            hipLaunchKernelGGL(y2_u4a16_g32_gate_up_swiglu_kernel, dim3((ffn + 3) / 4), dim3(128), 0, stream,
                               q.u4_qw, q.u4_sc, q.u4_mn, x, y, ffn, q.cols);
        } else {
            hipLaunchKernelGGL(y2_w8a16_gate_up_swiglu_kernel, dim3((ffn + 3) / 4), dim3(128), 0, stream,
                               q.w8, q.s8, x, y, ffn, q.cols);
        }
        return 0;
    }

    int run_qlinear_gemv(const QLinear& q, const hip_bfloat16* x, hip_bfloat16* y, int row_start = 0, int row_count = -1) {
        int r = (row_count > 0) ? row_count : q.rows;
        if (q.is_u4) {
            const uint8_t* qw = q.u4_qw + (size_t)row_start * (q.cols / 2);
            const __half* sc = q.u4_sc + (size_t)row_start * (q.cols / 32);
            const __half* mn = q.u4_mn + (size_t)row_start * (q.cols / 32);
            launch_u4a16_g32_gemv(qw, sc, mn, x, y, r, q.cols, stream);
        } else {
            const int8_t* w = q.w8 + (size_t)row_start * q.cols;
            const float* s = q.s8 + row_start;
            launch_w8a16_gemv(w, s, x, y, r, q.cols, stream);
        }
        return 0;
    }

    int run_qlinear_gemm(const QLinear& q, const hip_bfloat16* X, hip_bfloat16* Y, int M) {
        if (M == 1) return run_qlinear_gemv(q, X, Y);
        if (q.is_u4) {
            size_t total = (size_t)q.rows * q.cols;
            int blk = 256;
            hipLaunchKernelGGL(y2_u4a16_dequant_kernel, dim3((int)((total + blk - 1) / blk)), dim3(blk), 0, stream,
                               q.u4_qw, q.u4_sc, q.u4_mn, d_dequant, q.rows, q.cols);
        } else {
            launch_w8a16_dequant(q.w8, q.s8, d_dequant, (size_t)q.rows * (size_t)q.cols, q.cols, stream);
        }
        return gemm_bf16_nt(X, d_dequant, Y, M, q.rows, q.cols);
    }

    int ar_prefill_internal(const int32_t* token_ids, int length, bool compute_logits) {
        if (length <= 0 || length > max_ctx) return -1;
        if (ensure_seq((size_t)length) != 0) return -1;
        int blk = 256;
        size_t nh = (size_t)length * kHidden;
        std::vector<hip_bfloat16> h_emb(nh);
        for (int s = 0; s < length; ++s) {
            int tid = token_ids[s];
            if (tid < 0 || tid >= kVocab) tid = 0;
            std::memcpy(h_emb.data() + (size_t)s * kHidden,
                        embed_mmap + (size_t)tid * kHidden,
                        (size_t)kHidden * sizeof(hip_bfloat16));
        }
        Y2_HIP_CHECK(hipMemcpyAsync(d_h, h_emb.data(), nh * sizeof(hip_bfloat16), hipMemcpyHostToDevice, stream));

        const size_t kv_layer_stride = (size_t)max_ctx * kKVDim;
        for (int l = 0; l < kLayers; ++l) {
            const auto& L = ar_layers[l];
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(length), dim3(256), 0, stream,
                               d_h, L.in_norm, d_norm, length, kHidden, kRmsEps);
            if (run_qlinear_gemm(L.qkv, d_norm, d_qkv, length) != 0) return -1;
            hip_bfloat16* kc = k_cache + (size_t)l * kv_layer_stride;
            hip_bfloat16* vc = v_cache + (size_t)l * kv_layer_stride;
            hipLaunchKernelGGL(y2_qkv_qknorm_rope_kernel, dim3(32, length), dim3(128), 0, stream,
                               d_qkv, L.q_norm, L.k_norm, d_q, kc, vc, length, 0, nullptr);
            hipLaunchKernelGGL(y2_flash_attn_kernel, dim3((length + kFaBQ - 1) / kFaBQ, kQHeads), dim3(128), 0, stream,
                               d_q, nullptr, nullptr, kc, vc, d_attn, length, 0, length, 1);
            if (run_qlinear_gemm(L.o_proj, d_attn, d_norm, length) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);

            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(length), dim3(256), 0, stream,
                               d_h, L.post_norm, d_norm, length, kHidden, kRmsEps);
            if (run_qlinear_gemm(L.gate_up, d_norm, d_gate_up, length) != 0) return -1;
            size_t nf = (size_t)length * kFfn;
            hipLaunchKernelGGL(y2_swiglu_kernel, dim3((int)((nf + blk - 1) / blk)), dim3(blk), 0, stream,
                               d_gate_up, d_mlp, length, kFfn);
            if (run_qlinear_gemm(L.down_proj, d_mlp, d_norm, length) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);
        }

        if (compute_logits) {
            const hip_bfloat16* last_h = d_h + (size_t)(length - 1) * kHidden;
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                               last_h, final_norm, d_norm, 1, kHidden, kRmsEps);
            if (run_qlinear_gemv(lm_head, d_norm, d_logits_bf16, vocab_start, vocab_count) != 0) return -1;
            hipLaunchKernelGGL(y2_bf16_to_f32_kernel, dim3((vocab_count + 255) / 256), dim3(256), 0, stream,
                               d_logits_bf16, d_logits, vocab_count);
        }
        Y2_HIP_CHECK(hipStreamSynchronize(stream));
        return 0;
    }

    void invalidate_graph() {
        if (dec_exec) { (void)hipGraphExecDestroy(dec_exec); dec_exec = nullptr; }
        if (dec_graph) { (void)hipGraphDestroy(dec_graph); dec_graph = nullptr; }
        graph_vocab_start = -1;
        graph_vocab_count = -1;
    }

    int capture_decode_graph() {
        invalidate_graph();
        if (ensure_seq(1) != 0) return -1;
        Y2_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
        // d_h is uploaded directly from demand-paged embed_mmap before hipGraphLaunch
        const size_t kv_layer_stride = (size_t)max_ctx * kKVDim;
        for (int l = 0; l < kLayers; ++l) {
            const auto& L = ar_layers[l];
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                               d_h, L.in_norm, d_norm, 1, kHidden, kRmsEps);
            (void)run_qlinear_gemv(L.qkv, d_norm, d_qkv);
            hip_bfloat16* kc = k_cache + (size_t)l * kv_layer_stride;
            hip_bfloat16* vc = v_cache + (size_t)l * kv_layer_stride;
            // Fused QK-Norm + RoPE + direct KV cache write at *d_pos
            hipLaunchKernelGGL(y2_qkv_qknorm_rope_kernel, dim3(32, 1), dim3(128), 0, stream,
                               d_qkv, L.q_norm, L.k_norm, d_q, kc, vc, 1, 0, d_pos);
            // 2Q-per-KV Split-K GQA decode (8 KV heads x 32 splits)
            hipLaunchKernelGGL(y2_gqa_decode_splitk_s1, dim3(kKVHeads, kGqaSplits), dim3(32), 0, stream,
                               d_q, kc, vc, d_gqa_part_o, d_gqa_part_m, d_gqa_part_l, d_pos);
            hipLaunchKernelGGL(y2_gqa_decode_splitk_s2, dim3(kQHeads), dim3(128), 0, stream,
                               d_gqa_part_o, d_gqa_part_m, d_gqa_part_l, d_attn);
            // Fused o_proj + residual add into d_h
            (void)run_qlinear_gemv_add(L.o_proj, d_attn, d_h);

            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                               d_h, L.post_norm, d_norm, 1, kHidden, kRmsEps);
            // Fused gate_up + SwiGLU directly into d_mlp
            (void)run_qlinear_gate_up_swiglu(L.gate_up, d_norm, d_mlp);
            // Fused down_proj + residual add into d_h
            (void)run_qlinear_gemv_add(L.down_proj, d_mlp, d_h);
        }
        hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(1), dim3(256), 0, stream,
                           d_h, final_norm, d_norm, 1, kHidden, kRmsEps);
        (void)run_qlinear_gemv(lm_head, d_norm, d_logits_bf16, vocab_start, vocab_count);
        hipLaunchKernelGGL(y2_bf16_to_f32_kernel, dim3((vocab_count + 255) / 256), dim3(256), 0, stream,
                           d_logits_bf16, d_logits, vocab_count);
        Y2_HIP_CHECK(hipStreamEndCapture(stream, &dec_graph));
        Y2_HIP_CHECK(hipGraphInstantiate(&dec_exec, dec_graph, nullptr, nullptr, 0));
        graph_vocab_start = vocab_start;
        graph_vocab_count = vocab_count;
        return 0;
    }

    int nar_velocity_eval(const float* d_st, float raw_t, int S_ar, int visible_ar, int T_lat, float* d_out_vel) {
        const int N_nar = T_lat + 2;
        const int blk = 256;
        // 1. t_shifted = sigmoid(raw_t) (timestep_shift == 1.0)
        float t_shifted = 1.0f / (1.0f + std::exp(-raw_t));
        // Compute time_emb [2048] on host? No, in kernel — and remove per-GEMM sync (keep stream async!)
        hipLaunchKernelGGL(y2_time_embed_sin_kernel, dim3(1), dim3(128), 0, stream, t_shifted, d_t_sin);
        hipLaunchKernelGGL(y2_bf16_matvec_bias_kernel, dim3(kHidden), dim3(256), 0, stream,
                           d_t_sin, time_w0, time_b0, d_t_h, kHidden, kTimeFreq, 1);
        hipLaunchKernelGGL(y2_bf16_matvec_bias_kernel, dim3(kHidden), dim3(256), 0, stream,
                           d_t_h, time_w2, time_b2, d_t_emb, kHidden, kHidden, 0);

        // 2. Pad state -> x_nar [N_nar, 64] -> vae2llm -> + bias + t_emb + latent_pe
        size_t n_pad = (size_t)N_nar * kLatentDim;
        hipLaunchKernelGGL(y2_pad_f32_to_bf16_kernel, dim3((int)((n_pad + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_st, d_x_nar, T_lat);
        if (gemm_bf16_nt(d_x_nar, vae2llm_w, d_h, N_nar, kHidden, kLatentDim) != 0) return -1;
        size_t nh = (size_t)N_nar * kHidden;
        hipLaunchKernelGGL(y2_add_bias_time_pos_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_h, vae2llm_b, d_t_emb, latent_pe, N_nar);

        // 3. 28 NAR MoT layers attending to frozen AR KV [0..visible_ar) + NAR KV [0..N_nar)
        const size_t kv_layer_stride = (size_t)max_ctx * kKVDim;
        for (int l = 0; l < kLayers; ++l) {
            const auto& L = nar_layers[l];
            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(N_nar), dim3(256), 0, stream,
                               d_h, L.in_norm, d_norm, N_nar, kHidden, kRmsEps);
            if (gemm_bf16_nt(d_norm, L.qkv, d_qkv, N_nar, kQKVDim, kHidden) != 0) return -1;
            hipLaunchKernelGGL(y2_qkv_qknorm_rope_kernel, dim3(32, N_nar), dim3(128), 0, stream,
                               d_qkv, L.q_norm, L.k_norm, d_q, d_k, d_v, N_nar, S_ar, nullptr);
            const hip_bfloat16* kc = k_cache + (size_t)l * kv_layer_stride;
            const hip_bfloat16* vc = v_cache + (size_t)l * kv_layer_stride;
            hipLaunchKernelGGL(y2_nar_wmma_flash_attn_kernel,
                               dim3((N_nar + kNarFaBR - 1) / kNarFaBR, kQHeads), dim3(128), 0, stream,
                               d_q, kc, vc, d_k, d_v, d_attn, N_nar, visible_ar);
            if (gemm_bf16_nt(d_attn, L.o_proj, d_norm, N_nar, kHidden, kQDim) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);

            hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(N_nar), dim3(256), 0, stream,
                               d_h, L.pre_mlp_norm, d_norm, N_nar, kHidden, kRmsEps);
            if (gemm_bf16_nt(d_norm, L.gate_up, d_gate_up, N_nar, kGateUpDim, kHidden) != 0) return -1;
            size_t nf = (size_t)N_nar * kFfn;
            hipLaunchKernelGGL(y2_swiglu_kernel, dim3((int)((nf + blk - 1) / blk)), dim3(blk), 0, stream,
                               d_gate_up, d_mlp, N_nar, kFfn);
            if (gemm_bf16_nt(d_mlp, L.down_proj, d_norm, N_nar, kHidden, kFfn) != 0) return -1;
            hipLaunchKernelGGL(y2_add_inplace_kernel, dim3((int)((nh + blk - 1) / blk)), dim3(blk), 0, stream, d_h, d_norm, nh);
        }

        // 4. Shared final_norm -> llm2vae + bias -> slice [1..1+T_lat)
        hipLaunchKernelGGL(y2_rmsnorm_kernel, dim3(N_nar), dim3(256), 0, stream,
                           d_h, final_norm, d_norm, N_nar, kHidden, kRmsEps);
        if (gemm_bf16_nt(d_norm, llm2vae_w, d_vel_bf16, N_nar, kLatentDim, kHidden) != 0) return -1;
        size_t n_lat = (size_t)T_lat * kLatentDim;
        hipLaunchKernelGGL(y2_slice_add_bias_f32_kernel, dim3((int)((n_lat + blk - 1) / blk)), dim3(blk), 0, stream,
                           d_vel_bf16, llm2vae_b, d_out_vel, T_lat);
        return 0;
    }
};

static double clamped_logit(double t) {
    if (t <= 1e-12) return -20.0;
    if (t >= 1.0 - 1e-12) return 20.0;
    double v = std::log(t / (1.0 - t));
    return std::max(-20.0, std::min(20.0, v));
}

extern "C" {

HaloYue2Engine* halo_yue2_create(const char* ar_path, const char* nar_path, int max_ctx) {
    HaloStFile st_nar;
    auto* e = new HaloYue2Engine();
    if (!e->st_ar.open_file(ar_path) || !st_nar.open_file(nar_path)) {
        std::fprintf(stderr, "[yue2] failed opening %s or %s\n", ar_path, nar_path);
        halo_yue2_destroy(e);
        return nullptr;
    }
    HaloStFile& st_ar = e->st_ar;
    e->max_ctx = (max_ctx > 0) ? max_ctx : 8192;
    {
        float h_inv_freq[64];
        for (int j = 0; j < 64; ++j) {
            h_inv_freq[j] = std::pow(kRopeBase, -2.0f * (float)j / (float)kHeadDim);
        }
        if (hipMemcpyToSymbol(HIP_SYMBOL(c_rope_inv_freq), h_inv_freq, sizeof(h_inv_freq)) != hipSuccess) {
            halo_yue2_destroy(e);
            return nullptr;
        }
    }
    if (hipStreamCreate(&e->stream) != hipSuccess || hipblasLtCreate(&e->lt) != HIPBLAS_STATUS_SUCCESS) {
        halo_yue2_destroy(e);
        return nullptr;
    }
    if (hipMalloc(&e->lt_ws, e->lt_ws_bytes) != hipSuccess ||
        hipMalloc(&e->d_dequant, (size_t)kGateUpDim * kHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_logits_bf16, (size_t)kVocab * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_logits, (size_t)kVocab * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_gqa_part_o, (size_t)kQHeads * kGqaSplits * kHeadDim * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_gqa_part_m, (size_t)kQHeads * kGqaSplits * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_gqa_part_l, (size_t)kQHeads * kGqaSplits * sizeof(float)) != hipSuccess ||
        hipMalloc(&e->d_tok_id, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&e->d_pos, sizeof(int32_t)) != hipSuccess ||
        hipMalloc(&e->d_t_sin, kTimeFreq * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_t_h, kHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->d_t_emb, kHidden * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->k_cache, (size_t)kLayers * e->max_ctx * kKVDim * sizeof(hip_bfloat16)) != hipSuccess ||
        hipMalloc(&e->v_cache, (size_t)kLayers * e->max_ctx * kKVDim * sizeof(hip_bfloat16)) != hipSuccess) {
        halo_yue2_destroy(e);
        return nullptr;
    }

    // Load AR weights (demand-page embed_tokens via mmap — saves ~608 MiB GPU GTT!)
    const auto* emb_meta = st_ar.find("model.embed_tokens.weight");
    const size_t emb_bytes = (size_t)kVocab * kHidden * sizeof(hip_bfloat16);
    if (!emb_meta || emb_meta->off1 - emb_meta->off0 != emb_bytes) {
        std::fprintf(stderr, "[yue2] missing or wrong-size model.embed_tokens.weight\n");
        halo_yue2_destroy(e);
        return nullptr;
    }
    e->embed_mmap = reinterpret_cast<const hip_bfloat16*>(st_ar.data_base + emb_meta->off0);
    madvise(st_ar.mapped, st_ar.file_sz, MADV_RANDOM);
    if (load_raw_gpu(st_ar, "model.norm.weight", (void**)&e->final_norm) != 0 ||
        load_qlinear(st_ar, "lm_head", e->lm_head, kVocab, kHidden) != 0) {
        halo_yue2_destroy(e);
        return nullptr;
    }
    for (int l = 0; l < kLayers; ++l) {
        std::string p = "model.layers." + std::to_string(l);
        auto& L = e->ar_layers[l];
        if (load_raw_gpu(st_ar, p + ".input_layernorm.weight", (void**)&L.in_norm) != 0 ||
            load_qlinear(st_ar, p + ".self_attn.qkv_proj", L.qkv, kQKVDim, kHidden) != 0 ||
            load_raw_gpu(st_ar, p + ".self_attn.q_norm.weight", (void**)&L.q_norm) != 0 ||
            load_raw_gpu(st_ar, p + ".self_attn.k_norm.weight", (void**)&L.k_norm) != 0 ||
            load_qlinear(st_ar, p + ".self_attn.o_proj", L.o_proj, kHidden, kQDim) != 0 ||
            load_raw_gpu(st_ar, p + ".post_attention_layernorm.weight", (void**)&L.post_norm) != 0 ||
            load_qlinear(st_ar, p + ".mlp.gate_up_proj", L.gate_up, kGateUpDim, kHidden) != 0 ||
            load_qlinear(st_ar, p + ".mlp.down_proj", L.down_proj, kHidden, kFfn) != 0) {
            halo_yue2_destroy(e);
            return nullptr;
        }
    }

    // Load NAR weights
    if (load_raw_gpu(st_nar, "vae2llm.weight", (void**)&e->vae2llm_w) != 0 ||
        load_raw_gpu(st_nar, "vae2llm.bias", (void**)&e->vae2llm_b) != 0 ||
        load_raw_gpu(st_nar, "llm2vae.weight", (void**)&e->llm2vae_w) != 0 ||
        load_raw_gpu(st_nar, "llm2vae.bias", (void**)&e->llm2vae_b) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.0.weight", (void**)&e->time_w0) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.0.bias", (void**)&e->time_b0) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.2.weight", (void**)&e->time_w2) != 0 ||
        load_raw_gpu(st_nar, "time_embedder.mlp.2.bias", (void**)&e->time_b2) != 0 ||
        load_raw_gpu(st_nar, "latent_pos_embed.pe", (void**)&e->latent_pe) != 0) {
        halo_yue2_destroy(e);
        return nullptr;
    }
    for (int l = 0; l < kLayers; ++l) {
        std::string p = "model.layers." + std::to_string(l);
        auto& L = e->nar_layers[l];
        if (load_raw_gpu(st_nar, p + ".nar_input_layernorm.weight", (void**)&L.in_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.qkv_proj.weight", (void**)&L.qkv) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.q_norm.weight", (void**)&L.q_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.k_norm.weight", (void**)&L.k_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_self_attn.o_proj.weight", (void**)&L.o_proj) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_pre_mlp_layernorm.weight", (void**)&L.pre_mlp_norm) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_mlp.gate_up_proj.weight", (void**)&L.gate_up) != 0 ||
            load_raw_gpu(st_nar, p + ".nar_mlp.down_proj.weight", (void**)&L.down_proj) != 0) {
            halo_yue2_destroy(e);
            return nullptr;
        }
    }
    return e;
}

void halo_yue2_destroy(HaloYue2Engine* e) {
    if (!e) return;
    e->invalidate_graph();
    if (e->final_norm) (void)hipFree(e->final_norm);
    free_qlinear(e->lm_head);
    for (int l = 0; l < kLayers; ++l) {
        auto& A = e->ar_layers[l];
        if (A.in_norm) (void)hipFree(A.in_norm);
        free_qlinear(A.qkv);
        if (A.q_norm) (void)hipFree(A.q_norm);
        if (A.k_norm) (void)hipFree(A.k_norm);
        free_qlinear(A.o_proj);
        if (A.post_norm) (void)hipFree(A.post_norm);
        free_qlinear(A.gate_up);
        free_qlinear(A.down_proj);

        auto& N = e->nar_layers[l];
        if (N.in_norm) (void)hipFree(N.in_norm);
        if (N.qkv) (void)hipFree(N.qkv);
        if (N.q_norm) (void)hipFree(N.q_norm);
        if (N.k_norm) (void)hipFree(N.k_norm);
        if (N.o_proj) (void)hipFree(N.o_proj);
        if (N.pre_mlp_norm) (void)hipFree(N.pre_mlp_norm);
        if (N.gate_up) (void)hipFree(N.gate_up);
        if (N.down_proj) (void)hipFree(N.down_proj);
    }
    auto f = [](void* p) { if (p) (void)hipFree(p); };
    f(e->vae2llm_w); f(e->vae2llm_b); f(e->llm2vae_w); f(e->llm2vae_b);
    f(e->time_w0); f(e->time_b0); f(e->time_w2); f(e->time_b2); f(e->latent_pe);
    f(e->k_cache); f(e->v_cache); f(e->d_dequant);
    f(e->d_h); f(e->d_norm); f(e->d_qkv); f(e->d_q); f(e->d_k); f(e->d_v);
    f(e->d_attn); f(e->d_gate_up); f(e->d_mlp);
    f(e->d_logits_bf16); f(e->d_logits); f(e->d_gqa_part_o); f(e->d_gqa_part_m); f(e->d_gqa_part_l); f(e->d_tok_id); f(e->d_pos); f(e->d_ids_buf);
    f(e->d_t_sin); f(e->d_t_h); f(e->d_t_emb);
    f(e->d_x_nar); f(e->d_vel_bf16); f(e->d_state); f(e->d_mid); f(e->d_vel);
    for (int i = 0; i < 3; ++i) f(e->d_ab_hist[i]);
    for (auto& kv : e->gemm_cache) {
        if (kv.second.layC) (void)hipblasLtMatrixLayoutDestroy(kv.second.layC);
        if (kv.second.layB) (void)hipblasLtMatrixLayoutDestroy(kv.second.layB);
        if (kv.second.layA) (void)hipblasLtMatrixLayoutDestroy(kv.second.layA);
        if (kv.second.desc) (void)hipblasLtMatmulDescDestroy(kv.second.desc);
    }
    e->gemm_cache.clear();
    f(e->lt_ws);
    if (e->lt) (void)hipblasLtDestroy(e->lt);
    if (e->stream) (void)hipStreamDestroy(e->stream);
    delete e;
}

int halo_yue2_reset(HaloYue2Engine* e) {
    if (!e) return -1;
    return 0;
}

int halo_yue2_set_vocab_range(HaloYue2Engine* e, int start, int count) {
    if (!e || start < 0 || count <= 0 || start + count > kVocab) return -1;
    e->vocab_start = start;
    e->vocab_count = count;
    return 0;
}

int halo_yue2_prefill(HaloYue2Engine* e, const int32_t* token_ids, int length) {
    if (!e || !token_ids) return -1;
    return e->ar_prefill_internal(token_ids, length, true);
}

int halo_yue2_decode_step(HaloYue2Engine* e, int32_t token_id, int position) {
    if (!e || position < 0 || position >= e->max_ctx) return -1;
    if (!e->dec_exec || e->graph_vocab_start != e->vocab_start || e->graph_vocab_count != e->vocab_count) {
        if (e->capture_decode_graph() != 0) return -1;
    }
    int tid = (token_id >= 0 && token_id < kVocab) ? token_id : 0;
    Y2_HIP_CHECK(hipMemcpyAsync(e->d_h, e->embed_mmap + (size_t)tid * kHidden,
                                (size_t)kHidden * sizeof(hip_bfloat16), hipMemcpyHostToDevice, e->stream));
    Y2_HIP_CHECK(hipMemcpyAsync(e->d_pos, &position, sizeof(int32_t), hipMemcpyHostToDevice, e->stream));
    Y2_HIP_CHECK(hipGraphLaunch(e->dec_exec, e->stream));
    return 0;
}

int halo_yue2_copy_logits(HaloYue2Engine* e, float* host_logits, int capacity) {
    if (!e || !host_logits || capacity < e->vocab_count) return -1;
    Y2_HIP_CHECK(hipMemcpyAsync(host_logits, e->d_logits, (size_t)e->vocab_count * sizeof(float), hipMemcpyDeviceToHost, e->stream));
    Y2_HIP_CHECK(hipStreamSynchronize(e->stream));
    return 0;
}

int halo_yue2_nar_synthesize(HaloYue2Engine* e,
                             const int32_t* ar_tokens, int ar_length,
                             const float* noise, int frames, int steps,
                             int nar_cond_end, float* latents) {
    if (!e || ar_length <= 0 || !noise || frames <= 0 || !latents) return -1;
    const bool use_ab3 = (steps < 0);
    const int n_steps = (steps == 0) ? 16 : (use_ab3 ? -steps : steps);
    const int N_nar = frames + 2;
    if (ar_length + N_nar > 24576 || ar_length > e->max_ctx) return -1;
    if (e->ensure_seq((size_t)std::max(ar_length, N_nar)) != 0) return -1;
    if (e->ensure_nar((size_t)frames) != 0) return -1;

    // Step 1: Populate k_cache/v_cache [0..ar_length) unless caller passed ar_tokens == NULL
    // to reuse the live AR KV cache already populated during single-chunk AR decode.
    if (ar_tokens != nullptr) {
        if (e->ar_prefill_internal(ar_tokens, ar_length, false) != 0) return -1;
        // Note: ar_prefill_internal may have resized seq buffers; make sure d_h etc. cover N_nar too!
        if (e->ensure_seq((size_t)std::max(ar_length, N_nar)) != 0) return -1;
    }
    int visible_ar = (nar_cond_end > 0 && nar_cond_end < ar_length) ? nar_cond_end : ar_length;

    // Step 2: Upload initial noise -> d_state
    const size_t n_lat = (size_t)frames * kLatentDim;
    Y2_HIP_CHECK(hipMemcpyAsync(e->d_state, noise, n_lat * sizeof(float), hipMemcpyHostToDevice, e->stream));

    // Step 3: ODE solver (Midpoint when steps > 0, AB3 multistep when steps < 0)
    const double dt = 1.0 / (double)n_steps;
    const int blk = 256;
    const int grd = (int)((n_lat + blk - 1) / blk);
    if (!use_ab3) {
        for (int s = 0; s < n_steps; ++s) {
            double t = 1.0 - (double)s * dt;
            float raw = (float)clamped_logit(t);
            if (e->nar_velocity_eval(e->d_state, raw, ar_length, visible_ar, frames, e->d_vel) != 0) return -1;
            hipLaunchKernelGGL(y2_axpy_f32_kernel, dim3(grd), dim3(blk), 0, e->stream,
                               e->d_state, e->d_vel, e->d_mid, (float)(-0.5 * dt), n_lat);
            float raw_mid = (float)clamped_logit(t - 0.5 * dt);
            if (e->nar_velocity_eval(e->d_mid, raw_mid, ar_length, visible_ar, frames, e->d_vel) != 0) return -1;
            hipLaunchKernelGGL(y2_axpy_f32_kernel, dim3(grd), dim3(blk), 0, e->stream,
                               e->d_state, e->d_vel, e->d_state, (float)(-dt), n_lat);
        }
    } else {
        std::vector<double> hist_nodes;
        int ring[3] = {0, 1, 2};
        int hist_count = 0;
        for (int s = 0; s < n_steps; ++s) {
            double t = 1.0 - (double)s * dt;
            double t_next = 1.0 - (double)(s + 1) * dt;
            int slot = ring[2];
            ring[2] = ring[1];
            ring[1] = ring[0];
            ring[0] = slot;
            float raw = (float)clamped_logit(t);
            if (e->nar_velocity_eval(e->d_state, raw, ar_length, visible_ar, frames, e->d_ab_hist[slot]) != 0) return -1;
            hist_nodes.insert(hist_nodes.begin(), t);
            if (hist_nodes.size() > 3) hist_nodes.resize(3);
            if (hist_count < 3) ++hist_count;

            if (s == 0) {
                hipLaunchKernelGGL(y2_axpy_f32_kernel, dim3(grd), dim3(blk), 0, e->stream,
                                   e->d_state, e->d_ab_hist[ring[0]], e->d_mid, (float)(-0.5 * dt), n_lat);
                float raw_mid = (float)clamped_logit(t - 0.5 * dt);
                if (e->nar_velocity_eval(e->d_mid, raw_mid, ar_length, visible_ar, frames, e->d_vel) != 0) return -1;
                hipLaunchKernelGGL(y2_axpy_f32_kernel, dim3(grd), dim3(blk), 0, e->stream,
                                   e->d_state, e->d_vel, e->d_state, (float)(-dt), n_lat);
            } else {
                auto w = y2_ab_weights(hist_nodes, t, t_next);
                const float* h0 = e->d_ab_hist[ring[0]];
                const float* h1 = (hist_count >= 2) ? e->d_ab_hist[ring[1]] : nullptr;
                const float* h2 = (hist_count >= 3) ? e->d_ab_hist[ring[2]] : nullptr;
                float w0 = w[0];
                float w1 = (w.size() >= 2) ? w[1] : 0.0f;
                float w2 = (w.size() >= 3) ? w[2] : 0.0f;
                hipLaunchKernelGGL(y2_ab_step_f32_kernel, dim3(grd), dim3(blk), 0, e->stream,
                                   e->d_state, h0, h1, h2, w0, w1, w2, (float)(-dt), n_lat);
            }
        }
    }

    Y2_HIP_CHECK(hipMemcpyAsync(latents, e->d_state, n_lat * sizeof(float), hipMemcpyDeviceToHost, e->stream));
    Y2_HIP_CHECK(hipStreamSynchronize(e->stream));
    return 0;
}

const char* halo_yue2_last_error(const HaloYue2Engine* e) {
    return (e && !e->last_err.empty()) ? e->last_err.c_str() : "";
}

} // extern "C"
