// Stable Audio 3 Small-SFX diffusion transformer for Strix Halo (gfx1151).
//
// Architecture (from the GGUF/sa3.cpp reference, non-differential "small" variant):
//   x_in [T,256] -> x + pre_conv(x) -> proj_in -> [64 memory tokens ; T tokens]  (S = 64 + T, dim 1024)
//   20 x block:  adaLN-zero self-attn (16 heads x 64, per-head RMS qk-norm, partial NeoX RoPE on 32 dims)
//                -> cross-attn to 257 T5Gemma/seconds tokens (qk-norm, no RoPE, ungated)
//                -> + per-block local-conditioning vector (constant for text-to-audio) on the T real tokens
//                -> adaLN-zero SwiGLU FF (1024 -> 2x4096 -> 1024), gates sigmoid(1 - g)
//   tail: drop memory tokens, proj_out, + post_conv; returns the rectified-flow velocity.
//
// Precision: F16 weights and F16 GEMM inputs (hipBLASLt WMMA, F32 accumulate and F32 output); F32 residual stream,
// norms, softmax and conditioning. No MIOpen, no PyTorch, no ggml.
#include "halo_sfx.h"
#include "safetensors_io.h"
#include "sfx_common.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kDepth = 20;
constexpr int kDim = 1024;
constexpr int kHeads = 16;
constexpr int kHd = 64;
constexpr int kMem = 64;
constexpr int kIo = HALO_SFX_IO;
constexpr int kCondDim = HALO_SFX_COND_DIM;
constexpr int kTimeDim = HALO_SFX_TIME_DIM;
constexpr int kCtx = HALO_SFX_CTX_TOKENS;
constexpr int kFfInner = 4096;
constexpr int kMod = 6 * kDim;  // adaLN: scale/shift/gate for attn and ff
constexpr int kMaxS = kMem + HALO_SFX_MAX_FRAMES;
constexpr float kNormEps = 1.0e-5f;
constexpr float kQkEps = 1.0e-6f;
constexpr float kRopeBase = 10000.0f;
constexpr float kAttnScale = 0.125f;  // 1/sqrt(64)

// ---------------------------------------------------------------------------------------------
// Device helpers and kernels
// ---------------------------------------------------------------------------------------------
__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// y[N] = W[N,K](F16) * silu?(x[K]) + bias ; one wave per output row
__global__ void __launch_bounds__(256) gemv_f16_kernel(const __half* __restrict__ W, const float* __restrict__ x,
                                                        const float* __restrict__ bias, float* __restrict__ y,
                                                        int N, int K, int silu_in) {
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + wave;
    if (row >= N) return;
    const __half* wr = W + static_cast<size_t>(row) * K;
    float acc = 0.0f;
    for (int k = lane * 2; k < K; k += 64) {
        const float2 w = __half22float2(*reinterpret_cast<const __half2*>(wr + k));
        float x0 = x[k], x1 = x[k + 1];
        if (silu_in) { x0 = silu_f(x0); x1 = silu_f(x1); }
        acc += w.x * x0 + w.y * x1;
    }
    acc = wave_sum(acc);
    if (lane == 0) y[row] = acc + (bias != nullptr ? bias[row] : 0.0f);
}

__global__ void cast_f32_f16_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i]);
}

__global__ void silu_cast_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(silu_f(in[i]));
}

__global__ void add_f32_kernel(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a[i] + b[i];
}

__global__ void add_cast_kernel(const float* __restrict__ a, const float* __restrict__ b, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(a[i] + b[i]);
}

// mods[l][i] = ssg[l][i] + gcond[i]
__global__ void mods_kernel(const float* __restrict__ ssg, const float* __restrict__ gcond, float* __restrict__ mods) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < kDepth * kMod) mods[i] = ssg[i] + gcond[i % kMod];
}

// out[row] = F16( rmsnorm(x[row]) * gamma [* (1 + sc) + sh] ); one block of 256 threads per 1024-wide row
__global__ void __launch_bounds__(256) rms_mod_kernel(const float* __restrict__ x, const float* __restrict__ gamma,
                                                       const float* __restrict__ sc, const float* __restrict__ sh,
                                                       __half* __restrict__ out, float eps) {
    __shared__ float red[8];
    const int row = blockIdx.x, c = threadIdx.x * 4;
    const float4 v = *reinterpret_cast<const float4*>(x + static_cast<size_t>(row) * kDim + c);
    float ss = wave_sum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float inv = rsqrtf(tot / static_cast<float>(kDim) + eps);
    const float o[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float y = o[k] * inv * gamma[c + k];
        if (sc != nullptr) y = y * (sc[c + k] + 1.0f) + sh[c + k];
        out[static_cast<size_t>(row) * kDim + c + k] = __float2half(y);
    }
}

// x += (tmp [+ bias]) * sigmoid(1 - gate) [+ local on token rows >= mem_rows]
__global__ void resid_kernel(float* __restrict__ x, const float* __restrict__ tmp, const float* __restrict__ bias,
                             const float* __restrict__ gate, const float* __restrict__ local, int rows, int mem_rows) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(rows) * kDim) return;
    const int col = static_cast<int>(idx & (kDim - 1)), row = static_cast<int>(idx >> 10);
    float t = tmp[idx];
    if (bias != nullptr) t += bias[col];
    if (gate != nullptr) t *= 1.0f / (1.0f + expf(gate[col] - 1.0f));
    float r = x[idx] + t;
    if (local != nullptr && row >= mem_rows) r += local[col];
    x[idx] = r;
}

// Per-(row, head) qk-norm (+ partial NeoX RoPE on 32 dims). Waves: 0 = q, 1 = k, 2 = v (copy). Null outputs skip.
__global__ void __launch_bounds__(96) qk_prep_kernel(const float* __restrict__ in, int in_stride, int q_off, int k_off,
                                                      int v_off, float* __restrict__ Q, float* __restrict__ K,
                                                      float* __restrict__ V, const float* __restrict__ qg,
                                                      const float* __restrict__ kg, int rope) {
    const int row = blockIdx.x, h = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    float* outp = (w == 0) ? Q : (w == 1) ? K : V;
    if (outp == nullptr) return;
    const int off = (w == 0) ? q_off : (w == 1) ? k_off : v_off;
    const float* src = in + static_cast<size_t>(row) * in_stride + off + h * kHd;
    float a = src[l], b = src[l + 32];
    if (w != 2) {
        const float* g = (w == 0) ? qg : kg;
        const float inv = rsqrtf(wave_sum(a * a + b * b) / static_cast<float>(kHd) + kQkEps);
        a = a * inv * g[l];
        b = b * inv * g[l + 32];
        if (rope != 0) {
            const int i = l & 15;
            float s, c;
            sincosf(static_cast<float>(row) * powf(kRopeBase, -static_cast<float>(i) / 16.0f), &s, &c);
            const float pa = __shfl_xor(a, 16);
            a = (l < 16) ? (a * c - pa * s) : (pa * s + a * c);
        }
    }
    float* dst = outp + static_cast<size_t>(row) * kDim + h * kHd;
    dst[l] = a;
    dst[l + 32] = b;
}

// Online-softmax attention. One wave per (32 queries, head): each lane owns a query row.
// Q [Sq][1024], K/V [Nk][1024] F32 (head h at columns h*64..), out F16 [Sq][1024].
__global__ void __launch_bounds__(32) attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                                   const float* __restrict__ V, __half* __restrict__ out, int Sq,
                                                   int Nk, float scale) {
    __shared__ float ks[32 * 65];
    __shared__ float vs[32 * 65];
    const int h = blockIdx.y, t = threadIdx.x;
    const int q = blockIdx.x * 32 + t;
    const bool valid = q < Sq;
    float qr[kHd], o[kHd];
    if (valid) {
        const float4* qp = reinterpret_cast<const float4*>(Q + static_cast<size_t>(q) * kDim + h * kHd);
#pragma unroll
        for (int d = 0; d < kHd / 4; ++d) {
            const float4 v = qp[d];
            qr[4 * d] = v.x * scale; qr[4 * d + 1] = v.y * scale; qr[4 * d + 2] = v.z * scale; qr[4 * d + 3] = v.w * scale;
        }
    } else {
#pragma unroll
        for (int d = 0; d < kHd; ++d) qr[d] = 0.0f;
    }
#pragma unroll
    for (int d = 0; d < kHd; ++d) o[d] = 0.0f;
    float m = -INFINITY, l = 0.0f;
    for (int kb = 0; kb < Nk; kb += 32) {
        const int kk = kb + t;
        if (kk < Nk) {
            const float4* kp = reinterpret_cast<const float4*>(K + static_cast<size_t>(kk) * kDim + h * kHd);
            const float4* vp = reinterpret_cast<const float4*>(V + static_cast<size_t>(kk) * kDim + h * kHd);
#pragma unroll
            for (int d = 0; d < kHd / 4; ++d) {
                const float4 a = kp[d], b = vp[d];
                float* kd = ks + t * 65 + 4 * d;
                float* vd = vs + t * 65 + 4 * d;
                kd[0] = a.x; kd[1] = a.y; kd[2] = a.z; kd[3] = a.w;
                vd[0] = b.x; vd[1] = b.y; vd[2] = b.z; vd[3] = b.w;
            }
        }
        __syncthreads();
        if (valid) {
            const int n = min(32, Nk - kb);
            float s[32];
            float mt = -INFINITY;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                float acc = 0.0f;
                if (j < n) {
#pragma unroll
                    for (int d = 0; d < kHd; ++d) acc += qr[d] * ks[j * 65 + d];
                    mt = fmaxf(mt, acc);
                    s[j] = acc;
                } else {
                    s[j] = -INFINITY;
                }
            }
            const float mn = fmaxf(m, mt);
            const float corr = expf(m - mn);
            l *= corr;
#pragma unroll
            for (int d = 0; d < kHd; ++d) o[d] *= corr;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (j < n) {
                    const float p = expf(s[j] - mn);
                    l += p;
#pragma unroll
                    for (int d = 0; d < kHd; ++d) o[d] += p * vs[j * 65 + d];
                }
            }
            m = mn;
        }
        __syncthreads();
    }
    if (valid) {
        const float inv = 1.0f / l;
        __half* dst = out + static_cast<size_t>(q) * kDim + h * kHd;
#pragma unroll
        for (int d = 0; d < kHd; ++d) dst[d] = __float2half(o[d] * inv);
    }
}

// act[row][c] = (f[row][c] + b[c]) * silu(f[row][4096 + c] + b[4096 + c])  -> F16
__global__ void swiglu_kernel(const float* __restrict__ f, const float* __restrict__ b, __half* __restrict__ out, int rows) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(rows) * kFfInner) return;
    const int c = static_cast<int>(idx % kFfInner);
    const size_t row = idx / kFfInner;
    const float val = f[row * 2 * kFfInner + c] + b[c];
    const float glu = f[row * 2 * kFfInner + kFfInner + c] + b[kFfInner + c];
    out[idx] = __float2half(val * silu_f(glu));
}

using sfxc::Gemm;

// ---------------------------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------------------------
struct Layer {
    const __half *qkv = nullptr, *self_out = nullptr, *cross_q = nullptr, *cross_kv = nullptr, *cross_out = nullptr,
                 *ff_proj = nullptr, *ff_out = nullptr;
    const float *pre_norm = nullptr, *cross_norm = nullptr, *ff_norm = nullptr, *q_norm = nullptr, *k_norm = nullptr,
                *cq_norm = nullptr, *ck_norm = nullptr, *ff_proj_b = nullptr, *ff_out_b = nullptr, *local_add = nullptr;
    float* kc = nullptr;  // [257][1024] cross keys (normed), set per request
    float* vc = nullptr;  // [257][1024] cross values
};

float f16_to_f32_host(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = (m == 0) ? INFINITY : NAN;
    else v = std::ldexp(static_cast<float>(m + 1024), static_cast<int>(e) - 25);
    return s ? -v : v;
}

}  // namespace

struct HaloSfxDit {
    HaloStFile st;
    std::vector<void*> owned;
    hipStream_t stream = nullptr;
    Gemm gemm;
    Layer L[kDepth];
    // global weights
    const __half *te0 = nullptr, *te2 = nullptr, *ge0 = nullptr, *ge2 = nullptr, *gce0 = nullptr, *gce2 = nullptr,
                 *ce0 = nullptr, *ce2 = nullptr, *pre_conv = nullptr, *proj_in = nullptr, *proj_out = nullptr,
                 *post_conv = nullptr;
    const float *te0_b = nullptr, *te2_b = nullptr, *gce0_b = nullptr, *gce2_b = nullptr, *mem_tokens = nullptr;
    float* ssg = nullptr;  // [20][6144]
    // activations
    float *x = nullptr, *tmp = nullptr, *qkv = nullptr, *Q = nullptr, *K = nullptr, *V = nullptr, *ff = nullptr;
    __half *h16 = nullptr, *attn16 = nullptr, *ffact16 = nullptr;
    // conditioning / io
    float *d_xin = nullptr, *d_tfeat = nullptr, *d_cross = nullptr, *d_glob = nullptr, *d_gbase = nullptr, *d_g = nullptr,
          *d_te_h = nullptr, *d_te = nullptr, *d_gh = nullptr, *d_gcond = nullptr, *d_mods = nullptr, *d_vel = nullptr,
          *d_t32 = nullptr, *d_p32 = nullptr, *ctx32 = nullptr;
    __half *d_cross16 = nullptr, *d_ctx16 = nullptr, *d_xin16 = nullptr, *d_t16 = nullptr;
    bool have_context = false;
    std::unordered_map<int, hipGraphExec_t> graphs;   // one captured evaluation per frame count
    bool graph_ok = std::getenv("SFX_NOGRAPH") == nullptr;
    // SFX_PROFILE=1: per-stage GPU time from hipEvents recorded between launch groups (no host syncs inside an eval).
    bool prof_on = std::getenv("SFX_PROFILE") != nullptr;
    static constexpr int kProfMax = 700;
    hipEvent_t prof_ev[kProfMax];
    int prof_cat[kProfMax];
    int prof_n = 0;
    double prof_ms[12] = {0};
    long prof_evals = 0;
    void prof_begin() {
        if (!prof_on) return;
        if (prof_ev[0] == nullptr) for (int i = 0; i < kProfMax; ++i) hipEventCreate(&prof_ev[i]);
        prof_n = 0;
        hipEventRecord(prof_ev[prof_n], stream);
        prof_cat[prof_n++] = -1;
    }
    void lap(int cat) {
        if (!prof_on || prof_n >= kProfMax) return;
        hipEventRecord(prof_ev[prof_n], stream);
        prof_cat[prof_n++] = cat;
    }
    void prof_end() {
        if (!prof_on || prof_n < 2) return;
        hipEventSynchronize(prof_ev[prof_n - 1]);
        for (int i = 1; i < prof_n; ++i) {
            float ms = 0.0f;
            hipEventElapsedTime(&ms, prof_ev[i - 1], prof_ev[i]);
            prof_ms[prof_cat[i]] += ms;
        }
        prof_evals++;
    }

    template <typename T>
    T* dalloc(size_t n) {
        void* p = nullptr;
        HALO_HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
        owned.push_back(p);
        return static_cast<T*>(p);
    }
    ~HaloSfxDit() {
        for (auto& kv : graphs) if (kv.second != nullptr) hipGraphExecDestroy(kv.second);
        gemm.destroy();
        if (stream != nullptr) hipStreamDestroy(stream);
        for (void* p : owned) hipFree(p);
    }
};

namespace {

bool check(const HaloSfxDit& e, const std::string& name, const char* dtype, std::initializer_list<int64_t> shape) {
    const HaloStTensorMeta* m = e.st.find(name);
    if (m == nullptr) { std::fprintf(stderr, "sfx dit: missing tensor %s\n", name.c_str()); return false; }
    if (m->dtype != dtype || m->shape != std::vector<int64_t>(shape)) {
        std::fprintf(stderr, "sfx dit: tensor %s has dtype %s / shape mismatch (want %s)\n", name.c_str(), m->dtype.c_str(), dtype);
        return false;
    }
    return true;
}

const __half* w16(HaloSfxDit& e, const std::string& n, int64_t r, int64_t c, bool& ok) {
    if (!ok || !check(e, n, "F16", {r, c})) { ok = false; return nullptr; }
    return e.st.upload<__half>(e.owned, n);
}
const float* v32(HaloSfxDit& e, const std::string& n, int64_t len, bool& ok) {
    if (!ok || !check(e, n, "F32", {len})) { ok = false; return nullptr; }
    return e.st.upload<float>(e.owned, n);
}

inline unsigned blocks(size_t n, unsigned t = 256) { return static_cast<unsigned>((n + t - 1) / t); }

void gemv(HaloSfxDit* e, const __half* W, const float* x, const float* bias, float* y, int N, int K, bool silu_in) {
    gemv_f16_kernel<<<(N + 7) / 8, 256, 0, e->stream>>>(W, x, bias, y, N, K, silu_in ? 1 : 0);
}

// Records one full DiT evaluation on e->stream (inputs d_xin / d_tfeat already uploaded). No allocations, no syncs
// (unless SFX_PROFILE), so it can be captured into a HIP graph.
void enqueue_eval(HaloSfxDit* e, int T) {
    hipStream_t s = e->stream;
    const int S = kMem + T;
    const size_t nxin = static_cast<size_t>(T) * kIo, ntok = static_cast<size_t>(T) * kDim;
    e->prof_begin();
    // conditioning: gcond = gce(global_embed(seconds) + time_embed(t))
    gemv(e, e->te0, e->d_tfeat, e->te0_b, e->d_te_h, kDim, kTimeDim, false);
    gemv(e, e->te2, e->d_te_h, e->te2_b, e->d_te, kDim, kDim, true);
    add_f32_kernel<<<blocks(kDim), 256, 0, s>>>(e->d_gbase, e->d_te, e->d_g, kDim);
    gemv(e, e->gce0, e->d_g, e->gce0_b, e->d_gh, kDim, kDim, false);
    gemv(e, e->gce2, e->d_gh, e->gce2_b, e->d_gcond, kMod, kDim, true);
    mods_kernel<<<blocks(static_cast<size_t>(kDepth) * kMod), 256, 0, s>>>(e->ssg, e->d_gcond, e->d_mods);

    // head: x = proj_in(x + pre_conv(x)), prepend memory tokens
    cast_f32_f16_kernel<<<blocks(nxin), 256, 0, s>>>(e->d_xin, e->d_xin16, nxin);
    e->gemm.run(e->d_xin16, e->pre_conv, e->tmp, T, kIo, kIo, s);
    add_cast_kernel<<<blocks(nxin), 256, 0, s>>>(e->tmp, e->d_xin, e->d_xin16, nxin);
    e->gemm.run(e->d_xin16, e->proj_in, e->x + static_cast<size_t>(kMem) * kDim, T, kDim, kIo, s);
    HALO_HIP_CHECK(hipMemcpyAsync(e->x, e->mem_tokens, static_cast<size_t>(kMem) * kDim * sizeof(float), hipMemcpyDeviceToDevice, s));

    const unsigned rb = blocks(static_cast<size_t>(S) * kDim);
    const dim3 qk_grid(static_cast<unsigned>(S), kHeads), at_grid((S + 31) / 32, kHeads);
    // prof categories: 0 head/cond, 1 GEMM (all), 2 self-attn kernel, 3 cross-attn kernel, 4 elementwise/norm/prep, 5 tail
    e->lap(0);
    for (int l = 0; l < kDepth; ++l) {
        const Layer& L = e->L[l];
        const float* mod = e->d_mods + static_cast<size_t>(l) * kMod;
        // self-attention
        rms_mod_kernel<<<S, 256, 0, s>>>(e->x, L.pre_norm, mod, mod + kDim, e->h16, kNormEps); e->lap(9);
        e->gemm.run(e->h16, L.qkv, e->qkv, S, 3 * kDim, kDim, s); e->lap(1);
        qk_prep_kernel<<<qk_grid, 96, 0, s>>>(e->qkv, 3 * kDim, 0, kDim, 2 * kDim, e->Q, e->K, e->V, L.q_norm, L.k_norm, 1); e->lap(9);
        attn_kernel<<<at_grid, 32, 0, s>>>(e->Q, e->K, e->V, e->attn16, S, S, kAttnScale); e->lap(7);
        e->gemm.run(e->attn16, L.self_out, e->tmp, S, kDim, kDim, s); e->lap(2);
        resid_kernel<<<rb, 256, 0, s>>>(e->x, e->tmp, nullptr, mod + 2 * kDim, nullptr, S, kMem); e->lap(9);
        // cross-attention (+ constant local conditioning on the real tokens)
        rms_mod_kernel<<<S, 256, 0, s>>>(e->x, L.cross_norm, nullptr, nullptr, e->h16, kNormEps); e->lap(9);
        e->gemm.run(e->h16, L.cross_q, e->tmp, S, kDim, kDim, s); e->lap(3);
        qk_prep_kernel<<<qk_grid, 96, 0, s>>>(e->tmp, kDim, 0, 0, 0, e->Q, nullptr, nullptr, L.cq_norm, nullptr, 0); e->lap(9);
        attn_kernel<<<at_grid, 32, 0, s>>>(e->Q, L.kc, L.vc, e->attn16, S, kCtx, kAttnScale); e->lap(8);
        e->gemm.run(e->attn16, L.cross_out, e->tmp, S, kDim, kDim, s); e->lap(4);
        resid_kernel<<<rb, 256, 0, s>>>(e->x, e->tmp, nullptr, nullptr, L.local_add, S, kMem); e->lap(9);
        // feed-forward
        rms_mod_kernel<<<S, 256, 0, s>>>(e->x, L.ff_norm, mod + 3 * kDim, mod + 4 * kDim, e->h16, kNormEps); e->lap(9);
        e->gemm.run(e->h16, L.ff_proj, e->ff, S, 2 * kFfInner, kDim, s); e->lap(5);
        swiglu_kernel<<<blocks(static_cast<size_t>(S) * kFfInner), 256, 0, s>>>(e->ff, L.ff_proj_b, e->ffact16, S); e->lap(9);
        e->gemm.run(e->ffact16, L.ff_out, e->tmp, S, kDim, kFfInner, s); e->lap(6);
        resid_kernel<<<rb, 256, 0, s>>>(e->x, e->tmp, L.ff_out_b, mod + 5 * kDim, nullptr, S, kMem); e->lap(9);
    }

    // tail: velocity = post_conv(y) + y, y = proj_out(x[memory tokens dropped])
    cast_f32_f16_kernel<<<blocks(ntok), 256, 0, s>>>(e->x + static_cast<size_t>(kMem) * kDim, e->h16, ntok);
    e->gemm.run(e->h16, e->proj_out, e->d_t32, T, kIo, kDim, s);
    cast_f32_f16_kernel<<<blocks(nxin), 256, 0, s>>>(e->d_t32, e->d_t16, nxin);
    e->gemm.run(e->d_t16, e->post_conv, e->d_p32, T, kIo, kIo, s);
    add_f32_kernel<<<blocks(nxin), 256, 0, s>>>(e->d_p32, e->d_t32, e->d_vel, nxin);
    e->lap(5);
}

}  // namespace

extern "C" {

void halo_sfx_set_tune_cache(const char* path) { sfxc::tune_store_set_path(path); }

HaloSfxDit* halo_sfx_dit_create(const char* path) {
    // Optional host wait-mode override for A/B (SFX_SYNC=spin|yield|blocking). Default: runtime heuristic. A0-style
    // measurements showed no reliable gain from any mode (run-to-run clock noise dominates), so nothing is forced.
    if (const char* m = std::getenv("SFX_SYNC")) {
        unsigned flags = hipDeviceScheduleAuto;
        if (std::strcmp(m, "spin") == 0) flags = hipDeviceScheduleSpin;
        else if (std::strcmp(m, "yield") == 0) flags = hipDeviceScheduleYield;
        else if (std::strcmp(m, "blocking") == 0) flags = hipDeviceScheduleBlockingSync;
        (void)hipSetDeviceFlags(flags);
    }
    auto* e = new HaloSfxDit();
    if (!e->st.open_file(path)) { std::fprintf(stderr, "sfx dit: cannot open %s\n", path ? path : "(null)"); delete e; return nullptr; }
    bool ok = true;
    e->te0 = w16(*e, "dit.time_embed.0.weight", kDim, kTimeDim, ok);
    e->te0_b = v32(*e, "dit.time_embed.0.bias", kDim, ok);
    e->te2 = w16(*e, "dit.time_embed.2.weight", kDim, kDim, ok);
    e->te2_b = v32(*e, "dit.time_embed.2.bias", kDim, ok);
    e->ge0 = w16(*e, "dit.global_embed.0.weight", kDim, kCondDim, ok);
    e->ge2 = w16(*e, "dit.global_embed.2.weight", kDim, kDim, ok);
    e->gce0 = w16(*e, "dit.gce.0.weight", kDim, kDim, ok);
    e->gce0_b = v32(*e, "dit.gce.0.bias", kDim, ok);
    e->gce2 = w16(*e, "dit.gce.2.weight", kMod, kDim, ok);
    e->gce2_b = v32(*e, "dit.gce.2.bias", kMod, ok);
    e->ce0 = w16(*e, "dit.cond_embed.0.weight", kDim, kCondDim, ok);
    e->ce2 = w16(*e, "dit.cond_embed.2.weight", kDim, kDim, ok);
    e->pre_conv = w16(*e, "dit.pre_conv.weight", kIo, kIo, ok);
    e->proj_in = w16(*e, "dit.proj_in.weight", kDim, kIo, ok);
    e->proj_out = w16(*e, "dit.proj_out.weight", kIo, kDim, ok);
    e->post_conv = w16(*e, "dit.post_conv.weight", kIo, kIo, ok);
    if (ok && !check(*e, "dit.memory_tokens", "F32", {kMem, kDim})) ok = false;
    if (ok) e->mem_tokens = e->st.upload<float>(e->owned, "dit.memory_tokens");
    std::vector<float> ssg_host(static_cast<size_t>(kDepth) * kMod);
    for (int l = 0; l < kDepth && ok; ++l) {
        const std::string p = "dit." + std::to_string(l) + ".";
        Layer& L = e->L[l];
        L.qkv = w16(*e, p + "self.qkv.weight", 3 * kDim, kDim, ok);
        L.self_out = w16(*e, p + "self.out.weight", kDim, kDim, ok);
        L.cross_q = w16(*e, p + "cross.q.weight", kDim, kDim, ok);
        L.cross_kv = w16(*e, p + "cross.kv.weight", 2 * kDim, kDim, ok);
        L.cross_out = w16(*e, p + "cross.out.weight", kDim, kDim, ok);
        L.ff_proj = w16(*e, p + "ff.proj.weight", 2 * kFfInner, kDim, ok);
        L.ff_out = w16(*e, p + "ff.out.weight", kDim, kFfInner, ok);
        L.pre_norm = v32(*e, p + "pre_norm.gamma", kDim, ok);
        L.cross_norm = v32(*e, p + "cross_norm.gamma", kDim, ok);
        L.ff_norm = v32(*e, p + "ff_norm.gamma", kDim, ok);
        L.q_norm = v32(*e, p + "self.q_norm.gamma", kHd, ok);
        L.k_norm = v32(*e, p + "self.k_norm.gamma", kHd, ok);
        L.cq_norm = v32(*e, p + "cross.q_norm.gamma", kHd, ok);
        L.ck_norm = v32(*e, p + "cross.k_norm.gamma", kHd, ok);
        L.ff_proj_b = v32(*e, p + "ff.proj.bias", 2 * kFfInner, ok);
        L.ff_out_b = v32(*e, p + "ff.out.bias", kDim, ok);
        if (!ok || !check(*e, p + "ssg", "F32", {kMod}) || !check(*e, p + "local.0.bias", "F32", {kDim}) ||
            !check(*e, p + "local.2.weight", "F16", {kDim, kDim}) || !check(*e, p + "local.2.bias", "F32", {kDim})) { ok = false; break; }
        e->st.copy_host(p + "ssg", ssg_host.data() + static_cast<size_t>(l) * kMod, kMod * sizeof(float));
        // Text-to-audio feeds an all-zero local conditioning tensor, so the per-block local MLP collapses to a
        // constant vector: W2 @ silu(b1) + b2 (local.0.weight multiplies zeros). Precompute it once.
        std::vector<float> b1(kDim), b2(kDim), act(kDim), le(kDim);
        e->st.copy_host(p + "local.0.bias", b1.data(), kDim * sizeof(float));
        e->st.copy_host(p + "local.2.bias", b2.data(), kDim * sizeof(float));
        for (int i = 0; i < kDim; ++i) {
            const float s = b1[i] / (1.0f + std::exp(-b1[i]));
            act[i] = __half2float(__float2half(s));  // the reference feeds F16 activations to the F16 matmul
        }
        const HaloStTensorMeta* w2 = e->st.find(p + "local.2.weight");
        const uint16_t* w2p = reinterpret_cast<const uint16_t*>(e->st.data_base + w2->off0);
        for (int o = 0; o < kDim; ++o) {
            float acc = 0.0f;
            for (int i = 0; i < kDim; ++i) acc += f16_to_f32_host(w2p[static_cast<size_t>(o) * kDim + i]) * act[i];
            le[o] = acc + b2[o];
        }
        float* d = e->dalloc<float>(kDim);
        HALO_HIP_CHECK(hipMemcpy(d, le.data(), kDim * sizeof(float), hipMemcpyHostToDevice));
        L.local_add = d;
    }
    if (!ok) { std::fprintf(stderr, "sfx dit: weight validation failed\n"); delete e; return nullptr; }
    e->ssg = e->dalloc<float>(ssg_host.size());
    HALO_HIP_CHECK(hipMemcpy(e->ssg, ssg_host.data(), ssg_host.size() * sizeof(float), hipMemcpyHostToDevice));

    HALO_HIP_CHECK(hipStreamCreate(&e->stream));
    if (!e->gemm.init()) { std::fprintf(stderr, "sfx dit: hipBLASLt init failed\n"); delete e; return nullptr; }
    const size_t S = kMaxS;
    e->x = e->dalloc<float>(S * kDim);
    e->tmp = e->dalloc<float>(S * kDim);
    e->qkv = e->dalloc<float>(S * 3 * kDim);
    e->Q = e->dalloc<float>(S * kDim);
    e->K = e->dalloc<float>(S * kDim);
    e->V = e->dalloc<float>(S * kDim);
    e->ff = e->dalloc<float>(S * 2 * kFfInner);
    e->h16 = e->dalloc<__half>(S * kDim);
    e->attn16 = e->dalloc<__half>(S * kDim);
    e->ffact16 = e->dalloc<__half>(S * kFfInner);
    e->d_xin = e->dalloc<float>(static_cast<size_t>(HALO_SFX_MAX_FRAMES) * kIo);
    e->d_xin16 = e->dalloc<__half>(static_cast<size_t>(HALO_SFX_MAX_FRAMES) * kIo);
    e->d_t32 = e->dalloc<float>(static_cast<size_t>(HALO_SFX_MAX_FRAMES) * kIo);
    e->d_p32 = e->dalloc<float>(static_cast<size_t>(HALO_SFX_MAX_FRAMES) * kIo);
    e->d_t16 = e->dalloc<__half>(static_cast<size_t>(HALO_SFX_MAX_FRAMES) * kIo);
    e->d_vel = e->dalloc<float>(static_cast<size_t>(HALO_SFX_MAX_FRAMES) * kIo);
    e->d_tfeat = e->dalloc<float>(kTimeDim);
    e->d_cross = e->dalloc<float>(static_cast<size_t>(kCtx) * kCondDim);
    e->d_cross16 = e->dalloc<__half>(static_cast<size_t>(kCtx) * kCondDim);
    e->ctx32 = e->dalloc<float>(static_cast<size_t>(kCtx) * kDim);
    e->d_ctx16 = e->dalloc<__half>(static_cast<size_t>(kCtx) * kDim);
    e->d_glob = e->dalloc<float>(kCondDim);
    e->d_gbase = e->dalloc<float>(kDim);
    e->d_g = e->dalloc<float>(kDim);
    e->d_te_h = e->dalloc<float>(kDim);
    e->d_te = e->dalloc<float>(kDim);
    e->d_gh = e->dalloc<float>(kDim);
    e->d_gcond = e->dalloc<float>(kMod);
    e->d_mods = e->dalloc<float>(static_cast<size_t>(kDepth) * kMod);
    for (int l = 0; l < kDepth; ++l) {
        e->L[l].kc = e->dalloc<float>(static_cast<size_t>(kCtx) * kDim);
        e->L[l].vc = e->dalloc<float>(static_cast<size_t>(kCtx) * kDim);
    }
    return e;
}

void halo_sfx_dit_destroy(HaloSfxDit* e) {
    if (e != nullptr && e->prof_on) {
        static const char* names[11] = {"head/cond", "gemm qkv", "gemm self_out", "gemm cross_q", "gemm cross_out", "gemm ff_proj", "gemm ff_out", "self-attn", "cross-attn", "elementwise", "tail"};
        double tot = 0;
        for (int i = 0; i < 11; ++i) tot += e->prof_ms[i];
        const double n = e->prof_evals > 0 ? static_cast<double>(e->prof_evals) : 1.0;
        for (int i = 0; i < 11; ++i) std::fprintf(stderr, "SFX_PROFILE %-15s %8.3f ms/eval  %5.1f%%\n", names[i], e->prof_ms[i] / n, tot > 0 ? 100.0 * e->prof_ms[i] / tot : 0.0);
        std::fprintf(stderr, "SFX_PROFILE total GPU     %8.3f ms/eval over %ld evals\n", tot / n, e->prof_evals);
    }
    delete e;
}

int halo_sfx_dit_set_context(HaloSfxDit* e, const float* cross, const float* glob) {
    if (e == nullptr || cross == nullptr || glob == nullptr) return 1;
    hipStream_t s = e->stream;
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_cross, cross, static_cast<size_t>(kCtx) * kCondDim * sizeof(float), hipMemcpyHostToDevice, s));
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_glob, glob, kCondDim * sizeof(float), hipMemcpyHostToDevice, s));
    const size_t nc = static_cast<size_t>(kCtx) * kCondDim, nx = static_cast<size_t>(kCtx) * kDim;
    cast_f32_f16_kernel<<<blocks(nc), 256, 0, s>>>(e->d_cross, e->d_cross16, nc);
    // context = cond_embed MLP: Linear(768->1024) -> SiLU -> Linear(1024->1024), no bias
    e->gemm.run(e->d_cross16, e->ce0, e->ctx32, kCtx, kDim, kCondDim, s);
    silu_cast_kernel<<<blocks(nx), 256, 0, s>>>(e->ctx32, e->d_ctx16, nx);
    e->gemm.run(e->d_ctx16, e->ce2, e->ctx32, kCtx, kDim, kDim, s);
    cast_f32_f16_kernel<<<blocks(nx), 256, 0, s>>>(e->ctx32, e->d_ctx16, nx);
    // global embedding (seconds): same MLP shape on a single vector
    gemv(e, e->ge0, e->d_glob, nullptr, e->d_gh, kDim, kCondDim, false);
    gemv(e, e->ge2, e->d_gh, nullptr, e->d_gbase, kDim, kDim, true);
    // per-block cross K/V from the context (step independent)
    for (int l = 0; l < kDepth; ++l) {
        Layer& L = e->L[l];
        e->gemm.run(e->d_ctx16, L.cross_kv, e->ff, kCtx, 2 * kDim, kDim, s);
        qk_prep_kernel<<<dim3(kCtx, kHeads), 96, 0, s>>>(e->ff, 2 * kDim, 0, 0, kDim, nullptr, L.kc, L.vc, nullptr, L.ck_norm, 0);
    }
    HALO_HIP_CHECK(hipStreamSynchronize(s));
    HALO_HIP_CHECK(hipGetLastError());
    e->have_context = true;
    return 0;
}

int halo_sfx_dit_velocity(HaloSfxDit* e, const float* x_in, size_t frames, const float* t_feat, float* velocity) {
    if (e == nullptr || !e->have_context || x_in == nullptr || t_feat == nullptr || velocity == nullptr) return 1;
    if (frames < 2 || frames > HALO_SFX_MAX_FRAMES) return 2;
    hipStream_t s = e->stream;
    const int T = static_cast<int>(frames);
    const size_t nxin = frames * kIo;
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_xin, x_in, nxin * sizeof(float), hipMemcpyHostToDevice, s));
    HALO_HIP_CHECK(hipMemcpyAsync(e->d_tfeat, t_feat, kTimeDim * sizeof(float), hipMemcpyHostToDevice, s));
    auto it = e->graphs.find(T);
    if (it != e->graphs.end() && it->second != nullptr) {
        HALO_HIP_CHECK(hipGraphLaunch(it->second, s));
    } else {
        enqueue_eval(e, T);  // eager; first sight of this shape also autotunes every GEMM
        if (it == e->graphs.end()) {
            e->graphs[T] = nullptr;  // mark as tried
            if (e->graph_ok && !e->prof_on) {
                HALO_HIP_CHECK(hipStreamSynchronize(s));
                hipGraph_t g = nullptr;
                if (hipStreamBeginCapture(s, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    enqueue_eval(e, T);
                    hipGraphExec_t ex = nullptr;
                    if (hipStreamEndCapture(s, &g) == hipSuccess && g != nullptr &&
                        hipGraphInstantiateWithFlags(&ex, g, 0) == hipSuccess) {
                        e->graphs[T] = ex;
                    } else {
                        std::fprintf(stderr, "sfx dit: graph capture failed for T=%d; running eagerly\n", T);
                        (void)hipGetLastError();
                    }
                    if (g != nullptr) hipGraphDestroy(g);
                } else {
                    (void)hipGetLastError();
                }
            }
        }
    }
    HALO_HIP_CHECK(hipMemcpyAsync(velocity, e->d_vel, nxin * sizeof(float), hipMemcpyDeviceToHost, s));
    HALO_HIP_CHECK(hipStreamSynchronize(s));
    e->prof_end();
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) { std::fprintf(stderr, "sfx dit: HIP error %s\n", hipGetErrorString(err)); return 3; }
    return 0;
}

}  // extern "C"
