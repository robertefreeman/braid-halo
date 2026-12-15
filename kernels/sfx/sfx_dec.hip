// Stable Audio 3 SAME-S decoder for Strix Halo (gfx1151), the second half of the SFX pipeline.
//   z [T,256] -> x = in_proj(z * running_std) [T,768]; pack each frame with 16 learned tokens -> N = 17*T tokens
//   6 x block (DyT-normed, differential attention = softmax(q k) v - softmax(qd kd) v, SwiGLU FF), attention restricted to
//   34-token chunks; layers 3..5 run on the sequence edge-padded by 17 tokens so chunk borders move by half a chunk.
//   keep tokens 1..16 of every frame -> k=3 'same' conv 768 -> 512 -> unpatchify to planar stereo (256 samples per row).
// F16 weights and GEMM inputs (hipBLASLt, F32 accumulate), F32 activations, residual stream, DyT, softmax.
#include "halo_sfx.h"
#include "safetensors_io.h"
#include "sfx_common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kDepth = 6, kSplit = 3, kDim = 768, kHeads = 12, kHd = 64, kLat = 256, kFrameTok = 17, kKeep = 16;
constexpr int kChunk = 34, kShift = 17, kFfInner = 2304, kOutCh = 512, kPatch = 256;
constexpr float kRopeBase = 10000.0f, kScale = 0.125f;

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

// z (F32) * running_std -> F16
__global__ void scale_cast_kernel(const float* __restrict__ in, __half* __restrict__ out, size_t n, float scale) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(in[i] * scale);
}

// X[f*17] = proj[f] + bias ; X[f*17 + 1 + j] = new_tokens
__global__ void pack_kernel(const float* __restrict__ proj, const float* __restrict__ bias, const float* __restrict__ nt,
                            float* __restrict__ X, int frames) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(frames) * kFrameTok * kDim) return;
    const int c = static_cast<int>(idx % kDim);
    const size_t row = idx / kDim;
    const int f = static_cast<int>(row / kFrameTok), j = static_cast<int>(row % kFrameTok);
    X[idx] = (j == 0) ? proj[static_cast<size_t>(f) * kDim + c] + bias[c] : nt[c];
}

// out(F16) = tanh(alpha * x) * gamma + beta, one 256-thread block per 768-wide row
__global__ void __launch_bounds__(256) dyt_kernel(const float* __restrict__ x, const float* __restrict__ alpha,
                                                   const float* __restrict__ gamma, const float* __restrict__ beta,
                                                   __half* __restrict__ out) {
    const int row = blockIdx.x;
    const float a = alpha[0];
    for (int c = threadIdx.x; c < kDim; c += 256) {
        const size_t i = static_cast<size_t>(row) * kDim + c;
        out[i] = __float2half(tanhf(a * x[i]) * gamma[c] + beta[c]);
    }
}

// qkv [row][5*768] = q,k,v,qd,kd. q/qd use q_norm, k/kd use k_norm (DyT per head dim), partial NeoX RoPE (32 dims) with the
// position local to the 34-token chunk (relative-only, so identical to global positions but better conditioned).
__global__ void __launch_bounds__(32) qk_dec_prep_kernel(const float* __restrict__ qkv, float* __restrict__ Q, float* __restrict__ K,
                                                          float* __restrict__ V, float* __restrict__ QD, float* __restrict__ KD,
                                                          const float* __restrict__ qa, const float* __restrict__ qg, const float* __restrict__ qb,
                                                          const float* __restrict__ ka, const float* __restrict__ kg, const float* __restrict__ kb) {
    const int row = blockIdx.x, h = blockIdx.y, l = threadIdx.x;
    const int pos = row % kChunk, i = l & 15;
    float sn, cs;
    sincosf(static_cast<float>(pos) * powf(kRopeBase, -static_cast<float>(i) / 16.0f), &sn, &cs);
    float* outs[5] = {Q, K, V, QD, KD};
#pragma unroll
    for (int s = 0; s < 5; ++s) {
        const float* src = qkv + static_cast<size_t>(row) * 5 * kDim + s * kDim + h * kHd;
        float a = src[l], b = src[l + 32];
        if (s != 2) {
            const bool isq = (s == 0 || s == 3);
            const float al = isq ? qa[0] : ka[0];
            const float* g = isq ? qg : kg;
            const float* be = isq ? qb : kb;
            a = tanhf(al * a) * g[l] + be[l];
            b = tanhf(al * b) * g[l + 32] + be[l + 32];
            const float pa = __shfl_xor(a, 16);
            a = (l < 16) ? (a * cs - pa * sn) : (pa * sn + a * cs);
        }
        float* dst = outs[s] + static_cast<size_t>(row) * kDim + h * kHd;
        dst[l] = a;
        dst[l + 32] = b;
    }
}

// Differential block-diagonal attention: o = softmax(q k^T / 8) v - softmax(qd kd^T / 8) v, 34-token chunks.
__global__ void __launch_bounds__(64) bd_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
                                                      const float* __restrict__ QD, const float* __restrict__ KD, __half* __restrict__ out) {
    __shared__ float ks[kChunk * 65], kds[kChunk * 65], vs[kChunk * 65];
    const int base = blockIdx.x * kChunk, h = blockIdx.y, t = threadIdx.x;
    for (int idx = t; idx < kChunk * kHd; idx += 64) {
        const int r = idx / kHd, d = idx % kHd;
        const size_t g = static_cast<size_t>(base + r) * kDim + h * kHd + d;
        ks[r * 65 + d] = K[g];
        kds[r * 65 + d] = KD[g];
        vs[r * 65 + d] = V[g];
    }
    __syncthreads();
    if (t >= kChunk) return;
    float o[kHd];
#pragma unroll
    for (int d = 0; d < kHd; ++d) o[d] = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        const float* Qp = pass == 0 ? Q : QD;
        const float* kk = pass == 0 ? ks : kds;
        float qr[kHd];
#pragma unroll
        for (int d = 0; d < kHd; ++d) qr[d] = Qp[static_cast<size_t>(base + t) * kDim + h * kHd + d] * kScale;
        float s[kChunk];
        float m = -INFINITY;
        for (int j = 0; j < kChunk; ++j) {
            float dot = 0.0f;
#pragma unroll
            for (int d = 0; d < kHd; ++d) dot += qr[d] * kk[j * 65 + d];
            s[j] = dot;
            m = fmaxf(m, dot);
        }
        float sum = 0.0f;
        for (int j = 0; j < kChunk; ++j) { s[j] = expf(s[j] - m); sum += s[j]; }
        const float w = (pass == 0 ? 1.0f : -1.0f) / sum;
        for (int j = 0; j < kChunk; ++j) {
            const float p = s[j] * w;
#pragma unroll
            for (int d = 0; d < kHd; ++d) o[d] += p * vs[j * 65 + d];
        }
    }
    __half* dst = out + static_cast<size_t>(base + t) * kDim + h * kHd;
#pragma unroll
    for (int d = 0; d < kHd; ++d) dst[d] = __float2half(o[d]);
}

__global__ void add_kernel(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i] + (bias != nullptr ? bias[i % kDim] : 0.0f);
}

// act = (f[c] + b[c]) * silu(f[2304 + c] + b[2304 + c])  (val first, gate second) -> F16
__global__ void swiglu_kernel(const float* __restrict__ f, const float* __restrict__ b, __half* __restrict__ out, size_t rows) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= rows * kFfInner) return;
    const int c = static_cast<int>(idx % kFfInner);
    const size_t row = idx / kFfInner;
    out[idx] = __float2half((f[row * 2 * kFfInner + c] + b[c]) * silu_f(f[row * 2 * kFfInner + kFfInner + c] + b[kFfInner + c]));
}

// k=3 'same' conv input: G[t][tap*768 + c] = up[t + tap - 1][c] (zero outside), up[u] = token 1 + (u % 16) of frame u / 16
__global__ void conv_gather_kernel(const float* __restrict__ X, __half* __restrict__ G, int L) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(L) * 3 * kDim) return;
    const int c = static_cast<int>(idx % kDim);
    const size_t rest = idx / kDim;
    const int tap = static_cast<int>(rest % 3), t = static_cast<int>(rest / 3);
    const int u = t + tap - 1;
    float v = 0.0f;
    if (u >= 0 && u < L) v = X[static_cast<size_t>((u / kKeep) * kFrameTok + 1 + (u % kKeep)) * kDim + c];
    G[idx] = __float2half(v);
}

// planar[ch][l*256 + p] = mapped[l][ch*256 + p] + bias[ch*256 + p]
__global__ void unpatch_kernel(const float* __restrict__ mapped, const float* __restrict__ bias, float* __restrict__ planar, int L) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<size_t>(L) * kOutCh) return;
    const int c = static_cast<int>(idx % kOutCh);
    const size_t l = idx / kOutCh;
    const int ch = c / kPatch, p = c % kPatch;
    planar[static_cast<size_t>(ch) * L * kPatch + l * kPatch + p] = mapped[idx] + bias[c];
}

inline unsigned blocks(size_t n) { return static_cast<unsigned>((n + 255) / 256); }

struct Blk {
    const __half *qkv = nullptr, *out = nullptr, *ffp = nullptr, *ffo = nullptr;
    const float *pre_a = nullptr, *pre_g = nullptr, *pre_b = nullptr, *ff_a = nullptr, *ff_g = nullptr, *ff_b = nullptr;
    const float *qn_a = nullptr, *qn_g = nullptr, *qn_b = nullptr, *kn_a = nullptr, *kn_g = nullptr, *kn_b = nullptr;
    const float *ffp_b = nullptr, *ffo_b = nullptr;
};

struct Scratch {
    void* p = nullptr;
    size_t cap = 0;
    void* ensure(size_t bytes) {
        if (bytes > cap) {
            if (p != nullptr) hipFree(p);
            p = nullptr;
            HALO_HIP_CHECK(hipMalloc(&p, bytes));
            cap = bytes;
        }
        return p;
    }
    void release() { if (p != nullptr) hipFree(p); p = nullptr; cap = 0; }
};

}  // namespace

struct HaloSfxDec {
    HaloStFile st;
    std::vector<void*> owned;
    hipStream_t stream = nullptr;
    sfxc::Gemm gemm;
    Blk B[kDepth];
    const __half* in_w = nullptr;
    const float *in_b = nullptr, *new_tok = nullptr, *map_b = nullptr;
    __half* map_w = nullptr;  // [512][3*768] concatenated taps
    float running_std = 1.0f;
    Scratch s_x, s_x2, s_h16, s_qkv, s_q, s_k, s_v, s_qd, s_kd, s_a16, s_ff, s_act, s_tmp, s_z, s_zr, s_proj, s_g, s_mapped, s_planar;
    template <typename T>
    T* dalloc(size_t n) {
        void* p = nullptr;
        HALO_HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
        owned.push_back(p);
        return static_cast<T*>(p);
    }
    ~HaloSfxDec() {
        gemm.destroy();
        if (stream != nullptr) hipStreamDestroy(stream);
        for (Scratch* s : {&s_x, &s_x2, &s_h16, &s_qkv, &s_q, &s_k, &s_v, &s_qd, &s_kd, &s_a16, &s_ff, &s_act, &s_tmp, &s_z, &s_zr, &s_proj, &s_g, &s_mapped, &s_planar}) s->release();
        for (void* p : owned) hipFree(p);
    }
};

namespace {
const __half* w16(HaloSfxDec& e, const std::string& n, int64_t r, int64_t c, bool& ok) {
    const HaloStTensorMeta* m = ok ? e.st.find(n) : nullptr;
    if (m == nullptr || m->dtype != "F16" || m->shape != std::vector<int64_t>{r, c}) { if (ok) std::fprintf(stderr, "sfx dec: bad tensor %s\n", n.c_str()); ok = false; return nullptr; }
    return e.st.upload<__half>(e.owned, n);
}
const float* v32(HaloSfxDec& e, const std::string& n, int64_t len, bool& ok) {
    const HaloStTensorMeta* m = ok ? e.st.find(n) : nullptr;
    if (m == nullptr || m->dtype != "F32" || m->shape != std::vector<int64_t>{len}) { if (ok) std::fprintf(stderr, "sfx dec: bad tensor %s\n", n.c_str()); ok = false; return nullptr; }
    return e.st.upload<float>(e.owned, n);
}

// One transformer block over x [rows][768] (rows divisible by 34), in place.
void run_block(HaloSfxDec* e, const Blk& b, float* x, int rows) {
    hipStream_t s = e->stream;
    __half* h16 = static_cast<__half*>(e->s_h16.p);
    float* qkv = static_cast<float*>(e->s_qkv.p);
    float *Q = static_cast<float*>(e->s_q.p), *K = static_cast<float*>(e->s_k.p), *V = static_cast<float*>(e->s_v.p),
          *QD = static_cast<float*>(e->s_qd.p), *KD = static_cast<float*>(e->s_kd.p), *tmp = static_cast<float*>(e->s_tmp.p),
          *ff = static_cast<float*>(e->s_ff.p);
    __half *a16 = static_cast<__half*>(e->s_a16.p), *act = static_cast<__half*>(e->s_act.p);
    const size_t n = static_cast<size_t>(rows) * kDim;
    dyt_kernel<<<rows, 256, 0, s>>>(x, b.pre_a, b.pre_g, b.pre_b, h16);
    e->gemm.run(h16, b.qkv, qkv, rows, 5 * kDim, kDim, s);
    qk_dec_prep_kernel<<<dim3(static_cast<unsigned>(rows), kHeads), 32, 0, s>>>(qkv, Q, K, V, QD, KD, b.qn_a, b.qn_g, b.qn_b, b.kn_a, b.kn_g, b.kn_b);
    bd_attn_kernel<<<dim3(static_cast<unsigned>(rows / kChunk), kHeads), 64, 0, s>>>(Q, K, V, QD, KD, a16);
    e->gemm.run(a16, b.out, tmp, rows, kDim, kDim, s);
    add_kernel<<<blocks(n), 256, 0, s>>>(x, tmp, nullptr, n);
    dyt_kernel<<<rows, 256, 0, s>>>(x, b.ff_a, b.ff_g, b.ff_b, h16);
    e->gemm.run(h16, b.ffp, ff, rows, 2 * kFfInner, kDim, s);
    swiglu_kernel<<<blocks(static_cast<size_t>(rows) * kFfInner), 256, 0, s>>>(ff, b.ffp_b, act, static_cast<size_t>(rows));
    e->gemm.run(act, b.ffo, tmp, rows, kDim, kFfInner, s);
    add_kernel<<<blocks(n), 256, 0, s>>>(x, tmp, b.ffo_b, n);
}
}  // namespace

extern "C" {

HaloSfxDec* halo_sfx_dec_create(const char* path) {
    auto* e = new HaloSfxDec();
    if (!e->st.open_file(path)) { std::fprintf(stderr, "sfx dec: cannot open %s\n", path ? path : "(null)"); delete e; return nullptr; }
    bool ok = true;
    e->in_w = w16(*e, "ae.in_proj.weight", kDim, kLat, ok);
    e->in_b = v32(*e, "ae.in_proj.bias", kDim, ok);
    e->new_tok = v32(*e, "ae.dec.new_tokens", kDim, ok);
    e->map_b = v32(*e, "ae.dec.mapping.bias", kOutCh, ok);
    float rs = 1.0f;
    if (ok && (e->st.find("ae.running_std") == nullptr || !e->st.copy_host("ae.running_std", &rs, sizeof rs))) { std::fprintf(stderr, "sfx dec: ae.running_std missing\n"); ok = false; }
    e->running_std = rs;
    for (int l = 0; l < kDepth; ++l) {
        const std::string p = "ae.dec." + std::to_string(l) + ".";
        Blk& b = e->B[l];
        b.qkv = w16(*e, p + "self_attn.to_qkv.weight", 5 * kDim, kDim, ok);
        b.out = w16(*e, p + "self_attn.to_out.weight", kDim, kDim, ok);
        b.ffp = w16(*e, p + "ff.proj.weight", 2 * kFfInner, kDim, ok);
        b.ffo = w16(*e, p + "ff.out.weight", kDim, kFfInner, ok);
        b.ffp_b = v32(*e, p + "ff.proj.bias", 2 * kFfInner, ok);
        b.ffo_b = v32(*e, p + "ff.out.bias", kDim, ok);
        b.pre_a = v32(*e, p + "pre_norm.alpha", 1, ok); b.pre_g = v32(*e, p + "pre_norm.gamma", kDim, ok); b.pre_b = v32(*e, p + "pre_norm.beta", kDim, ok);
        b.ff_a = v32(*e, p + "ff_norm.alpha", 1, ok); b.ff_g = v32(*e, p + "ff_norm.gamma", kDim, ok); b.ff_b = v32(*e, p + "ff_norm.beta", kDim, ok);
        b.qn_a = v32(*e, p + "self_attn.q_norm.alpha", 1, ok); b.qn_g = v32(*e, p + "self_attn.q_norm.gamma", kHd, ok); b.qn_b = v32(*e, p + "self_attn.q_norm.beta", kHd, ok);
        b.kn_a = v32(*e, p + "self_attn.k_norm.alpha", 1, ok); b.kn_g = v32(*e, p + "self_attn.k_norm.gamma", kHd, ok); b.kn_b = v32(*e, p + "self_attn.k_norm.beta", kHd, ok);
    }
    // conv taps [512][768] x3 -> [512][3*768]
    std::vector<uint16_t> cat(static_cast<size_t>(kOutCh) * 3 * kDim), tap(static_cast<size_t>(kOutCh) * kDim);
    for (int t = 0; t < 3 && ok; ++t) {
        const std::string n = "ae.dec.mapping.w" + std::to_string(t);
        const HaloStTensorMeta* m = e->st.find(n);
        if (m == nullptr || m->dtype != "F16" || m->shape != std::vector<int64_t>{kOutCh, kDim} || !e->st.copy_host(n, tap.data(), tap.size() * 2)) { std::fprintf(stderr, "sfx dec: bad tensor %s\n", n.c_str()); ok = false; break; }
        for (int o = 0; o < kOutCh; ++o) std::memcpy(&cat[static_cast<size_t>(o) * 3 * kDim + static_cast<size_t>(t) * kDim], &tap[static_cast<size_t>(o) * kDim], kDim * 2);
    }
    if (!ok) { delete e; return nullptr; }
    e->map_w = e->dalloc<__half>(cat.size());
    HALO_HIP_CHECK(hipMemcpy(e->map_w, cat.data(), cat.size() * 2, hipMemcpyHostToDevice));
    HALO_HIP_CHECK(hipStreamCreate(&e->stream));
    if (!e->gemm.init()) { delete e; return nullptr; }
    e->gemm.cold_tune = false;  // compute-bound / fixed shapes: hot-cache tuning is right and ~20x cheaper
    return e;
}

void halo_sfx_dec_destroy(HaloSfxDec* d) { delete d; }

int halo_sfx_dec_decode(HaloSfxDec* e, const float* latent, size_t frames, float* planar) {
    if (e == nullptr || latent == nullptr || planar == nullptr || frames < 2 || frames > HALO_SFX_MAX_FRAMES || (frames & 1) != 0) return 1;
    hipStream_t s = e->stream;
    const int T = static_cast<int>(frames), N = T * kFrameTok, N2 = N + 2 * kShift, L = T * kKeep;
    const size_t rows = static_cast<size_t>(N2);
    float* x = static_cast<float*>(e->s_x.ensure(rows * kDim * 4));
    float* x2 = static_cast<float*>(e->s_x2.ensure(rows * kDim * 4));
    e->s_h16.ensure(rows * kDim * 2);
    e->s_qkv.ensure(rows * 5 * kDim * 4);
    e->s_q.ensure(rows * kDim * 4); e->s_k.ensure(rows * kDim * 4); e->s_v.ensure(rows * kDim * 4);
    e->s_qd.ensure(rows * kDim * 4); e->s_kd.ensure(rows * kDim * 4);
    e->s_a16.ensure(rows * kDim * 2);
    e->s_ff.ensure(rows * 2 * kFfInner * 4);
    e->s_act.ensure(rows * kFfInner * 2);
    e->s_tmp.ensure(rows * kDim * 4);
    float* z = static_cast<float*>(e->s_z.ensure(static_cast<size_t>(T) * kLat * 4));
    __half* zr = static_cast<__half*>(e->s_zr.ensure(static_cast<size_t>(T) * kLat * 2));
    float* proj = static_cast<float*>(e->s_proj.ensure(static_cast<size_t>(T) * kDim * 4));
    __half* g = static_cast<__half*>(e->s_g.ensure(static_cast<size_t>(L) * 3 * kDim * 2));
    float* mapped = static_cast<float*>(e->s_mapped.ensure(static_cast<size_t>(L) * kOutCh * 4));
    float* dplanar = static_cast<float*>(e->s_planar.ensure(static_cast<size_t>(2) * L * kPatch * 4));

    HALO_HIP_CHECK(hipMemcpyAsync(z, latent, static_cast<size_t>(T) * kLat * 4, hipMemcpyHostToDevice, s));
    scale_cast_kernel<<<blocks(static_cast<size_t>(T) * kLat), 256, 0, s>>>(z, zr, static_cast<size_t>(T) * kLat, e->running_std);
    e->gemm.run(zr, e->in_w, proj, T, kDim, kLat, s);
    pack_kernel<<<blocks(static_cast<size_t>(N) * kDim), 256, 0, s>>>(proj, e->in_b, e->new_tok, x, T);
    for (int l = 0; l < kSplit; ++l) run_block(e, e->B[l], x, N);
    // edge-pad by half a chunk on each side, run the shifted half
    const size_t row_b = static_cast<size_t>(kDim) * 4;
    HALO_HIP_CHECK(hipMemcpyAsync(x2, x, static_cast<size_t>(kShift) * row_b, hipMemcpyDeviceToDevice, s));
    HALO_HIP_CHECK(hipMemcpyAsync(x2 + static_cast<size_t>(kShift) * kDim, x, static_cast<size_t>(N) * row_b, hipMemcpyDeviceToDevice, s));
    HALO_HIP_CHECK(hipMemcpyAsync(x2 + static_cast<size_t>(kShift + N) * kDim, x + static_cast<size_t>(N - kShift) * kDim, static_cast<size_t>(kShift) * row_b, hipMemcpyDeviceToDevice, s));
    for (int l = kSplit; l < kDepth; ++l) run_block(e, e->B[l], x2, N2);
    const float* xf = x2 + static_cast<size_t>(kShift) * kDim;  // slice [shift, shift + N)
    conv_gather_kernel<<<blocks(static_cast<size_t>(L) * 3 * kDim), 256, 0, s>>>(xf, g, L);
    e->gemm.run(g, e->map_w, mapped, L, kOutCh, 3 * kDim, s);
    unpatch_kernel<<<blocks(static_cast<size_t>(L) * kOutCh), 256, 0, s>>>(mapped, e->map_b, dplanar, L);
    HALO_HIP_CHECK(hipMemcpyAsync(planar, dplanar, static_cast<size_t>(2) * L * kPatch * 4, hipMemcpyDeviceToHost, s));
    HALO_HIP_CHECK(hipStreamSynchronize(s));
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) { std::fprintf(stderr, "sfx dec: HIP error %s\n", hipGetErrorString(err)); return 3; }
    return 0;
}

int halo_sfx_finalize_pcm16(const float* planar, size_t n_total, size_t n_out, int16_t* interleaved, float* peak_before, float* gain_out) {
    if (planar == nullptr || interleaved == nullptr || n_out == 0 || n_out > n_total) return 1;
    float peak = 0.0f;
    for (int c = 0; c < 2; ++c)
        for (size_t i = 0; i < n_out; ++i) peak = std::max(peak, std::fabs(planar[static_cast<size_t>(c) * n_total + i]));
    if (peak_before != nullptr) *peak_before = peak;
    const float gain = peak > 1e-6f ? std::pow(10.0f, 2.0f / 20.0f) / peak : 1.0f;
    if (gain_out != nullptr) *gain_out = gain;
    const float ceiling = std::pow(10.0f, -0.3f / 20.0f), knee = ceiling * 0.8f;
    std::vector<float> a(n_out * 2);
    float peak2 = 0.0f;
    for (int c = 0; c < 2; ++c)
        for (size_t i = 0; i < n_out; ++i) {
            float v = planar[static_cast<size_t>(c) * n_total + i] * (peak > 1e-6f ? gain : 1.0f);
            const float mag = std::fabs(v);
            if (mag > knee) {
                const float lm = knee >= ceiling ? std::min(mag, ceiling) : knee + (ceiling - knee) * std::tanh((mag - knee) / (ceiling - knee));
                v = v < 0.0f ? -lm : lm;
            }
            a[static_cast<size_t>(c) * n_out + i] = v;
            peak2 = std::max(peak2, std::fabs(v));
        }
    const float safety = peak2 > 1.0f ? 1.0f / peak2 : 1.0f;  // true-peak safety (no-op with the limiter on)
    for (size_t i = 0; i < n_out; ++i)
        for (int c = 0; c < 2; ++c) {
            float v = a[static_cast<size_t>(c) * n_out + i] * safety;
            v = v < -1.0f ? -1.0f : (v > 1.0f ? 1.0f : v);
            interleaved[i * 2 + static_cast<size_t>(c)] = static_cast<int16_t>(v * 32767.0f);
        }
    return 0;
}

}  // extern "C"
