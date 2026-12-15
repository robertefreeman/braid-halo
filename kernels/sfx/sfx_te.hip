// T5Gemma-b-b-ul2 encoder (text conditioning for Stable Audio 3) and the small-sfx conditioner, for Strix Halo (gfx1151).
//   x = embed[ids] * sqrt(768)      (host gather from the mmapped F16 table, uploaded as F32)
//   12 x [ x += post_norm(o_proj(attn(rope(q), rope(k), v)))        sandwiched RMSNorm, softcapped bidirectional MHA
//         x += post_norm(down(gelu_tanh(gate(f)) * up(f)))   ]       f = ffn_norm(x)
//   out = final_norm(x)
// Norm weights already carry Gemma's (1 + w). F16 weights, F16 GEMM inputs, F32 accumulate, F32 residual stream.
#include "halo_sfx.h"
#include "safetensors_io.h"
#include "sfx_common.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kLayers = 12, kDim = 768, kHeads = 12, kHd = 64, kInter = 2048, kLen = HALO_SFX_TE_LEN;
constexpr float kEps = 1.0e-6f, kRopeTheta = 10000.0f, kSoftcap = 50.0f, kScale = 0.125f /* 1/sqrt(query_scalar=64) */;
constexpr float kEmbedScale = 27.712812423706055f;  // sqrt(768)

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o);
    return v;
}

// out[row][c] = x[row][c] * rsqrt(mean(x^2) + eps) * w[c]; F16 output (GEMM input) or F32 (final)
__global__ void __launch_bounds__(256) rms_row_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                       __half* __restrict__ o16, float* __restrict__ o32) {
    __shared__ float red[8];
    const int row = blockIdx.x;
    const float* xr = x + static_cast<size_t>(row) * kDim;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < kDim; c += 256) ss += xr[c] * xr[c];
    ss = wsum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float inv = rsqrtf(tot / static_cast<float>(kDim) + kEps);
    for (int c = threadIdx.x; c < kDim; c += 256) {
        const float y = xr[c] * inv * w[c];
        if (o16 != nullptr) o16[static_cast<size_t>(row) * kDim + c] = __float2half(y);
        if (o32 != nullptr) o32[static_cast<size_t>(row) * kDim + c] = y;
    }
}

// x[row] += rmsnorm(o[row]) * w     (post-norm residual)
__global__ void __launch_bounds__(256) rms_resid_kernel(const float* __restrict__ o, const float* __restrict__ w, float* __restrict__ x) {
    __shared__ float red[8];
    const int row = blockIdx.x;
    const float* orow = o + static_cast<size_t>(row) * kDim;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < kDim; c += 256) ss += orow[c] * orow[c];
    ss = wsum(ss);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float inv = rsqrtf(tot / static_cast<float>(kDim) + kEps);
    for (int c = threadIdx.x; c < kDim; c += 256) x[static_cast<size_t>(row) * kDim + c] += orow[c] * inv * w[c];
}

// NeoX RoPE over the full head (64 dims, pairs (i, i+32)), in place on q and k. grid (rows, heads), 32 threads.
__global__ void __launch_bounds__(32) rope_kernel(float* __restrict__ q, float* __restrict__ k) {
    const int row = blockIdx.x, h = blockIdx.y, l = threadIdx.x;
    float s, c;
    sincosf(static_cast<float>(row) * powf(kRopeTheta, -static_cast<float>(l) / 32.0f), &s, &c);
    for (int t = 0; t < 2; ++t) {
        float* p = (t == 0 ? q : k) + static_cast<size_t>(row) * kDim + h * kHd;
        const float a = p[l], b = p[l + 32];
        p[l] = a * c - b * s;
        p[l + 32] = b * c + a * s;
    }
}

// Bidirectional softcapped attention; key padding mask = only keys < n_valid participate. One lane per query row.
__global__ void __launch_bounds__(32) te_attn_kernel(const float* __restrict__ Q, const float* __restrict__ K,
                                                      const float* __restrict__ V, __half* __restrict__ out, int n_valid) {
    __shared__ float ks[32 * 65];
    __shared__ float vs[32 * 65];
    const int h = blockIdx.y, t = threadIdx.x, q = blockIdx.x * 32 + t;
    float qr[kHd], o[kHd];
#pragma unroll
    for (int d = 0; d < kHd; ++d) { qr[d] = Q[static_cast<size_t>(q) * kDim + h * kHd + d]; o[d] = 0.0f; }
    float m = -INFINITY, l = 0.0f;
    for (int kb = 0; kb < n_valid; kb += 32) {
        const int kk = kb + t;
        if (kk < n_valid) {
#pragma unroll
            for (int d = 0; d < kHd; ++d) {
                ks[t * 65 + d] = K[static_cast<size_t>(kk) * kDim + h * kHd + d];
                vs[t * 65 + d] = V[static_cast<size_t>(kk) * kDim + h * kHd + d];
            }
        }
        __syncthreads();
        const int n = min(32, n_valid - kb);
        float s[32];
        float mt = -INFINITY;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            float acc = -INFINITY;
            if (j < n) {
                float dot = 0.0f;
#pragma unroll
                for (int d = 0; d < kHd; ++d) dot += qr[d] * ks[j * 65 + d];
                acc = kSoftcap * tanhf(dot * kScale / kSoftcap);
                mt = fmaxf(mt, acc);
            }
            s[j] = acc;
        }
        const float mn = fmaxf(m, mt), corr = expf(m - mn);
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
        __syncthreads();
    }
    const float inv = 1.0f / l;
#pragma unroll
    for (int d = 0; d < kHd; ++d) out[static_cast<size_t>(q) * kDim + h * kHd + d] = __float2half(o[d] * inv);
}

// act = gelu_tanh(gate) * up  -> F16
__global__ void geglu_kernel(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float x = g[i];
    const float gl = 0.5f * x * (1.0f + tanhf(0.79788456080286535588f * (x + 0.044715f * x * x * x)));
    out[i] = __float2half(gl * u[i]);
}

float f16_host(uint16_t h) {
    const uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v;
    if (e == 0) v = std::ldexp(static_cast<float>(m), -24);
    else if (e == 31) v = (m == 0) ? INFINITY : NAN;
    else v = std::ldexp(static_cast<float>(m + 1024), static_cast<int>(e) - 25);
    return s ? -v : v;
}

}  // namespace

struct HaloSfxTe {
    HaloStFile st;
    std::vector<void*> owned;
    hipStream_t stream = nullptr;
    sfxc::Gemm gemm;
    struct Layer {
        const __half *q, *k, *v, *o, *gate, *up, *down;
        const float *attn_norm, *attn_post, *ffn_norm, *ffn_post;
    } L[kLayers];
    const float* final_norm = nullptr;
    const uint16_t* embed = nullptr;  // host mmap, [256000][768] F16
    size_t embed_bytes = 0;
    void* embed_map = nullptr;
    float *x = nullptr, *q = nullptr, *k = nullptr, *v = nullptr, *tmp = nullptr, *g = nullptr, *u = nullptr, *out = nullptr;
    __half *h16 = nullptr, *a16 = nullptr, *act16 = nullptr;
    template <typename T>
    T* dalloc(size_t n) {
        void* p = nullptr;
        HALO_HIP_CHECK(hipMalloc(&p, n * sizeof(T)));
        owned.push_back(p);
        return static_cast<T*>(p);
    }
    ~HaloSfxTe() {
        gemm.destroy();
        if (stream != nullptr) hipStreamDestroy(stream);
        for (void* p : owned) hipFree(p);
        if (embed_map != nullptr && embed_map != MAP_FAILED) munmap(embed_map, embed_bytes);
    }
};

namespace {
const __half* w16(HaloSfxTe& e, const std::string& n, int64_t r, int64_t c, bool& ok) {
    const HaloStTensorMeta* m = ok ? e.st.find(n) : nullptr;
    if (m == nullptr || m->dtype != "F16" || m->shape != std::vector<int64_t>{r, c}) { if (ok) std::fprintf(stderr, "sfx te: bad tensor %s\n", n.c_str()); ok = false; return nullptr; }
    return e.st.upload<__half>(e.owned, n);
}
const float* v32(HaloSfxTe& e, const std::string& n, int64_t len, bool& ok) {
    const HaloStTensorMeta* m = ok ? e.st.find(n) : nullptr;
    if (m == nullptr || m->dtype != "F32" || m->shape != std::vector<int64_t>{len}) { if (ok) std::fprintf(stderr, "sfx te: bad tensor %s\n", n.c_str()); ok = false; return nullptr; }
    return e.st.upload<float>(e.owned, n);
}
inline unsigned blocks(size_t n) { return static_cast<unsigned>((n + 255) / 256); }
}  // namespace

extern "C" {

HaloSfxTe* halo_sfx_te_create(const char* path, const char* embed_path) {
    auto* e = new HaloSfxTe();
    if (!e->st.open_file(path)) { std::fprintf(stderr, "sfx te: cannot open %s\n", path ? path : "(null)"); delete e; return nullptr; }
    const int fd = open(embed_path, O_RDONLY);
    struct stat sb{};
    if (fd < 0 || fstat(fd, &sb) != 0 || static_cast<size_t>(sb.st_size) != static_cast<size_t>(256000) * kDim * 2) {
        std::fprintf(stderr, "sfx te: embedding sidecar missing or wrong size: %s\n", embed_path ? embed_path : "(null)");
        if (fd >= 0) close(fd);
        delete e;
        return nullptr;
    }
    e->embed_bytes = static_cast<size_t>(sb.st_size);
    e->embed_map = mmap(nullptr, e->embed_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (e->embed_map == MAP_FAILED) { delete e; return nullptr; }
    e->embed = static_cast<const uint16_t*>(e->embed_map);
    bool ok = true;
    for (int l = 0; l < kLayers; ++l) {
        const std::string p = "te." + std::to_string(l) + ".";
        auto& L = e->L[l];
        L.q = w16(*e, p + "q.weight", kDim, kDim, ok);
        L.k = w16(*e, p + "k.weight", kDim, kDim, ok);
        L.v = w16(*e, p + "v.weight", kDim, kDim, ok);
        L.o = w16(*e, p + "o.weight", kDim, kDim, ok);
        L.gate = w16(*e, p + "gate.weight", kInter, kDim, ok);
        L.up = w16(*e, p + "up.weight", kInter, kDim, ok);
        L.down = w16(*e, p + "down.weight", kDim, kInter, ok);
        L.attn_norm = v32(*e, p + "attn_norm.weight", kDim, ok);
        L.attn_post = v32(*e, p + "attn_post_norm.weight", kDim, ok);
        L.ffn_norm = v32(*e, p + "ffn_norm.weight", kDim, ok);
        L.ffn_post = v32(*e, p + "ffn_post_norm.weight", kDim, ok);
    }
    e->final_norm = v32(*e, "te.norm.weight", kDim, ok);
    if (!ok) { delete e; return nullptr; }
    HALO_HIP_CHECK(hipStreamCreate(&e->stream));
    if (!e->gemm.init()) { delete e; return nullptr; }
    e->gemm.cold_tune = false;  // compute-bound / fixed shapes: hot-cache tuning is right and ~20x cheaper
    const size_t n = static_cast<size_t>(kLen) * kDim;
    e->x = e->dalloc<float>(n); e->q = e->dalloc<float>(n); e->k = e->dalloc<float>(n); e->v = e->dalloc<float>(n);
    e->tmp = e->dalloc<float>(n); e->out = e->dalloc<float>(n);
    e->g = e->dalloc<float>(static_cast<size_t>(kLen) * kInter); e->u = e->dalloc<float>(static_cast<size_t>(kLen) * kInter);
    e->h16 = e->dalloc<__half>(n); e->a16 = e->dalloc<__half>(n); e->act16 = e->dalloc<__half>(static_cast<size_t>(kLen) * kInter);
    return e;
}

void halo_sfx_te_destroy(HaloSfxTe* t) { delete t; }

int halo_sfx_te_encode(HaloSfxTe* e, const int32_t* ids, int n_valid, float* hidden) {
    if (e == nullptr || ids == nullptr || hidden == nullptr || n_valid < 1 || n_valid > kLen) return 1;
    hipStream_t s = e->stream;
    std::vector<float> x(static_cast<size_t>(kLen) * kDim);
    for (int i = 0; i < kLen; ++i) {
        const int32_t id = ids[i];
        if (id < 0 || id >= 256000) return 2;
        const uint16_t* row = e->embed + static_cast<size_t>(id) * kDim;
        for (int c = 0; c < kDim; ++c) x[static_cast<size_t>(i) * kDim + c] = f16_host(row[c]) * kEmbedScale;
    }
    HALO_HIP_CHECK(hipMemcpyAsync(e->x, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice, s));
    const size_t n = static_cast<size_t>(kLen) * kDim, ni = static_cast<size_t>(kLen) * kInter;
    for (int l = 0; l < kLayers; ++l) {
        const auto& L = e->L[l];
        rms_row_kernel<<<kLen, 256, 0, s>>>(e->x, L.attn_norm, e->h16, nullptr);
        e->gemm.run(e->h16, L.q, e->q, kLen, kDim, kDim, s);
        e->gemm.run(e->h16, L.k, e->k, kLen, kDim, kDim, s);
        e->gemm.run(e->h16, L.v, e->v, kLen, kDim, kDim, s);
        rope_kernel<<<dim3(kLen, kHeads), 32, 0, s>>>(e->q, e->k);
        te_attn_kernel<<<dim3(kLen / 32, kHeads), 32, 0, s>>>(e->q, e->k, e->v, e->a16, n_valid);
        e->gemm.run(e->a16, L.o, e->tmp, kLen, kDim, kDim, s);
        rms_resid_kernel<<<kLen, 256, 0, s>>>(e->tmp, L.attn_post, e->x);
        rms_row_kernel<<<kLen, 256, 0, s>>>(e->x, L.ffn_norm, e->h16, nullptr);
        e->gemm.run(e->h16, L.gate, e->g, kLen, kInter, kDim, s);
        e->gemm.run(e->h16, L.up, e->u, kLen, kInter, kDim, s);
        geglu_kernel<<<blocks(ni), 256, 0, s>>>(e->g, e->u, e->act16, ni);
        e->gemm.run(e->act16, L.down, e->tmp, kLen, kDim, kInter, s);
        rms_resid_kernel<<<kLen, 256, 0, s>>>(e->tmp, L.ffn_post, e->x);
    }
    rms_row_kernel<<<kLen, 256, 0, s>>>(e->x, e->final_norm, nullptr, e->out);
    HALO_HIP_CHECK(hipMemcpyAsync(hidden, e->out, n * sizeof(float), hipMemcpyDeviceToHost, s));
    HALO_HIP_CHECK(hipStreamSynchronize(s));
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) { std::fprintf(stderr, "sfx te: HIP error %s\n", hipGetErrorString(err)); return 3; }
    return 0;
}

}  // extern "C"

// ------------------------------------------------------------------------------------------------------------------
// Conditioner (host)
// ------------------------------------------------------------------------------------------------------------------
struct HaloSfxCond {
    std::vector<float> pad, sw, sb;  // pad [768], secs weight [768][256], secs bias [768]
    float smin = 0.0f, smax = 384.0f;
};

extern "C" {

HaloSfxCond* halo_sfx_cond_create(const char* path) {
    HaloStFile st;
    if (!st.open_file(path)) { std::fprintf(stderr, "sfx cond: cannot open %s\n", path ? path : "(null)"); return nullptr; }
    auto* c = new HaloSfxCond();
    c->pad.resize(kDim); c->sw.resize(static_cast<size_t>(kDim) * 256); c->sb.resize(kDim);
    const HaloStTensorMeta* mw = st.find("te.secs.weight");
    if (mw == nullptr || mw->dtype != "F32" || mw->shape != std::vector<int64_t>{kDim, 256} ||
        !st.copy_host("te.secs.weight", c->sw.data(), c->sw.size() * 4) || !st.copy_host("te.secs.bias", c->sb.data(), c->sb.size() * 4) ||
        !st.copy_host("te.padding_embedding", c->pad.data(), c->pad.size() * 4)) {
        std::fprintf(stderr, "sfx cond: bad conditioner tensors\n");
        delete c;
        return nullptr;
    }
    return c;
}

void halo_sfx_cond_destroy(HaloSfxCond* c) { delete c; }

int halo_sfx_cond_assemble(const HaloSfxCond* c, const float* hidden, int n_valid, float secs, float* cross, float* glob) {
    if (c == nullptr || hidden == nullptr || cross == nullptr || glob == nullptr || n_valid < 1 || n_valid > kLen) return 1;
    // ExpoFourierFeatures(256, 0.5, 10000) of the normalised seconds
    const float sc = secs < c->smin ? c->smin : (secs > c->smax ? c->smax : secs);
    const float t = (sc - c->smin) / (c->smax - c->smin);
    float ef[256];
    const int half = 128;
    const float lmin = std::log(0.5f), lmax = std::log(10000.0f), two_pi = 6.28318530717958648f;
    for (int i = 0; i < half; ++i) {
        const float ramp = static_cast<float>(i) / static_cast<float>(half - 1);
        const float arg = t * std::exp(ramp * (lmax - lmin) + lmin) * two_pi;
        ef[i] = std::cos(arg);
        ef[half + i] = std::sin(arg);
    }
    for (int d = 0; d < kDim; ++d) {
        float acc = c->sb[d];
        for (int i = 0; i < 256; ++i) acc += ef[i] * c->sw[static_cast<size_t>(d) * 256 + i];
        glob[d] = acc;
    }
    for (int p = 0; p < kLen; ++p) {
        const float* src = p < n_valid ? hidden + static_cast<size_t>(p) * kDim : c->pad.data();
        std::memcpy(cross + static_cast<size_t>(p) * kDim, src, kDim * sizeof(float));
    }
    std::memcpy(cross + static_cast<size_t>(kLen) * kDim, glob, kDim * sizeof(float));
    return 0;
}

}  // extern "C"
