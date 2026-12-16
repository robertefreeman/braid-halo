#include "halo_ditto.h"
#include "ditto_common.h"
#include "safetensors_io.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

constexpr int kInSamples = 6480;
constexpr int kMaxBatch = 8;
constexpr int kFeLayers = 7;
constexpr int kFeC = 512;
constexpr int kOutTokens = 20;
constexpr int kHidden = 1024;
constexpr int kFfn = 4096;
constexpr int kHeads = 16;
constexpr int kHeadDim = 64;
constexpr int kPrefixTokens = 980;
constexpr int kEncLayers = 24;
constexpr int kPosGroupC = 64;
constexpr int kPosKernel = 128;
constexpr int kPosPad = 64;

constexpr int kFeKernel[kFeLayers] = {10, 3, 3, 3, 3, 2, 2};
constexpr int kFeOutT[kFeLayers] = {1295, 647, 323, 161, 80, 40, 20};

inline dim3 grid_for(size_t n, int block = 256) {
    const size_t blocks = (n + block - 1) / block;
    return dim3(static_cast<unsigned int>(blocks > 65535 ? 65535 : (blocks == 0 ? 1 : blocks)));
}

__device__ __forceinline__ float gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
}

// Layer 0 Conv1D: in[B, 6480] F32, w[512, 1, 10] F32 -> out[B, 1295, 512] F32 (BTC)
// Grid: dim3(out_T=1295, B), Block: 256
__global__ void conv1d_l0_f32_kernel(const float* __restrict__ x,
                                     const float* __restrict__ w,
                                     const float* __restrict__ bias,
                                     float* __restrict__ out,
                                     int out_T) {
    const int t = static_cast<int>(blockIdx.x);
    const int b = static_cast<int>(blockIdx.y);
    if (t >= out_T) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* xb = x + static_cast<size_t>(b) * kInSamples;
    float* ob = out + (static_cast<size_t>(b) * out_T + t) * kFeC;

    __shared__ float sx[10];
    if (tid < 10) {
        sx[tid] = xb[t * 5 + tid];
    }
    __syncthreads();

    for (int oc = tid; oc < kFeC; oc += 256) {
        const float* wo = w + oc * 10;
        float acc = bias[oc];
        #pragma unroll
        for (int ki = 0; ki < 10; ++ki) {
            acc += sx[ki] * wo[ki];
        }
        ob[oc] = acc;
    }
}

// im2col 1D for BTC [B, in_T, 512] -> [B * out_T, K * 512] F32 (pad=0, stride=2)
__global__ void im2col_1d_btc_s2_f32_kernel(const float* __restrict__ src,
                                            float* __restrict__ col,
                                            int batch, int in_T, int out_T, int K) {
    const size_t row_elems = static_cast<size_t>(K) * kFeC;
    const size_t total = static_cast<size_t>(batch) * out_T * row_elems;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const size_t out_row = idx / row_elems;
        const int rem = static_cast<int>(idx - out_row * row_elems);
        const int b = static_cast<int>(out_row / out_T);
        const int t_out = static_cast<int>(out_row - static_cast<size_t>(b) * out_T);
        const int ki = rem >> 9;
        const int c = rem & 511;
        const int t_in = t_out * 2 + ki;
        col[idx] = src[(static_cast<size_t>(b) * in_T + t_in) * kFeC + c];
    }
}

// Add optional bias[512], two-pass LayerNorm(512, eps=1e-5), optional ExactErf GELU
// Grid: T blocks, Block: 256 threads
__global__ void bias_ln512_act_kernel(const float* __restrict__ src,
                                      const float* __restrict__ conv_bias,
                                      const float* __restrict__ ln_w,
                                      const float* __restrict__ ln_b,
                                      __half* __restrict__ dst_f16,
                                      float* __restrict__ dst_f32,
                                      int T, bool do_gelu) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float* row = src + static_cast<size_t>(t) * kFeC;

    const float v0 = row[tid] + (conv_bias ? conv_bias[tid] : 0.0f);
    const float v1 = row[tid + 256] + (conv_bias ? conv_bias[tid + 256] : 0.0f);

    __shared__ float s_buf[256];
    s_buf[tid] = v0 + v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float mean = s_buf[0] * (1.0f / 512.0f);
    __syncthreads();

    const float d0 = v0 - mean;
    const float d1 = v1 - mean;
    s_buf[tid] = d0 * d0 + d1 * d1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float var = s_buf[0] * (1.0f / 512.0f);
    const float inv_std = rsqrtf(var + 1e-5f);

    float o0 = d0 * inv_std * ln_w[tid] + ln_b[tid];
    float o1 = d1 * inv_std * ln_w[tid + 256] + ln_b[tid + 256];
    if (do_gelu) {
        o0 = gelu_erf(o0);
        o1 = gelu_erf(o1);
    }
    const size_t base = static_cast<size_t>(t) * kFeC;
    if (dst_f16) {
        dst_f16[base + tid] = __float2half(o0);
        dst_f16[base + tid + 256] = __float2half(o1);
    }
    if (dst_f32) {
        dst_f32[base + tid] = o0;
        dst_f32[base + tid + 256] = o1;
    }
}

// Add bias[N] to F32 [T, N] -> F32 (in-place or out) and/or F16 with optional ExactErf GELU
__global__ void add_bias_gelu_f32_kernel(const float* __restrict__ src,
                                         const float* __restrict__ bias,
                                         __half* __restrict__ dst_f16,
                                         float* __restrict__ dst_f32,
                                         int T, int N, bool do_gelu) {
    const size_t total = static_cast<size_t>(T) * N;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int col = static_cast<int>(idx % N);
        float v = src[idx] + bias[col];
        if (do_gelu) v = gelu_erf(v);
        if (dst_f16) dst_f16[idx] = __float2half(v);
        if (dst_f32) dst_f32[idx] = v;
    }
}

// Grouped Conv1D for pos_conv_embed: dst[B, 20, 1024] = src[B, 20, 1024] + ExactErfGELU(conv(src))
// Weight pre-transposed to [1024, 128, 64] F32 (oc, ki, ic).
// Grid: dim3(T=20, C=1024, B), Block: 64 threads (tid = ic)
__global__ void pos_conv_embed_add_f32_kernel(const float* __restrict__ src,
                                              float* __restrict__ dst,
                                              const float* __restrict__ w_ckic,
                                              const float* __restrict__ bias) {
    const int t = static_cast<int>(blockIdx.x);
    const int c = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);  // 0..63 (ic)
    const int g = c >> 6;                           // 0..15

    const float* src_b = src + static_cast<size_t>(b) * kOutTokens * kHidden;
    float* dst_b = dst + static_cast<size_t>(b) * kOutTokens * kHidden;
    const float* w_base = w_ckic + static_cast<size_t>(c) * kPosKernel * kPosGroupC;
    float acc = 0.0f;
    #pragma unroll 4
    for (int it = 0; it < kOutTokens; ++it) {
        const int ki = it - t + kPosPad;  // always in [45, 83]
        acc += src_b[it * kHidden + g * kPosGroupC + tid] * w_base[ki * kPosGroupC + tid];
    }

    // Reduce 64 threads (2 wavefronts of 32 on gfx1151)
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, 32);
    }
    __shared__ float s_wave[2];
    if ((tid & 31) == 0) {
        s_wave[tid >> 5] = acc;
    }
    __syncthreads();

    if (tid == 0) {
        const float v = s_wave[0] + s_wave[1] + bias[c];
        dst_b[t * kHidden + c] = src_b[t * kHidden + c] + gelu_erf(v);
    }
}

// Two-pass LayerNorm over C=1024 (eps=1e-5), Grid: T blocks, Block: 256 threads (4 elements/thread)
__global__ void layernorm_1024_kernel(const float* __restrict__ src,
                                      const float* __restrict__ w,
                                      const float* __restrict__ b,
                                      __half* __restrict__ dst_f16,
                                      float* __restrict__ dst_f32,
                                      int T) {
    const int t = blockIdx.x;
    if (t >= T) return;
    const int tid = threadIdx.x;
    const float* row = src + static_cast<size_t>(t) * kHidden;

    float v[4];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float val = row[tid + k * 256];
        v[k] = val;
        sum += val;
    }

    __shared__ float s_buf[256];
    s_buf[tid] = sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float mean = s_buf[0] * (1.0f / 1024.0f);
    __syncthreads();

    float sq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        v[k] -= mean;
        sq += v[k] * v[k];
    }
    s_buf[tid] = sq;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float var = s_buf[0] * (1.0f / 1024.0f);
    const float inv_std = rsqrtf(var + 1e-5f);

    const size_t base = static_cast<size_t>(t) * kHidden;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int idx = tid + k * 256;
        const float outv = v[k] * inv_std * w[idx] + b[idx];
        if (dst_f16) dst_f16[base + idx] = __float2half(outv);
        if (dst_f32) dst_f32[base + idx] = outv;
    }
}

// Residual add: hidden[t, c] += delta[t, c] + bias[c]
__global__ void residual_add_bias_1024_kernel(float* __restrict__ hidden,
                                              const float* __restrict__ delta,
                                              const float* __restrict__ bias,
                                              int T) {
    const int total = T * kHidden;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int c = idx & 1023;
        hidden[idx] += delta[idx] + bias[c];
    }
}

// Scatter Q [16, B*20, 64] + self Q/K/V [B*16, 20, 64] (Q scaled by 0.125)
__global__ void qkv_scatter_batch_f32_kernel(const float* __restrict__ qkv,
                                               const float* __restrict__ qkv_b,
                                               float* __restrict__ q_pref,
                                               float* __restrict__ q_self,
                                               float* __restrict__ k_self,
                                               float* __restrict__ v_self,
                                               int batch) {
    const int bt_tot = batch * kOutTokens;
    const int total = bt_tot * kHidden;
    for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int>(gridDim.x) * blockDim.x) {
        const int bt = idx >> 10;
        const int b = bt / kOutTokens;
        const int t = bt - b * kOutTokens;
        const int hd = idx & 1023;
        const int h = hd >> 6;
        const int d = hd & 63;

        const float qv = (qkv[bt * (3 * kHidden) + hd] + qkv_b[hd]) * 0.125f;
        const float kv = qkv[bt * (3 * kHidden) + kHidden + hd] + qkv_b[kHidden + hd];
        const float vv = qkv[bt * (3 * kHidden) + 2 * kHidden + hd] + qkv_b[2 * kHidden + hd];

        q_pref[(static_cast<size_t>(h) * bt_tot + bt) * kHeadDim + d] = qv;
        const size_t bh_off = (static_cast<size_t>(b * kHeads + h) * kOutTokens + t) * kHeadDim + d;
        q_self[bh_off] = qv;
        k_self[bh_off] = kv;
        v_self[bh_off] = vv;
    }
}

// Row-wise softmax over split [prefix(980), self(20)] keys
// Grid: dim3(Tq=20, H=16, B), Block: 256 threads
__global__ void softmax_prefix_self_f32_kernel(float* __restrict__ scores_pref,
                                               float* __restrict__ scores_self,
                                               int batch) {
    const int t = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const int b = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const int bt_tot = batch * kOutTokens;
    const int bt = b * kOutTokens + t;
    float* row_pref = scores_pref + (static_cast<size_t>(h) * bt_tot + bt) * kPrefixTokens;
    float* row_self = scores_self + (static_cast<size_t>(b * kHeads + h) * kOutTokens + t) * kOutTokens;

    float v[4];
    float local_max = -1e30f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k * 256;
        if (col < kPrefixTokens) {
            v[k] = row_pref[col];
            local_max = fmaxf(local_max, v[k]);
        } else if (col < kPrefixTokens + kOutTokens) {
            v[k] = row_self[col - kPrefixTokens];
            local_max = fmaxf(local_max, v[k]);
        }
    }

    __shared__ float s_buf[256];
    s_buf[tid] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] = fmaxf(s_buf[tid], s_buf[tid + s]);
        __syncthreads();
    }
    const float max_v = s_buf[0];
    __syncthreads();

    float local_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k * 256;
        if (col < kPrefixTokens + kOutTokens) {
            v[k] = expf(v[k] - max_v);
            local_sum += v[k];
        }
    }
    s_buf[tid] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) s_buf[tid] += s_buf[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / s_buf[0];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int col = tid + k * 256;
        if (col < kPrefixTokens) {
            row_pref[col] = v[k] * inv_sum;
        } else if (col < kPrefixTokens + kOutTokens) {
            row_self[col - kPrefixTokens] = v[k] * inv_sum;
        }
    }
}

// Gather & add split context: ctx_pref [16, B*20, 64] + ctx_self [B*16, 20, 64] -> [B*20, 1024] F16
__global__ void attn_gather_add_batch_kernel(const float* __restrict__ ctx_pref,
                                             const float* __restrict__ ctx_self,
                                             __half* __restrict__ attn_f16,
                                             int batch) {
    const int bt_tot = batch * kOutTokens;
    const int total = bt_tot * kHidden;
    for (int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<int>(gridDim.x) * blockDim.x) {
        const int bt = idx >> 10;
        const int b = bt / kOutTokens;
        const int t = bt - b * kOutTokens;
        const int hd = idx & 1023;
        const int h = hd >> 6;
        const int d = hd & 63;
        const float vp = ctx_pref[(static_cast<size_t>(h) * bt_tot + bt) * kHeadDim + d];
        const float vs = ctx_self[(static_cast<size_t>(b * kHeads + h) * kOutTokens + t) * kHeadDim + d];
        attn_f16[idx] = __float2half(vp + vs);
    }
}

struct LinearW {
    const __half* w = nullptr;
    const float* b = nullptr;
    int out = 0, in = 0;
};

struct LayerNormW {
    const float* w = nullptr;
    const float* b = nullptr;
};

struct EncoderLayerW {
    LayerNormW ln1;
    LinearW qkv_proj, out_proj;
    const float* prefix_k = nullptr;  // [16, 980, 64] F32
    const float* prefix_v = nullptr;  // [16, 980, 64] F32
    LayerNormW ln_final;
    LinearW ffn_in, ffn_out;
};

}  // namespace

struct HaloDittoHubert {
    dittoc::Gemm gemm;
    dittoc::AllocMode alloc_mode = dittoc::parse_alloc_mode();
    hipStream_t stream = nullptr;
    std::vector<void*> owned_weights;
    std::vector<void*> owned_buffers;

    hipGraphExec_t graph_exec_b1 = nullptr;
    hipGraphExec_t graph_exec_b8 = nullptr;
    bool graph_enabled = std::getenv("DITTO_NO_GRAPH") == nullptr;
    bool warmed_b1 = false;
    bool warmed_b8 = false;

    float input_mean = 0.0f;
    float input_std = 1.0f;

    // Weights
    const float* fe_l0_w = nullptr;      // [512, 1, 10] F32
    const float* fe_l0_b = nullptr;      // [512] F32
    const float* fe_w[kFeLayers]{};      // [512, k, 512] F32 for L1..L6
    const float* fe_b[kFeLayers]{};      // [512] F32
    LayerNormW fe_ln[kFeLayers]{};

    LayerNormW feat_proj_ln;
    LinearW feat_proj;
    const float* pos_conv_w = nullptr;   // [1024, 128, 64] F32
    const float* pos_conv_b = nullptr;   // [1024] F32
    EncoderLayerW layers[kEncLayers];
    LayerNormW final_ln;

    // GPU activations sized for kMaxBatch = 8
    float* d_pcm = nullptr;          // [B, 6480] F32
    float* d_fe_f32 = nullptr;       // [B * 1295, 512] F32
    float* d_fe_a = nullptr;         // [B * 1295, 512] F32
    float* d_fe_b = nullptr;         // [B * 647, 512] F32
    float* d_fe_col = nullptr;       // [B * 647, 3 * 512] F32
    __half* d_proj_in = nullptr;     // [B * 20, 512] F16
    float* d_hidden = nullptr;       // [B * 20, 1024] F32
    __half* d_norm_f16 = nullptr;    // [B * 20, 1024] F16
    float* d_qkv = nullptr;          // [B * 20, 3072] F32
    float* d_q_pref = nullptr;       // [16, B * 20, 64] F32
    float* d_q_self = nullptr;       // [B * 16, 20, 64] F32
    float* d_k_self = nullptr;       // [B * 16, 20, 64] F32
    float* d_v_self = nullptr;       // [B * 16, 20, 64] F32
    float* d_scores_pref = nullptr;  // [16, B * 20, 980] F32
    float* d_scores_self = nullptr;  // [B * 16, 20, 20] F32
    float* d_ctx_pref = nullptr;     // [16, B * 20, 64] F32
    float* d_ctx_self = nullptr;     // [B * 16, 20, 64] F32
    __half* d_attn_f16 = nullptr;    // [B * 20, 1024] F16
    float* d_delta = nullptr;        // [B * 20, 1024] F32
    float* d_ffn_h = nullptr;        // [B * 20, 4096] F32
    __half* d_ffn_f16 = nullptr;     // [B * 20, 4096] F16

    template <typename T>
    T* alloc_buf(size_t count) {
        T* p = nullptr;
        HALO_HIP_CHECK(dittoc::halo_gpu_alloc(alloc_mode, reinterpret_cast<void**>(&p), count * sizeof(T)));
        owned_buffers.push_back(p);
        return p;
    }

    template <typename T>
    T* upload_weight_bytes(const void* src, size_t bytes) {
        T* dev = nullptr;
        HALO_HIP_CHECK(dittoc::halo_gpu_alloc(alloc_mode, reinterpret_cast<void**>(&dev), bytes));
        owned_weights.push_back(dev);
        HALO_HIP_CHECK(hipMemcpy(dev, src, bytes, hipMemcpyHostToDevice));
        return dev;
    }

    __half* upload_f16(const HaloStFile& st, const std::string& name) {
        const HaloStTensorMeta* item = st.tensor(name);
        if (item == nullptr) return nullptr;
        const size_t nbytes = static_cast<size_t>(item->off1 - item->off0);
        if (item->dtype == "F16") {
            return upload_weight_bytes<__half>(st.data_base + item->off0, nbytes);
        }
        if (item->dtype == "F32") {
            const size_t n = nbytes / sizeof(float);
            const float* src = reinterpret_cast<const float*>(st.data_base + item->off0);
            std::vector<__half> tmp(n);
            for (size_t i = 0; i < n; ++i) tmp[i] = __float2half(src[i]);
            return upload_weight_bytes<__half>(tmp.data(), n * sizeof(__half));
        }
        return nullptr;
    }

    float* upload_f32(const HaloStFile& st, const std::string& name) {
        const HaloStTensorMeta* item = st.tensor(name);
        if (item == nullptr) return nullptr;
        const size_t nbytes = static_cast<size_t>(item->off1 - item->off0);
        if (item->dtype == "F32") {
            return upload_weight_bytes<float>(st.data_base + item->off0, nbytes);
        }
        if (item->dtype == "F16") {
            const size_t n = nbytes / sizeof(__half);
            const __half* src = reinterpret_cast<const __half*>(st.data_base + item->off0);
            std::vector<float> tmp(n);
            for (size_t i = 0; i < n; ++i) tmp[i] = __half2float(src[i]);
            return upload_weight_bytes<float>(tmp.data(), n * sizeof(float));
        }
        return nullptr;
    }

    bool load_linear(const HaloStFile& st, const std::string& name, LinearW& lw) {
        const std::string wn = "hubert/" + name + ".weight";
        const std::string bn = "hubert/" + name + ".bias";
        const auto* wm = st.tensor(wn);
        if (!wm || wm->shape.size() != 2) {
            std::fprintf(stderr, "ditto hubert: bad linear weight %s\n", wn.c_str());
            return false;
        }
        lw.out = static_cast<int>(wm->shape[0]);
        lw.in = static_cast<int>(wm->shape[1]);
        lw.w = upload_f16(st, wn);
        lw.b = upload_f32(st, bn);
        return lw.w != nullptr && lw.b != nullptr;
    }

    bool load_fused_qkv(const HaloStFile& st, const std::string& attn_prefix, LinearW& lw) {
        const char* names[3] = {"q_proj", "k_proj", "v_proj"};
        const size_t w_slice = static_cast<size_t>(kHidden) * kHidden;
        __half* d_w = nullptr;
        float* d_b = nullptr;
        HALO_HIP_CHECK(dittoc::halo_gpu_alloc(alloc_mode, reinterpret_cast<void**>(&d_w), 3 * w_slice * sizeof(__half)));
        HALO_HIP_CHECK(dittoc::halo_gpu_alloc(alloc_mode, reinterpret_cast<void**>(&d_b), 3 * kHidden * sizeof(float)));
        owned_weights.push_back(d_w);
        owned_weights.push_back(d_b);

        for (int i = 0; i < 3; ++i) {
            const std::string wn = "hubert/" + attn_prefix + "." + names[i] + ".weight";
            const std::string bn = "hubert/" + attn_prefix + "." + names[i] + ".bias";
            const auto* wm = st.tensor(wn);
            const auto* bm = st.tensor(bn);
            if (!wm || wm->dtype != "F16" || wm->shape.size() != 2 ||
                wm->shape[0] != kHidden || wm->shape[1] != kHidden ||
                !bm || bm->dtype != "F32") {
                std::fprintf(stderr, "ditto hubert: bad qkv tensor %s\n", wn.c_str());
                return false;
            }
            HALO_HIP_CHECK(hipMemcpy(d_w + i * w_slice, st.data_base + wm->off0,
                                     w_slice * sizeof(__half), hipMemcpyHostToDevice));
            HALO_HIP_CHECK(hipMemcpy(d_b + i * kHidden, st.data_base + bm->off0,
                                     kHidden * sizeof(float), hipMemcpyHostToDevice));
        }
        lw.w = d_w;
        lw.b = d_b;
        lw.out = 3 * kHidden;
        lw.in = kHidden;
        return true;
    }

    bool load_ln(const HaloStFile& st, const std::string& name, LayerNormW& ln) {
        ln.w = upload_f32(st, "hubert/" + name + ".weight");
        ln.b = upload_f32(st, "hubert/" + name + ".bias");
        return ln.w != nullptr && ln.b != nullptr;
    }

    void run_forward_gpu(int batch) {
        const int t0 = kFeOutT[0];
        const int bt0 = batch * t0;
        const int bt_tot = batch * kOutTokens;

        // 1. Feature Extractor (L0 direct F32 + L1..L6 hipBLASLt F32)
        conv1d_l0_f32_kernel<<<dim3(t0, batch), 256, 0, stream>>>(d_pcm, fe_l0_w, fe_l0_b, d_fe_f32, t0);
        bias_ln512_act_kernel<<<bt0, 256, 0, stream>>>(
            d_fe_f32, nullptr, fe_ln[0].w, fe_ln[0].b, nullptr, d_fe_a, bt0, true);

        float* cur_fe = d_fe_a;
        float* nxt_fe = d_fe_b;
        for (int i = 1; i < kFeLayers; ++i) {
            const int in_T = kFeOutT[i - 1];
            const int out_T = kFeOutT[i];
            const int bt_out = batch * out_T;
            const int K = kFeKernel[i];
            im2col_1d_btc_s2_f32_kernel<<<grid_for(static_cast<size_t>(bt_out) * K * kFeC), 256, 0, stream>>>(
                cur_fe, d_fe_col, batch, in_T, out_T, K);
            gemm.run_linear_f32_f32(d_fe_col, fe_w[i], d_fe_f32, bt_out, kFeC, K * kFeC, stream);
            bias_ln512_act_kernel<<<bt_out, 256, 0, stream>>>(
                d_fe_f32, fe_b[i], fe_ln[i].w, fe_ln[i].b, nullptr, nxt_fe, bt_out, true);
            std::swap(cur_fe, nxt_fe);
        }

        // 2. Feature Projection (LN 512 -> Linear 512->1024 -> d_delta)
        bias_ln512_act_kernel<<<bt_tot, 256, 0, stream>>>(
            cur_fe, nullptr, feat_proj_ln.w, feat_proj_ln.b, d_proj_in, nullptr, bt_tot, false);
        gemm.run_linear_f32(d_proj_in, feat_proj.w, d_delta, bt_tot, kHidden, kFeC, stream);
        add_bias_gelu_f32_kernel<<<grid_for(static_cast<size_t>(bt_tot) * kHidden), 256, 0, stream>>>(
            d_delta, feat_proj.b, nullptr, d_delta, bt_tot, kHidden, false);

        // 3. Grouped Positional Conv Embedding (16 groups, k=128, pad=64) + residual -> d_hidden
        pos_conv_embed_add_f32_kernel<<<dim3(kOutTokens, kHidden, batch), kPosGroupC, 0, stream>>>(
            d_delta, d_hidden, pos_conv_w, pos_conv_b);

        // 4. 24 PreNorm Transformer Encoder Layers with compact shared 980-token KV prefix
        for (int i = 0; i < kEncLayers; ++i) {
            const auto& l = layers[i];
            layernorm_1024_kernel<<<bt_tot, 256, 0, stream>>>(
                d_hidden, l.ln1.w, l.ln1.b, d_norm_f16, nullptr, bt_tot);

            gemm.run_linear_f32(d_norm_f16, l.qkv_proj.w, d_qkv, bt_tot, 3 * kHidden, kHidden, stream);

            qkv_scatter_batch_f32_kernel<<<grid_for(static_cast<size_t>(bt_tot) * kHidden), 256, 0, stream>>>(
                d_qkv, l.qkv_proj.b, d_q_pref, d_q_self, d_k_self, d_v_self, batch);
            gemm.run_batched_f32(d_q_pref, l.prefix_k, d_scores_pref,
                                 kHeads, bt_tot, kPrefixTokens, kHeadDim, true,
                                 static_cast<int64_t>(bt_tot) * kHeadDim,
                                 static_cast<int64_t>(kPrefixTokens) * kHeadDim,
                                 static_cast<int64_t>(bt_tot) * kPrefixTokens, stream);
            gemm.run_batched_f32(d_q_self, d_k_self, d_scores_self,
                                 batch * kHeads, kOutTokens, kOutTokens, kHeadDim, true,
                                 kOutTokens * kHeadDim, kOutTokens * kHeadDim, kOutTokens * kOutTokens, stream);
            softmax_prefix_self_f32_kernel<<<dim3(kOutTokens, kHeads, batch), 256, 0, stream>>>(
                d_scores_pref, d_scores_self, batch);
            gemm.run_batched_f32(d_scores_pref, l.prefix_v, d_ctx_pref,
                                 kHeads, bt_tot, kHeadDim, kPrefixTokens, false,
                                 static_cast<int64_t>(bt_tot) * kPrefixTokens,
                                 static_cast<int64_t>(kPrefixTokens) * kHeadDim,
                                 static_cast<int64_t>(bt_tot) * kHeadDim, stream);
            gemm.run_batched_f32(d_scores_self, d_v_self, d_ctx_self,
                                 batch * kHeads, kOutTokens, kHeadDim, kOutTokens, false,
                                 kOutTokens * kOutTokens, kOutTokens * kHeadDim, kOutTokens * kHeadDim, stream);
            attn_gather_add_batch_kernel<<<grid_for(static_cast<size_t>(bt_tot) * kHidden), 256, 0, stream>>>(
                d_ctx_pref, d_ctx_self, d_attn_f16, batch);

            gemm.run_linear_f32(d_attn_f16, l.out_proj.w, d_delta, bt_tot, kHidden, kHidden, stream);
            residual_add_bias_1024_kernel<<<grid_for(static_cast<size_t>(bt_tot) * kHidden), 256, 0, stream>>>(
                d_hidden, d_delta, l.out_proj.b, bt_tot);

            layernorm_1024_kernel<<<bt_tot, 256, 0, stream>>>(
                d_hidden, l.ln_final.w, l.ln_final.b, d_norm_f16, nullptr, bt_tot);
            gemm.run_linear_f32(d_norm_f16, l.ffn_in.w, d_ffn_h, bt_tot, kFfn, kHidden, stream);
            add_bias_gelu_f32_kernel<<<grid_for(static_cast<size_t>(bt_tot) * kFfn), 256, 0, stream>>>(
                d_ffn_h, l.ffn_in.b, d_ffn_f16, nullptr, bt_tot, kFfn, true);
            gemm.run_linear_f32(d_ffn_f16, l.ffn_out.w, d_delta, bt_tot, kHidden, kFfn, stream);
            residual_add_bias_1024_kernel<<<grid_for(static_cast<size_t>(bt_tot) * kHidden), 256, 0, stream>>>(
                d_hidden, d_delta, l.ffn_out.b, bt_tot);
        }

        // 5. Final LayerNorm
        layernorm_1024_kernel<<<bt_tot, 256, 0, stream>>>(
            d_hidden, final_ln.w, final_ln.b, nullptr, d_hidden, bt_tot);
    }

    ~HaloDittoHubert() {
        if (graph_exec_b1 != nullptr) hipGraphExecDestroy(graph_exec_b1);
        if (graph_exec_b8 != nullptr) hipGraphExecDestroy(graph_exec_b8);
        if (stream != nullptr) hipStreamDestroy(stream);
        for (void* p : owned_buffers) dittoc::halo_gpu_free(alloc_mode, p);
        for (void* p : owned_weights) dittoc::halo_gpu_free(alloc_mode, p);
        gemm.destroy();
    }
};

extern "C" {

HaloDittoHubert* halo_ditto_hubert_create(const char* hubert_safetensors_path) {
    HaloStFile st;
    if (!st.open_file(hubert_safetensors_path)) {
        std::fprintf(stderr, "ditto hubert: failed to open %s\n",
                     hubert_safetensors_path ? hubert_safetensors_path : "(null)");
        return nullptr;
    }

    auto* h = new HaloDittoHubert();
    if (!h->gemm.init() || hipStreamCreateWithFlags(&h->stream, hipStreamNonBlocking) != hipSuccess) {
        delete h;
        return nullptr;
    }

    bool ok = true;
    ok = ok && st.copy_host("hubert/input.mean", &h->input_mean, sizeof(float));
    ok = ok && st.copy_host("hubert/input.std", &h->input_std, sizeof(float));

    // L0
    h->fe_l0_w = h->upload_f32(st, "hubert/feature_extractor.conv_layers.0.conv.weight");
    h->fe_l0_b = h->upload_f32(st, "hubert/feature_extractor.conv_layers.0.conv.bias");
    ok = ok && h->fe_l0_w && h->fe_l0_b;
    ok = ok && h->load_ln(st, "feature_extractor.conv_layers.0.layer_norm", h->fe_ln[0]);

    // L1..L6: transpose weight [512, 512, K] F32 -> [512, K, 512] F32
    for (int i = 1; i < kFeLayers && ok; ++i) {
        const std::string p = "feature_extractor.conv_layers." + std::to_string(i);
        const std::string wn = "hubert/" + p + ".conv.weight";
        const auto* wm = st.tensor(wn);
        const int K = kFeKernel[i];
        if (!wm || wm->dtype != "F32" || wm->shape.size() != 3 ||
            wm->shape[0] != kFeC || wm->shape[1] != kFeC || wm->shape[2] != K) {
            std::fprintf(stderr, "ditto hubert: bad fe weight %s\n", wn.c_str());
            ok = false;
            break;
        }
        std::vector<float> host_f32(static_cast<size_t>(kFeC) * kFeC * K);
        ok = ok && st.copy_host(wn, host_f32.data(), host_f32.size() * sizeof(float));
        std::vector<float> trans_f32(host_f32.size());
        for (int oc = 0; oc < kFeC; ++oc) {
            for (int ic = 0; ic < kFeC; ++ic) {
                for (int ki = 0; ki < K; ++ki) {
                    trans_f32[(oc * K + ki) * kFeC + ic] =
                        host_f32[(oc * kFeC + ic) * K + ki];
                }
            }
        }
        h->fe_w[i] = h->upload_weight_bytes<float>(trans_f32.data(), trans_f32.size() * sizeof(float));
        h->fe_b[i] = h->upload_f32(st, "hubert/" + p + ".conv.bias");
        ok = ok && h->fe_b[i] && h->load_ln(st, p + ".layer_norm", h->fe_ln[i]);
    }

    ok = ok && h->load_ln(st, "feature_projection.layer_norm", h->feat_proj_ln);
    ok = ok && h->load_linear(st, "feature_projection.projection", h->feat_proj);

    // pos_conv_embed: transpose [1024, 64, 128] F32 -> [1024, 128, 64] F32
    {
        const std::string wn = "hubert/encoder.pos_conv_embed.conv.weight";
        const auto* wm = st.tensor(wn);
        if (!wm || wm->dtype != "F32" || wm->shape.size() != 3 ||
            wm->shape[0] != kHidden || wm->shape[1] != kPosGroupC || wm->shape[2] != kPosKernel) {
            std::fprintf(stderr, "ditto hubert: bad pos_conv weight\n");
            ok = false;
        } else {
            std::vector<float> raw(static_cast<size_t>(kHidden) * kPosGroupC * kPosKernel);
            std::vector<float> trans(raw.size());
            ok = ok && st.copy_host(wn, raw.data(), raw.size() * sizeof(float));
            for (int c = 0; c < kHidden; ++c) {
                for (int ic = 0; ic < kPosGroupC; ++ic) {
                    for (int ki = 0; ki < kPosKernel; ++ki) {
                        trans[(static_cast<size_t>(c) * kPosKernel + ki) * kPosGroupC + ic] =
                            raw[(static_cast<size_t>(c) * kPosGroupC + ic) * kPosKernel + ki];
                    }
                }
            }
            h->pos_conv_w = h->upload_weight_bytes<float>(trans.data(), trans.size() * sizeof(float));
            h->pos_conv_b = h->upload_f32(st, "hubert/encoder.pos_conv_embed.conv.bias");
            ok = ok && h->pos_conv_b;
        }
    }

    for (int i = 0; i < kEncLayers && ok; ++i) {
        const std::string p = "encoder.layers." + std::to_string(i);
        auto& l = h->layers[i];
        ok = ok && h->load_ln(st, p + ".layer_norm", l.ln1);
        ok = ok && h->load_fused_qkv(st, p + ".attention", l.qkv_proj);
        ok = ok && h->load_linear(st, p + ".attention.out_proj", l.out_proj);
        {
            const std::string pkn = "hubert/" + p + ".attention.prefix_key";
            const std::string pvn = "hubert/" + p + ".attention.prefix_value";
            const auto* pkm = st.tensor(pkn);
            const auto* pvm = st.tensor(pvn);
            const size_t src_bytes = static_cast<size_t>(kHeads) * kPrefixTokens * kHeadDim * sizeof(float);
            if (!pkm || !pvm || pkm->dtype != "F32" || pvm->dtype != "F32" ||
                pkm->off1 - pkm->off0 != src_bytes || pvm->off1 - pvm->off0 != src_bytes) {
                std::fprintf(stderr, "ditto hubert: bad prefix kv in layer %d\n", i);
                ok = false;
                break;
            }
            l.prefix_k = h->upload_f32(st, pkn);
            l.prefix_v = h->upload_f32(st, pvn);
            ok = ok && l.prefix_k && l.prefix_v;
        }
        ok = ok && h->load_ln(st, p + ".final_layer_norm", l.ln_final);
        ok = ok && h->load_linear(st, p + ".feed_forward.intermediate_dense", l.ffn_in);
        ok = ok && h->load_linear(st, p + ".feed_forward.output_dense", l.ffn_out);
    }

    ok = ok && h->load_ln(st, "encoder.layer_norm", h->final_ln);
    if (!ok) {
        delete h;
        return nullptr;
    }

    h->d_pcm = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kInSamples);
    h->d_fe_f32 = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kFeOutT[0] * kFeC);
    h->d_fe_a = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kFeOutT[0] * kFeC);
    h->d_fe_b = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kFeOutT[1] * kFeC);
    h->d_fe_col = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kFeOutT[1] * 3 * kFeC);
    h->d_proj_in = h->alloc_buf<__half>(static_cast<size_t>(kMaxBatch) * kOutTokens * kFeC);
    h->d_hidden = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kOutTokens * kHidden);
    h->d_norm_f16 = h->alloc_buf<__half>(static_cast<size_t>(kMaxBatch) * kOutTokens * kHidden);
    h->d_qkv = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kOutTokens * 3 * kHidden);
    h->d_q_pref = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kHeadDim);
    h->d_q_self = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kHeadDim);
    h->d_k_self = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kHeadDim);
    h->d_v_self = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kHeadDim);
    h->d_scores_pref = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kPrefixTokens);
    h->d_scores_self = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kOutTokens);
    h->d_ctx_pref = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kHeadDim);
    h->d_ctx_self = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kHeads * kOutTokens * kHeadDim);
    h->d_attn_f16 = h->alloc_buf<__half>(static_cast<size_t>(kMaxBatch) * kOutTokens * kHidden);
    h->d_delta = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kOutTokens * kHidden);
    h->d_ffn_h = h->alloc_buf<float>(static_cast<size_t>(kMaxBatch) * kOutTokens * kFfn);
    h->d_ffn_f16 = h->alloc_buf<__half>(static_cast<size_t>(kMaxBatch) * kOutTokens * kFfn);

    std::fprintf(stderr, "[hubert] alloc_mode=%s\n", dittoc::alloc_mode_name(h->alloc_mode));

    return h;
}

void halo_ditto_hubert_destroy(HaloDittoHubert* h) {
    delete h;
}

int halo_ditto_hubert_uses_graph(const HaloDittoHubert* h) {
    return (h != nullptr && (h->graph_exec_b1 != nullptr || h->graph_exec_b8 != nullptr)) ? 1 : 0;
}

void halo_ditto_hubert_input_norm(const HaloDittoHubert* h, float* out_mean, float* out_std) {
    if (!h) return;
    if (out_mean) *out_mean = h->input_mean;
    if (out_std) *out_std = h->input_std;
}

int halo_ditto_hubert_encode_batch(HaloDittoHubert* h, const float* norm_pcm_bx6480,
                                   int batch, float* out_bx20x1024) {
    if (!h || !norm_pcm_bx6480 || !out_bx20x1024 || batch < 1 || batch > kMaxBatch) return -1;

    HALO_HIP_CHECK(hipMemcpyAsync(h->d_pcm, norm_pcm_bx6480,
                                  static_cast<size_t>(batch) * kInSamples * sizeof(float),
                                  hipMemcpyHostToDevice, h->stream));

    if (batch == 1 || batch == kMaxBatch) {
        bool& warmed = (batch == 1) ? h->warmed_b1 : h->warmed_b8;
        hipGraphExec_t& gexec = (batch == 1) ? h->graph_exec_b1 : h->graph_exec_b8;
        if (!warmed) {
            h->run_forward_gpu(batch);
            HALO_HIP_CHECK(hipStreamSynchronize(h->stream));
            warmed = true;
            if (h->graph_enabled) {
                hipGraph_t graph = nullptr;
                if (hipStreamBeginCapture(h->stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    h->run_forward_gpu(batch);
                    if (hipStreamEndCapture(h->stream, &graph) == hipSuccess && graph != nullptr) {
                        if (hipGraphInstantiate(&gexec, graph, nullptr, nullptr, 0) != hipSuccess) {
                            gexec = nullptr;
                        }
                        hipGraphDestroy(graph);
                    }
                }
                if (gexec != nullptr) {
                    HALO_HIP_CHECK(hipGraphLaunch(gexec, h->stream));
                }
            }
        } else if (gexec != nullptr) {
            HALO_HIP_CHECK(hipGraphLaunch(gexec, h->stream));
        } else {
            h->run_forward_gpu(batch);
        }
    } else {
        h->run_forward_gpu(batch);
    }

    HALO_HIP_CHECK(hipMemcpyAsync(out_bx20x1024, h->d_hidden,
                                  static_cast<size_t>(batch) * kOutTokens * kHidden * sizeof(float),
                                  hipMemcpyDeviceToHost, h->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(h->stream));
    return 0;
}

int halo_ditto_hubert_encode(HaloDittoHubert* h, const float* norm_pcm_6480, float* out_20x1024) {
    return halo_ditto_hubert_encode_batch(h, norm_pcm_6480, 1, out_20x1024);
}

}  // extern "C"
