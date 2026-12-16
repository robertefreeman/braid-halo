#include "halo_ditto.h"
#include "ditto_common.h"
#include "safetensors_io.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kFrames = 80;
constexpr int kMemFrames = 82;
constexpr int kMotionDim = 265;
constexpr int kHidden = 512;
constexpr int kFfn = 1024;
constexpr int kHeads = 8;
constexpr int kHeadDim = 64;
constexpr int kLayers = 8;
constexpr int kAudioDim = 1103;
constexpr int kTimeSteps = 1000;
constexpr int kFilmSlots = kLayers * 3;
constexpr int kFilmDim = 2 * kHidden;
constexpr int kAllFilmOut = kFilmSlots * kFilmDim;

inline dim3 grid_for(size_t n, int block = 256) {
    const size_t blocks = (n + block - 1) / block;
    return dim3(static_cast<unsigned int>(blocks > 65535 ? 65535 : (blocks == 0 ? 1 : blocks)));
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

struct CondEncoderLayerW {
    LayerNormW norm1, norm2;
    LinearW in_proj, out_proj;
    LinearW lin1, lin2;
};

struct SeqDecoderLayerW {
    LayerNormW norm1, norm2, norm3;
    LinearW sa_in_proj, sa_out_proj;
    LinearW ca_in_proj, ca_out_proj;
    LinearW lin1, lin2;
};

// Fused LayerNorm over last dim C=512 -> optional mode-0 RoPE F16 and/or unrotated F16.
// 1 block of 256 threads per row (M rows, sequence length T for RoPE position = row % T).
// Each thread owns adjacent pair (2*tid, 2*tid+1) in registers for zero-shuffle RoPE.
template <bool DoRot, bool DoRaw>
__global__ void layernorm_512_fused_f16_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    [[maybe_unused]] __half* __restrict__ out_rot_f16,
    [[maybe_unused]] __half* __restrict__ out_raw_f16,
    [[maybe_unused]] int T,
    int M) {
    const int row = blockIdx.x;
    if (row >= M) return;
    const float* xr = x + static_cast<size_t>(row) * kHidden;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    const int tid = threadIdx.x;
    const int c0 = tid * 2;
    const int c1 = c0 + 1;
    const float v0 = xr[c0];
    const float v1 = xr[c1];
    s_sum[tid] = v0 + v1;
    s_sq[tid] = v0 * v0 + v1 * v1;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    const float mean = s_sum[0] * (1.0f / 512.0f);
    const float var = fmaxf(0.0f, s_sq[0] * (1.0f / 512.0f) - mean * mean);
    const float inv_std = rsqrtf(var + 1e-5f);
    const float y0 = (v0 - mean) * inv_std * w[c0] + b[c0];
    const float y1 = (v1 - mean) * inv_std * w[c1] + b[c1];

    const size_t base = static_cast<size_t>(row) * kHidden;
    if constexpr (DoRaw) {
        out_raw_f16[base + c0] = __float2half(y0);
        out_raw_f16[base + c1] = __float2half(y1);
    }
    if constexpr (DoRot) {
        const int pos = row % T;
        const float freq = powf(10000.0f, -static_cast<float>(c0) / 512.0f);
        const float angle = static_cast<float>(pos) * freq;
        const float c = cosf(angle);
        const float s = sinf(angle);
        out_rot_f16[base + c0] = __float2half(y0 * c - y1 * s);
        out_rot_f16[base + c1] = __float2half(y0 * s + y1 * c);
    }
}

// Add bias[N] to F32 [M, N] and optionally convert to F16
__global__ void add_bias_f32_to_f16_kernel(const float* __restrict__ src, const float* __restrict__ bias,
                                           __half* __restrict__ dst_f16, float* __restrict__ dst_f32,
                                           int M, int N, int act_mode) {
    const size_t total = static_cast<size_t>(M) * N;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int col = static_cast<int>(idx % N);
        float v = src[idx] + (bias ? bias[col] : 0.0f);
        if (act_mode == 1) {
            // Mish: x * tanh(softplus(x))
            const float sp = v > 20.0f ? v : log1pf(expf(v));
            v = v * tanhf(sp);
        } else if (act_mode == 2) {
            // SiLU
            v = v / (1.0f + expf(-v));
        } else if (act_mode == 3) {
            // ExactErf GELU
            v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        }
        if (dst_f16) dst_f16[idx] = __float2half(v);
        if (dst_f32) dst_f32[idx] = v;
    }
}

// Multihead attention: Q[B, Tq, 512] (stride q_stride), K[B, Tk, 512] (stride k_stride),
// V[B, Tk, 512] (stride 512) (with biases) -> out[B, Tq, 512] (F16)
// Grid: (Tq, B * 8 heads), Block: 128 threads (each thread handles 1 key or cooperative reduction over Tk<=82)
__global__ void lmdm_mha_f32_to_f16_kernel(
    const float* __restrict__ Q, const float* __restrict__ K, const float* __restrict__ V,
    const float* __restrict__ bq, const float* __restrict__ bk, const float* __restrict__ bv,
    __half* __restrict__ out, int B, int Tq, int Tk, int q_stride, int k_stride) {
    const int tq = blockIdx.x;
    const int bh = blockIdx.y;
    const int b = bh / kHeads;
    const int h = bh % kHeads;
    if (b >= B || tq >= Tq) return;

    const int tid = threadIdx.x;  // 0..127 (Tk <= 82)
    __shared__ float s_q[64];
    __shared__ float s_scores[96];
    __shared__ float s_sum;

    const int h_off = h * kHeadDim;
    if (tid < 64) {
        s_q[tid] = Q[(static_cast<size_t>(b) * Tq + tq) * q_stride + h_off + tid] + bq[h_off + tid];
    }
    __syncthreads();

    float score = -1e30f;
    if (tid < Tk) {
        const float* k_ptr = K + (static_cast<size_t>(b) * Tk + tid) * k_stride + h_off;
        const float* bk_ptr = bk + h_off;
        float dot = 0.0f;
        for (int d = 0; d < 64; ++d) {
            dot += s_q[d] * (k_ptr[d] + bk_ptr[d]);
        }
        score = dot * 0.125f;  // 1/sqrt(64)
    }
    if (tid < 96) s_scores[tid] = score;
    __syncthreads();

    if (tid == 0) {
        float m = -1e30f;
        for (int k = 0; k < Tk; ++k) m = fmaxf(m, s_scores[k]);
        float sum_e = 0.0f;
        for (int k = 0; k < Tk; ++k) {
            s_scores[k] = expf(s_scores[k] - m);
            sum_e += s_scores[k];
        }
        s_sum = 1.0f / sum_e;
    }
    __syncthreads();

    if (tid < 64) {
        const float inv = s_sum;
        const float bv_d = bv[h_off + tid];
        float acc = 0.0f;
        for (int k = 0; k < Tk; ++k) {
            const float v_val = V[(static_cast<size_t>(b) * Tk + k) * kHidden + h_off + tid] + bv_d;
            acc += (s_scores[k] * inv) * v_val;
        }
        out[(static_cast<size_t>(b) * Tq + tq) * kHidden + h_off + tid] = __float2half(acc);
    }
}

// Residual add after linear out_proj (no FiLM, for cond_encoder)
__global__ void residual_add_bias_f32_kernel(float* __restrict__ x, const float* __restrict__ delta,
                                             const float* __restrict__ bias, int M, int N) {
    const size_t total = static_cast<size_t>(M) * N;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int col = static_cast<int>(idx % N);
        x[idx] += delta[idx] + bias[col];
    }
}

// Mean over T=80 frames -> [512] F32
__global__ void mean_pool_80_512_kernel(const float* __restrict__ src, float* __restrict__ dst) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= kHidden) return;
    float sum = 0.0f;
    for (int t = 0; t < kFrames; ++t) sum += src[t * kHidden + c];
    dst[c] = sum * (1.0f / static_cast<float>(kFrames));
}

// Build CFG-batched time_b [2, 512] and memory_raw [2, 82, 512]
// time_both_proj / time_both_bias: [0..512) = to_time_cond, [512..1536) = to_time_tokens
__global__ void assemble_time_and_memory_kernel(
    const float* __restrict__ time_both_proj,   // [1536]
    const float* __restrict__ time_both_bias,   // [1536]
    const float* __restrict__ null_cond_hidden, // [512]
    const float* __restrict__ cond_hidden,      // [512]
    const float* __restrict__ null_cond_embed,  // [80, 512]
    const float* __restrict__ cond_seq,         // [80, 512]
    __half* __restrict__ time_b_mish_f16,       // [2, 512]
    float* __restrict__ mem_raw) {              // [2, 82, 512]
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    // 1. time_b_mish_f16 [2, 512]
    if (tid < 1024) {
        const int b = tid >> 9;
        const int c = tid & 511;
        const float ch = (b == 0) ? null_cond_hidden[c] : cond_hidden[c];
        const float t = time_both_proj[c] + time_both_bias[c] + ch;
        const float sp = t > 20.0f ? t : log1pf(expf(t));
        time_b_mish_f16[tid] = __float2half(t * tanhf(sp));
    }
    // 2. mem_raw [2, 82, 512]
    const int total_mem = 2 * kMemFrames * kHidden;
    for (int idx = tid; idx < total_mem; idx += gridDim.x * blockDim.x) {
        const int c = idx & 511;
        const int bt = idx >> 9;
        const int b = bt / kMemFrames;
        const int t = bt % kMemFrames;
        if (t < kFrames) {
            const float* src = (b == 0) ? null_cond_embed : cond_seq;
            mem_raw[idx] = src[t * kHidden + c];
        } else {
            const int tok = t - kFrames;  // 0 or 1
            const int off = kHidden + tok * kHidden + c;
            mem_raw[idx] = time_both_proj[off] + time_both_bias[off];
        }
    }
}

// Build input_projection input [2, 80, 530] F16 from noise[80, 265] and initial[265]
__global__ void build_lmdm_input_f16_kernel(const float* __restrict__ noise,
                                            const float* __restrict__ initial,
                                            __half* __restrict__ out) {
    const int total = 2 * kFrames * 530;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int c = idx % 530;
        const int bt = idx / 530;
        const int t = bt % kFrames;
        const float v = (c < kMotionDim) ? noise[t * kMotionDim + c] : initial[c - kMotionDim];
        out[idx] = __float2half(v);
    }
}

// Apply FiLM + residual: x[b, t, c] += (delta[b, t, c] + delta_b[c]) * (1 + fp[c] + film_b[c])
//                                       + (fp[512+c] + film_b[512+c])
// where fp = film_base + b * film_batch_stride (film_base already includes layer_slot_offset).
__global__ void film_residual_f32_kernel(float* __restrict__ x,
                                         const float* __restrict__ delta, const float* __restrict__ delta_b,
                                         const float* __restrict__ film_base, int film_batch_stride,
                                         const float* __restrict__ film_b, int T) {
    const int total = 2 * T * kHidden;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int c = idx & 511;
        const int bt = idx >> 9;
        const int b = bt / T;
        const float* fp = film_base + static_cast<size_t>(b) * film_batch_stride;
        const float scale = 1.0f + fp[c] + film_b[c];
        const float shift = fp[512 + c] + film_b[512 + c];
        const float d = delta[idx] + delta_b[c];
        x[idx] += d * scale + shift;
    }
}

// CFG combine + DDIM step update on noise[80, 265]
__global__ void cfg_ddim_step_kernel(float* __restrict__ noise,
                                     const float* __restrict__ pred_b2,
                                     const float* __restrict__ pred_bias,
                                     const float* __restrict__ coeffs,  // [5]: c0, c1, c2, c3, c4
                                     const float* __restrict__ step_noise,
                                     float guidance) {
    const int total = kFrames * kMotionDim;
    const float c0 = coeffs[0], c1 = coeffs[1], c2 = coeffs[2], c3 = coeffs[3], c4 = coeffs[4];
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += gridDim.x * blockDim.x) {
        const int col = idx % kMotionDim;
        const float b = pred_bias[col];
        const float uncond = pred_b2[idx] + b;
        const float cond = pred_b2[total + idx] + b;
        const float pred = uncond + guidance * (cond - uncond);
        const float cur_x = noise[idx];
        const float est_eps = cur_x * c1 - pred / c2;
        noise[idx] = pred * c0 + est_eps * c3 + step_noise[idx] * c4;
    }
}

void compute_timestep_embedding(float time, float* out) {
    constexpr int half = kHidden / 2;
    const float log_10000 = std::log(10000.0f);
    for (int i = 0; i < half; ++i) {
        const float angle = time * std::exp(-static_cast<float>(i) * log_10000 / static_cast<float>(half - 1));
        out[i] = std::sin(angle);
        out[i + half] = std::cos(angle);
    }
}

bool append_st_f16(const HaloStFile& st, const std::string& name, std::vector<__half>& dst,
                   int expected_out, int expected_in) {
    const auto* item = st.tensor(name);
    if (!item || item->shape.size() != 2 ||
        item->shape[0] != static_cast<int64_t>(expected_out) ||
        item->shape[1] != static_cast<int64_t>(expected_in)) {
        std::fprintf(stderr, "ditto lmdm: bad linear weight %s\n", name.c_str());
        return false;
    }
    const size_t n = static_cast<size_t>(expected_out) * static_cast<size_t>(expected_in);
    const size_t bytes = static_cast<size_t>(item->off1 - item->off0);
    const uint8_t* raw = st.data_base + item->off0;
    if (item->dtype == "F16" && bytes == n * sizeof(__half)) {
        const auto* src = reinterpret_cast<const __half*>(raw);
        dst.insert(dst.end(), src, src + n);
        return true;
    }
    if (item->dtype == "F32" && bytes == n * sizeof(float)) {
        const auto* src = reinterpret_cast<const float*>(raw);
        const size_t old_sz = dst.size();
        dst.resize(old_sz + n);
        for (size_t i = 0; i < n; ++i) dst[old_sz + i] = __float2half(src[i]);
        return true;
    }
    std::fprintf(stderr, "ditto lmdm: bad dtype/size for %s\n", name.c_str());
    return false;
}

bool append_st_f32(const HaloStFile& st, const std::string& name, std::vector<float>& dst,
                   int expected_len) {
    const auto* item = st.tensor(name);
    if (!item || item->shape.size() != 1 || item->shape[0] != static_cast<int64_t>(expected_len)) {
        std::fprintf(stderr, "ditto lmdm: bad linear bias %s\n", name.c_str());
        return false;
    }
    const size_t n = static_cast<size_t>(expected_len);
    const size_t bytes = static_cast<size_t>(item->off1 - item->off0);
    const uint8_t* raw = st.data_base + item->off0;
    if (item->dtype == "F32" && bytes == n * sizeof(float)) {
        const auto* src = reinterpret_cast<const float*>(raw);
        dst.insert(dst.end(), src, src + n);
        return true;
    }
    if (item->dtype == "F16" && bytes == n * sizeof(__half)) {
        const auto* src = reinterpret_cast<const __half*>(raw);
        const size_t old_sz = dst.size();
        dst.resize(old_sz + n);
        for (size_t i = 0; i < n; ++i) dst[old_sz + i] = __half2float(src[i]);
        return true;
    }
    std::fprintf(stderr, "ditto lmdm: bad dtype/size for %s\n", name.c_str());
    return false;
}

}  // namespace

struct HaloDittoLmdm {
    dittoc::Gemm gemm;
    dittoc::AllocMode alloc_mode = dittoc::parse_alloc_mode();
    hipStream_t stream = nullptr;
    std::vector<void*> owned_weights;
    std::vector<void*> owned_buffers;

    hipGraphExec_t full50_graph = nullptr;
    hipGraphExec_t step_graph = nullptr;
    bool graph_enabled = std::getenv("DITTO_NO_GRAPH") == nullptr;
    bool full50_warmed = false;
    bool step_graph_warmed = false;

    // Weights
    LinearW cond_proj;
    CondEncoderLayerW cond_enc[2];
    LayerNormW non_attn_norm;
    LinearW non_attn_1, non_attn_3;
    const float* null_cond_embed = nullptr;   // [80, 512] F32
    const float* null_cond_hidden = nullptr;  // [512] F32
    LinearW time_mlp, to_time_both;
    LayerNormW norm_cond;
    LinearW input_proj, final_layer;
    LinearW all_film;                         // [24576, 512] (8 layers x 3 FiLM slots x 1024)
    SeqDecoderLayerW dec_layers[kLayers];
    std::vector<float> alphas, recip, recip_m1;

    // GPU activations & buffers
    float* d_audio = nullptr;             // [80, 1103] F32
    __half* d_audio_f16 = nullptr;        // [80, 1103] F16
    float* d_cond_seq = nullptr;          // [80, 512] F32
    float* d_cond_hidden = nullptr;       // [512] F32
    float* d_initial = nullptr;           // [265] F32
    float* d_noise = nullptr;             // [80, 265] F32

    // Staged per-step buffers (for up to kTimeSteps steps)
    __half* d_all_time_emb = nullptr;     // [steps, 512] F16
    float* d_all_coeffs = nullptr;        // [steps, 5] F32
    float* d_all_step_noise = nullptr;    // [steps, 80*265] F32
    __half* d_cur_time_emb = nullptr;     // [512] F16
    float* d_cur_coeffs = nullptr;        // [5] F32
    float* d_cur_step_noise = nullptr;    // [80*265] F32
    float full50_guidance_val = 2.0f;
    float d_guidance_val = 2.0f;

    // Step working buffers (CFG B=2)
    float* d_t_hidden_f32 = nullptr;      // [2048]
    __half* d_t_hidden_f16 = nullptr;     // [2048]
    float* d_time_both_p = nullptr;       // [1536]
    __half* d_time_b_f16 = nullptr;       // [2, 512]
    float* d_mem_raw = nullptr;           // [2, 82, 512]
    __half* d_mem_f16 = nullptr;          // [2, 82, 512]
    __half* d_mem_rot_f16 = nullptr;      // [2, 82, 512]
    __half* d_in_proj_f16 = nullptr;      // [2, 80, 530]
    float* d_x = nullptr;                 // [2, 80, 512]
    float* d_norm = nullptr;              // [512] (for mean_pool -> non_attn_norm)
    __half* d_norm_f16 = nullptr;         // [2, 80, 512]
    __half* d_q_rot_f16 = nullptr;        // [2, 80, 512]
    float* d_qk = nullptr;                // [2, 80, 1024] (SA Q+K fused, or CA Q [2, 80, 512])
    float* d_k = nullptr;                 // [2, 82, 512]
    float* d_v = nullptr;                 // [2, 82, 512]
    __half* d_attn_f16 = nullptr;         // [2, 80, 512]
    float* d_delta = nullptr;             // [2, 80, 512]
    float* d_all_film = nullptr;          // [2, 24576]
    float* d_ffn_h = nullptr;             // [2, 80, 1024]
    __half* d_ffn_h_f16 = nullptr;        // [2, 80, 1024]
    float* d_pred = nullptr;              // [2, 80, 265]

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
        const std::string wn = "lmdm/" + name + ".weight";
        const std::string bn = "lmdm/" + name + ".bias";
        const auto* wm = st.tensor(wn);
        if (!wm || wm->shape.size() != 2) {
            std::fprintf(stderr, "ditto lmdm: bad linear weight %s\n", wn.c_str());
            return false;
        }
        lw.out = static_cast<int>(wm->shape[0]);
        lw.in = static_cast<int>(wm->shape[1]);
        lw.w = upload_f16(st, wn);
        lw.b = upload_f32(st, bn);
        return lw.w != nullptr && lw.b != nullptr;
    }

    bool load_in_proj(const HaloStFile& st, const std::string& prefix, LinearW& lw) {
        const std::string wn = "lmdm/" + prefix + "_weight";
        const std::string bn = "lmdm/" + prefix + "_bias";
        const auto* wm = st.tensor(wn);
        if (!wm || wm->shape.size() != 2) {
            std::fprintf(stderr, "ditto lmdm: bad in_proj weight %s\n", wn.c_str());
            return false;
        }
        lw.out = static_cast<int>(wm->shape[0]);
        lw.in = static_cast<int>(wm->shape[1]);
        lw.w = upload_f16(st, wn);
        lw.b = upload_f32(st, bn);
        return lw.w != nullptr && lw.b != nullptr;
    }

    bool load_ln(const HaloStFile& st, const std::string& name, LayerNormW& ln) {
        ln.w = upload_f32(st, "lmdm/" + name + ".weight");
        ln.b = upload_f32(st, "lmdm/" + name + ".bias");
        return ln.w != nullptr && ln.b != nullptr;
    }

    void run_linear(const __half* A, const LinearW& lw, float* C, int M) {
        gemm.run_linear_f32(A, lw.w, C, M, lw.out, lw.in, stream);
    }

    void run_self_attention(int B, const float* x_f32, const LayerNormW& norm,
                            const LinearW& in_proj, const LinearW& out_proj, float* out_delta) {
        // Fused LayerNorm -> rotated F16 (d_q_rot_f16) + unrotated F16 (d_norm_f16)
        layernorm_512_fused_f16_kernel<true, true><<<B * kFrames, 256, 0, stream>>>(
            x_f32, norm.w, norm.b, d_q_rot_f16, d_norm_f16, kFrames, B * kFrames);

        // Fused Q+K GEMM [B*Tq, 1024] + V GEMM [B*Tk, 512]
        const size_t slice_w = static_cast<size_t>(kHidden) * kHidden;
        gemm.run_linear_f32(d_q_rot_f16, in_proj.w, d_qk, B * kFrames, 2 * kHidden, kHidden, stream);
        gemm.run_linear_f32(d_norm_f16, in_proj.w + 2 * slice_w, d_v, B * kFrames, kHidden, kHidden, stream);

        lmdm_mha_f32_to_f16_kernel<<<dim3(kFrames, B * kHeads), 128, 0, stream>>>(
            d_qk, d_qk + kHidden, d_v,
            in_proj.b + 0 * kHidden, in_proj.b + 1 * kHidden, in_proj.b + 2 * kHidden,
            d_attn_f16, B, kFrames, kFrames, 2 * kHidden, 2 * kHidden);

        run_linear(d_attn_f16, out_proj, out_delta, B * kFrames);
    }

    void run_cross_attention(const float* x_f32, const LayerNormW& norm,
                             const LinearW& in_proj, const LinearW& out_proj, float* out_delta) {
        // Fused LayerNorm -> rotated F16 (d_q_rot_f16); d_mem_rot_f16 and d_mem_f16 are precomputed before the loop
        layernorm_512_fused_f16_kernel<true, false><<<2 * kFrames, 256, 0, stream>>>(
            x_f32, norm.w, norm.b, d_q_rot_f16, nullptr, kFrames, 2 * kFrames);

        const size_t slice_w = static_cast<size_t>(kHidden) * kHidden;
        gemm.run_linear_f32(d_q_rot_f16, in_proj.w + 0 * slice_w, d_qk, 2 * kFrames, kHidden, kHidden, stream);
        gemm.run_linear_f32(d_mem_rot_f16, in_proj.w + 1 * slice_w, d_k, 2 * kMemFrames, kHidden, kHidden, stream);
        gemm.run_linear_f32(d_mem_f16, in_proj.w + 2 * slice_w, d_v, 2 * kMemFrames, kHidden, kHidden, stream);

        lmdm_mha_f32_to_f16_kernel<<<dim3(kFrames, 2 * kHeads), 128, 0, stream>>>(
            d_qk, d_k, d_v,
            in_proj.b + 0 * kHidden, in_proj.b + 1 * kHidden, in_proj.b + 2 * kHidden,
            d_attn_f16, 2, kFrames, kMemFrames, kHidden, kHidden);

        run_linear(d_attn_f16, out_proj, out_delta, 2 * kFrames);
    }

    void precompute_cond(const float* audio_80x1103) {
        HALO_HIP_CHECK(hipMemcpyAsync(d_audio, audio_80x1103, kFrames * kAudioDim * sizeof(float),
                                      hipMemcpyHostToDevice, stream));
        dittoc::f32_to_f16_kernel<<<grid_for(kFrames * kAudioDim), 256, 0, stream>>>(
            d_audio, d_audio_f16, kFrames * kAudioDim);
        run_linear(d_audio_f16, cond_proj, d_cond_seq, kFrames);
        add_bias_f32_to_f16_kernel<<<grid_for(kFrames * kHidden), 256, 0, stream>>>(
            d_cond_seq, cond_proj.b, nullptr, d_cond_seq, kFrames, kHidden, 0);

        for (int i = 0; i < 2; ++i) {
            const auto& l = cond_enc[i];
            run_self_attention(1, d_cond_seq, l.norm1, l.in_proj, l.out_proj, d_delta);
            residual_add_bias_f32_kernel<<<grid_for(kFrames * kHidden), 256, 0, stream>>>(
                d_cond_seq, d_delta, l.out_proj.b, kFrames, kHidden);

            layernorm_512_fused_f16_kernel<false, true><<<kFrames, 256, 0, stream>>>(
                d_cond_seq, l.norm2.w, l.norm2.b, nullptr, d_norm_f16, kFrames, kFrames);
            run_linear(d_norm_f16, l.lin1, d_ffn_h, kFrames);
            add_bias_f32_to_f16_kernel<<<grid_for(kFrames * kFfn), 256, 0, stream>>>(
                d_ffn_h, l.lin1.b, d_ffn_h_f16, nullptr, kFrames, kFfn, 3);  // ExactErf GELU
            run_linear(d_ffn_h_f16, l.lin2, d_delta, kFrames);
            residual_add_bias_f32_kernel<<<grid_for(kFrames * kHidden), 256, 0, stream>>>(
                d_cond_seq, d_delta, l.lin2.b, kFrames, kHidden);
        }

        // Mean pool over 80 frames -> non_attn_cond_projection
        mean_pool_80_512_kernel<<<2, 256, 0, stream>>>(d_cond_seq, d_norm);
        layernorm_512_fused_f16_kernel<false, true><<<1, 256, 0, stream>>>(
            d_norm, non_attn_norm.w, non_attn_norm.b, nullptr, d_norm_f16, 1, 1);
        run_linear(d_norm_f16, non_attn_1, d_delta, 1);
        add_bias_f32_to_f16_kernel<<<2, 256, 0, stream>>>(
            d_delta, non_attn_1.b, d_norm_f16, nullptr, 1, kHidden, 2);  // SiLU
        run_linear(d_norm_f16, non_attn_3, d_cond_hidden, 1);
        add_bias_f32_to_f16_kernel<<<2, 256, 0, stream>>>(
            d_cond_hidden, non_attn_3.b, nullptr, d_cond_hidden, 1, kHidden, 0);
    }

    void run_ddim_step_ptrs(const __half* time_emb, const float* coeffs, const float* step_noise, float guidance) {
        // 1. time_mlp -> Mish -> fused to_time_both [1536]
        run_linear(time_emb, time_mlp, d_t_hidden_f32, 1);
        add_bias_f32_to_f16_kernel<<<8, 256, 0, stream>>>(
            d_t_hidden_f32, time_mlp.b, d_t_hidden_f16, nullptr, 1, 2048, 1);  // Mish
        run_linear(d_t_hidden_f16, to_time_both, d_time_both_p, 1);

        // 2. Assemble time_b_mish_f16 [2, 512] and mem_raw [2, 82, 512]
        assemble_time_and_memory_kernel<<<grid_for(2 * kMemFrames * kHidden), 256, 0, stream>>>(
            d_time_both_p, to_time_both.b, null_cond_hidden, d_cond_hidden,
            null_cond_embed, d_cond_seq, d_time_b_f16, d_mem_raw);

        // Batched FiLM projection for all 8 layers x 3 slots -> d_all_film [2, 24576]
        run_linear(d_time_b_f16, all_film, d_all_film, 2);

        // Hoisted & fused memory LayerNorm + mode-0 RoPE + F16 (computed once per step for all 8 CA layers)
        layernorm_512_fused_f16_kernel<true, true><<<2 * kMemFrames, 256, 0, stream>>>(
            d_mem_raw, norm_cond.w, norm_cond.b, d_mem_rot_f16, d_mem_f16, kMemFrames, 2 * kMemFrames);

        // 3. Input projection (CFG B=2: [2, 80, 530] -> [2, 80, 512])
        build_lmdm_input_f16_kernel<<<grid_for(2 * kFrames * 530), 256, 0, stream>>>(
            d_noise, d_initial, d_in_proj_f16);
        run_linear(d_in_proj_f16, input_proj, d_x, 2 * kFrames);
        add_bias_f32_to_f16_kernel<<<grid_for(2 * kFrames * kHidden), 256, 0, stream>>>(
            d_x, input_proj.b, nullptr, d_x, 2 * kFrames, kHidden, 0);

        // 4. 8 seq_decoder layers
        for (int i = 0; i < kLayers; ++i) {
            const auto& l = dec_layers[i];
            const int base_slot = i * 3;
            // Self-attention
            run_self_attention(2, d_x, l.norm1, l.sa_in_proj, l.sa_out_proj, d_delta);
            const int off0 = (base_slot + 0) * kFilmDim;
            film_residual_f32_kernel<<<grid_for(2 * kFrames * kHidden), 256, 0, stream>>>(
                d_x, d_delta, l.sa_out_proj.b, d_all_film + off0, all_film.out, all_film.b + off0, kFrames);

            // Cross-attention
            run_cross_attention(d_x, l.norm2, l.ca_in_proj, l.ca_out_proj, d_delta);
            const int off1 = (base_slot + 1) * kFilmDim;
            film_residual_f32_kernel<<<grid_for(2 * kFrames * kHidden), 256, 0, stream>>>(
                d_x, d_delta, l.ca_out_proj.b, d_all_film + off1, all_film.out, all_film.b + off1, kFrames);

            // FFN
            layernorm_512_fused_f16_kernel<false, true><<<2 * kFrames, 256, 0, stream>>>(
                d_x, l.norm3.w, l.norm3.b, nullptr, d_norm_f16, kFrames, 2 * kFrames);
            run_linear(d_norm_f16, l.lin1, d_ffn_h, 2 * kFrames);
            add_bias_f32_to_f16_kernel<<<grid_for(2 * kFrames * kFfn), 256, 0, stream>>>(
                d_ffn_h, l.lin1.b, d_ffn_h_f16, nullptr, 2 * kFrames, kFfn, 3);  // ExactErf GELU
            run_linear(d_ffn_h_f16, l.lin2, d_delta, 2 * kFrames);
            const int off2 = (base_slot + 2) * kFilmDim;
            film_residual_f32_kernel<<<grid_for(2 * kFrames * kHidden), 256, 0, stream>>>(
                d_x, d_delta, l.lin2.b, d_all_film + off2, all_film.out, all_film.b + off2, kFrames);
        }

        // 5. Final layer + CFG + DDIM update
        dittoc::f32_to_f16_kernel<<<grid_for(2 * kFrames * kHidden), 256, 0, stream>>>(
            d_x, d_norm_f16, 2 * kFrames * kHidden);
        run_linear(d_norm_f16, final_layer, d_pred, 2 * kFrames);
        cfg_ddim_step_kernel<<<grid_for(kFrames * kMotionDim), 256, 0, stream>>>(
            d_noise, d_pred, final_layer.b, coeffs, step_noise, guidance);
    }

    void run_ddim_step_gpu(int step_idx, float guidance) {
        run_ddim_step_ptrs(d_all_time_emb + static_cast<size_t>(step_idx) * kHidden,
                           d_all_coeffs + static_cast<size_t>(step_idx) * 5,
                           d_all_step_noise + static_cast<size_t>(step_idx) * kFrames * kMotionDim,
                           guidance);
    }

    ~HaloDittoLmdm() {
        if (full50_graph != nullptr) hipGraphExecDestroy(full50_graph);
        if (step_graph != nullptr) hipGraphExecDestroy(step_graph);
        if (stream != nullptr) hipStreamDestroy(stream);
        for (void* p : owned_buffers) dittoc::halo_gpu_free(alloc_mode, p);
        for (void* p : owned_weights) dittoc::halo_gpu_free(alloc_mode, p);
        gemm.destroy();
    }
};

extern "C" {

HaloDittoLmdm* halo_ditto_lmdm_create(const char* lmdm_safetensors_path) {
    HaloStFile st;
    if (!st.open_file(lmdm_safetensors_path)) {
        std::fprintf(stderr, "ditto lmdm: failed to open %s\n",
                     lmdm_safetensors_path ? lmdm_safetensors_path : "(null)");
        return nullptr;
    }

    auto* m = new HaloDittoLmdm();
    if (!m->gemm.init() || hipStreamCreateWithFlags(&m->stream, hipStreamNonBlocking) != hipSuccess) {
        delete m;
        return nullptr;
    }

    bool ok = true;
    ok = ok && m->load_linear(st, "cond_projection", m->cond_proj);
    for (int i = 0; i < 2; ++i) {
        const std::string p = "cond_encoder." + std::to_string(i);
        ok = ok && m->load_ln(st, p + ".norm1", m->cond_enc[i].norm1);
        ok = ok && m->load_ln(st, p + ".norm2", m->cond_enc[i].norm2);
        ok = ok && m->load_in_proj(st, p + ".self_attn.in_proj", m->cond_enc[i].in_proj);
        ok = ok && m->load_linear(st, p + ".self_attn.out_proj", m->cond_enc[i].out_proj);
        ok = ok && m->load_linear(st, p + ".linear1", m->cond_enc[i].lin1);
        ok = ok && m->load_linear(st, p + ".linear2", m->cond_enc[i].lin2);
    }
    ok = ok && m->load_ln(st, "non_attn_cond_projection.0", m->non_attn_norm);
    ok = ok && m->load_linear(st, "non_attn_cond_projection.1", m->non_attn_1);
    ok = ok && m->load_linear(st, "non_attn_cond_projection.3", m->non_attn_3);
    m->null_cond_embed = m->upload_f32(st, "lmdm/null_cond_embed");
    m->null_cond_hidden = m->upload_f32(st, "lmdm/null_cond_hidden");
    ok = ok && m->null_cond_embed && m->null_cond_hidden;
    ok = ok && m->load_linear(st, "time_mlp.1", m->time_mlp);

    // Concatenate to_time_cond [512, 2048] + to_time_tokens [1024, 2048] -> to_time_both [1536, 2048]
    {
        std::vector<__half> time_w;
        std::vector<float> time_b;
        time_w.reserve(static_cast<size_t>(1536) * 2048);
        time_b.reserve(1536);
        ok = ok && append_st_f16(st, "lmdm/to_time_cond.0.weight", time_w, 512, 2048);
        ok = ok && append_st_f16(st, "lmdm/to_time_tokens.0.weight", time_w, 1024, 2048);
        ok = ok && append_st_f32(st, "lmdm/to_time_cond.0.bias", time_b, 512);
        ok = ok && append_st_f32(st, "lmdm/to_time_tokens.0.bias", time_b, 1024);
        if (ok) {
            m->to_time_both.out = 1536;
            m->to_time_both.in = 2048;
            m->to_time_both.w = m->upload_weight_bytes<__half>(time_w.data(), time_w.size() * sizeof(__half));
            m->to_time_both.b = m->upload_weight_bytes<float>(time_b.data(), time_b.size() * sizeof(float));
            ok = ok && m->to_time_both.w != nullptr && m->to_time_both.b != nullptr;
        }
    }

    ok = ok && m->load_ln(st, "norm_cond", m->norm_cond);
    ok = ok && m->load_linear(st, "input_projection", m->input_proj);
    ok = ok && m->load_linear(st, "final_layer", m->final_layer);

    std::vector<__half> film_w;
    std::vector<float> film_b;
    film_w.reserve(static_cast<size_t>(kAllFilmOut) * kHidden);
    film_b.reserve(kAllFilmOut);

    for (int i = 0; i < kLayers; ++i) {
        const std::string p = "seq_decoder.layers." + std::to_string(i);
        auto& l = m->dec_layers[i];
        ok = ok && m->load_ln(st, p + ".norm1", l.norm1);
        ok = ok && m->load_ln(st, p + ".norm2", l.norm2);
        ok = ok && m->load_ln(st, p + ".norm3", l.norm3);
        ok = ok && m->load_in_proj(st, p + ".self_attn.in_proj", l.sa_in_proj);
        ok = ok && m->load_linear(st, p + ".self_attn.out_proj", l.sa_out_proj);
        ok = ok && m->load_in_proj(st, p + ".multihead_attn.in_proj", l.ca_in_proj);
        ok = ok && m->load_linear(st, p + ".multihead_attn.out_proj", l.ca_out_proj);
        ok = ok && m->load_linear(st, p + ".linear1", l.lin1);
        ok = ok && m->load_linear(st, p + ".linear2", l.lin2);
        for (int slot = 1; slot <= 3; ++slot) {
            const std::string fp = "lmdm/" + p + ".film" + std::to_string(slot) + ".block.1";
            ok = ok && append_st_f16(st, fp + ".weight", film_w, kFilmDim, kHidden);
            ok = ok && append_st_f32(st, fp + ".bias", film_b, kFilmDim);
        }
    }
    if (ok) {
        m->all_film.out = kAllFilmOut;
        m->all_film.in = kHidden;
        m->all_film.w = m->upload_weight_bytes<__half>(film_w.data(), film_w.size() * sizeof(__half));
        m->all_film.b = m->upload_weight_bytes<float>(film_b.data(), film_b.size() * sizeof(float));
        ok = ok && m->all_film.w != nullptr && m->all_film.b != nullptr;
    }

    m->alphas.resize(kTimeSteps);
    m->recip.resize(kTimeSteps);
    m->recip_m1.resize(kTimeSteps);
    ok = ok && st.copy_host("lmdm/diffusion.alphas_cumprod", m->alphas.data(), kTimeSteps * sizeof(float));
    ok = ok && st.copy_host("lmdm/diffusion.sqrt_recip1m_alphas_cumprod", m->recip.data(), kTimeSteps * sizeof(float));
    ok = ok && st.copy_host("lmdm/diffusion.sqrt_recipm1_alphas_cumprod", m->recip_m1.data(), kTimeSteps * sizeof(float));
    if (!ok) {
        delete m;
        return nullptr;
    }

    m->d_audio = m->alloc_buf<float>(kFrames * kAudioDim);
    m->d_audio_f16 = m->alloc_buf<__half>(kFrames * kAudioDim);
    m->d_cond_seq = m->alloc_buf<float>(kFrames * kHidden);
    m->d_cond_hidden = m->alloc_buf<float>(kHidden);
    m->d_initial = m->alloc_buf<float>(kMotionDim);
    m->d_noise = m->alloc_buf<float>(kFrames * kMotionDim);

    m->d_all_time_emb = m->alloc_buf<__half>(kTimeSteps * kHidden);
    m->d_all_coeffs = m->alloc_buf<float>(kTimeSteps * 5);
    m->d_all_step_noise = m->alloc_buf<float>(kTimeSteps * kFrames * kMotionDim);
    m->d_cur_time_emb = m->alloc_buf<__half>(kHidden);
    m->d_cur_coeffs = m->alloc_buf<float>(5);
    m->d_cur_step_noise = m->alloc_buf<float>(kFrames * kMotionDim);

    m->d_t_hidden_f32 = m->alloc_buf<float>(2048);
    m->d_t_hidden_f16 = m->alloc_buf<__half>(2048);
    m->d_time_both_p = m->alloc_buf<float>(1536);
    m->d_time_b_f16 = m->alloc_buf<__half>(2 * kHidden);
    m->d_mem_raw = m->alloc_buf<float>(2 * kMemFrames * kHidden);
    m->d_mem_f16 = m->alloc_buf<__half>(2 * kMemFrames * kHidden);
    m->d_mem_rot_f16 = m->alloc_buf<__half>(2 * kMemFrames * kHidden);
    m->d_in_proj_f16 = m->alloc_buf<__half>(2 * kFrames * 530);
    m->d_x = m->alloc_buf<float>(2 * kFrames * kHidden);
    m->d_norm = m->alloc_buf<float>(kHidden);
    m->d_norm_f16 = m->alloc_buf<__half>(2 * kFrames * kHidden);
    m->d_q_rot_f16 = m->alloc_buf<__half>(2 * kFrames * kHidden);
    m->d_qk = m->alloc_buf<float>(2 * kFrames * 2 * kHidden);
    m->d_k = m->alloc_buf<float>(2 * kMemFrames * kHidden);
    m->d_v = m->alloc_buf<float>(2 * kMemFrames * kHidden);
    m->d_attn_f16 = m->alloc_buf<__half>(2 * kFrames * kHidden);
    m->d_delta = m->alloc_buf<float>(2 * kFrames * kHidden);
    m->d_all_film = m->alloc_buf<float>(2 * kAllFilmOut);
    m->d_ffn_h = m->alloc_buf<float>(2 * kFrames * kFfn);
    m->d_ffn_h_f16 = m->alloc_buf<__half>(2 * kFrames * kFfn);
    m->d_pred = m->alloc_buf<float>(2 * kFrames * kMotionDim);

    std::fprintf(stderr, "[lmdm] alloc_mode=%s\n", dittoc::alloc_mode_name(m->alloc_mode));

    return m;
}

void halo_ditto_lmdm_destroy(HaloDittoLmdm* m) {
    delete m;
}

int halo_ditto_lmdm_uses_graph(const HaloDittoLmdm* m) {
    return (m && (m->full50_graph != nullptr || m->step_graph != nullptr)) ? 1 : 0;
}

int halo_ditto_lmdm_sample_ddim(HaloDittoLmdm* m,
                                const float* noise_80x265,
                                const float* initial_265,
                                const float* audio_80x1103,
                                const float* step_noise_stepsm1x80x265,
                                int steps,
                                float guidance,
                                float* out_80x265) {
    if (!m || !noise_80x265 || !initial_265 || !audio_80x1103 || !out_80x265 ||
        steps <= 0 || steps > kTimeSteps) {
        return -1;
    }
    if (steps > 1 && !step_noise_stepsm1x80x265) return -1;

    if (m->full50_graph != nullptr && std::fabs(guidance - m->full50_guidance_val) > 1e-6f) {
        hipGraphExecDestroy(m->full50_graph);
        m->full50_graph = nullptr;
    }
    if (m->step_graph != nullptr && std::fabs(guidance - m->d_guidance_val) > 1e-6f) {
        hipGraphExecDestroy(m->step_graph);
        m->step_graph = nullptr;
    }

    m->precompute_cond(audio_80x1103);

    const size_t n_mot = kFrames * kMotionDim;
    HALO_HIP_CHECK(hipMemcpyAsync(m->d_noise, noise_80x265, n_mot * sizeof(float), hipMemcpyHostToDevice, m->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(m->d_initial, initial_265, kMotionDim * sizeof(float), hipMemcpyHostToDevice, m->stream));

    std::vector<__half> h_time_emb(static_cast<size_t>(steps) * kHidden);
    std::vector<float> h_coeffs(static_cast<size_t>(steps) * 5, 0.0f);
    std::vector<float> h_t(kHidden);
    for (int i = 0; i < steps; ++i) {
        const int t = static_cast<int>(-1.0f + static_cast<float>(kTimeSteps) * (steps - i) / steps);
        const int nxt = static_cast<int>(-1.0f + static_cast<float>(kTimeSteps) * (steps - i - 1) / steps);
        compute_timestep_embedding(static_cast<float>(t), h_t.data());
        for (int c = 0; c < kHidden; ++c) h_time_emb[static_cast<size_t>(i) * kHidden + c] = __float2half(h_t[c]);
        float* cptr = h_coeffs.data() + static_cast<size_t>(i) * 5;
        if (nxt < 0) {
            cptr[0] = 1.0f;
            cptr[1] = 0.0f;
            cptr[2] = 1.0f;
            cptr[3] = 0.0f;
            cptr[4] = 0.0f;
        } else {
            const float alpha = m->alphas[t];
            const float alpha_next = m->alphas[nxt];
            const float sigma = std::sqrt((1.0f - alpha / alpha_next) * (1.0f - alpha_next) / (1.0f - alpha));
            cptr[0] = std::sqrt(alpha_next);
            cptr[1] = m->recip[t];
            cptr[2] = m->recip_m1[t];
            cptr[3] = std::sqrt(1.0f - alpha_next - sigma * sigma);
            cptr[4] = sigma;
        }
    }

    HALO_HIP_CHECK(hipMemcpyAsync(m->d_all_time_emb, h_time_emb.data(),
                                  h_time_emb.size() * sizeof(__half), hipMemcpyHostToDevice, m->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(m->d_all_coeffs, h_coeffs.data(),
                                  h_coeffs.size() * sizeof(float), hipMemcpyHostToDevice, m->stream));
    if (steps > 1) {
        HALO_HIP_CHECK(hipMemcpyAsync(m->d_all_step_noise, step_noise_stepsm1x80x265,
                                      static_cast<size_t>(steps - 1) * n_mot * sizeof(float),
                                      hipMemcpyHostToDevice, m->stream));
    }
    HALO_HIP_CHECK(hipMemsetAsync(m->d_all_step_noise + static_cast<size_t>(steps - 1) * n_mot,
                                  0, n_mot * sizeof(float), m->stream));

    if (steps == 50 && std::getenv("DITTO_FULL50") != nullptr) {
        if (!m->full50_warmed) {
            for (int i = 0; i < 50; ++i) m->run_ddim_step_gpu(i, guidance);
            m->full50_warmed = true;
            m->step_graph_warmed = true;
            m->full50_guidance_val = guidance;
        } else if (m->graph_enabled && m->full50_graph == nullptr) {
            hipGraph_t graph = nullptr;
            if (hipStreamBeginCapture(m->stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                for (int i = 0; i < 50; ++i) m->run_ddim_step_gpu(i, guidance);
                if (hipStreamEndCapture(m->stream, &graph) == hipSuccess && graph != nullptr) {
                    if (hipGraphInstantiate(&m->full50_graph, graph, nullptr, nullptr, 0) == hipSuccess &&
                        m->full50_graph != nullptr) {
                        m->full50_guidance_val = guidance;
                        HALO_HIP_CHECK(hipGraphLaunch(m->full50_graph, m->stream));
                    } else {
                        m->full50_graph = nullptr;
                        m->graph_enabled = false;
                        for (int i = 0; i < 50; ++i) m->run_ddim_step_gpu(i, guidance);
                    }
                    hipGraphDestroy(graph);
                } else {
                    if (graph) hipGraphDestroy(graph);
                    m->graph_enabled = false;
                    for (int i = 0; i < 50; ++i) m->run_ddim_step_gpu(i, guidance);
                }
            } else {
                m->graph_enabled = false;
                for (int i = 0; i < 50; ++i) m->run_ddim_step_gpu(i, guidance);
            }
        } else if (m->full50_graph != nullptr) {
            HALO_HIP_CHECK(hipGraphLaunch(m->full50_graph, m->stream));
        } else {
            for (int i = 0; i < 50; ++i) m->run_ddim_step_gpu(i, guidance);
        }
    } else {
        for (int i = 0; i < steps; ++i) {
            HALO_HIP_CHECK(hipMemcpyAsync(m->d_cur_time_emb, m->d_all_time_emb + static_cast<size_t>(i) * kHidden,
                                          kHidden * sizeof(__half), hipMemcpyDeviceToDevice, m->stream));
            HALO_HIP_CHECK(hipMemcpyAsync(m->d_cur_coeffs, m->d_all_coeffs + static_cast<size_t>(i) * 5,
                                          5 * sizeof(float), hipMemcpyDeviceToDevice, m->stream));
            HALO_HIP_CHECK(hipMemcpyAsync(m->d_cur_step_noise, m->d_all_step_noise + static_cast<size_t>(i) * n_mot,
                                          n_mot * sizeof(float), hipMemcpyDeviceToDevice, m->stream));

            if (!m->step_graph_warmed) {
                m->run_ddim_step_ptrs(m->d_cur_time_emb, m->d_cur_coeffs, m->d_cur_step_noise, guidance);
                m->step_graph_warmed = true;
                m->d_guidance_val = guidance;
            } else if (m->graph_enabled && m->step_graph == nullptr) {
                hipGraph_t graph = nullptr;
                if (hipStreamBeginCapture(m->stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    m->run_ddim_step_ptrs(m->d_cur_time_emb, m->d_cur_coeffs, m->d_cur_step_noise, guidance);
                    if (hipStreamEndCapture(m->stream, &graph) == hipSuccess && graph != nullptr) {
                        if (hipGraphInstantiate(&m->step_graph, graph, nullptr, nullptr, 0) == hipSuccess &&
                            m->step_graph != nullptr) {
                            m->d_guidance_val = guidance;
                            HALO_HIP_CHECK(hipGraphLaunch(m->step_graph, m->stream));
                        } else {
                            m->step_graph = nullptr;
                            m->graph_enabled = false;
                            m->run_ddim_step_ptrs(m->d_cur_time_emb, m->d_cur_coeffs, m->d_cur_step_noise, guidance);
                        }
                        hipGraphDestroy(graph);
                    } else {
                        if (graph) hipGraphDestroy(graph);
                        m->graph_enabled = false;
                        m->run_ddim_step_ptrs(m->d_cur_time_emb, m->d_cur_coeffs, m->d_cur_step_noise, guidance);
                    }
                } else {
                    m->graph_enabled = false;
                    m->run_ddim_step_ptrs(m->d_cur_time_emb, m->d_cur_coeffs, m->d_cur_step_noise, guidance);
                }
            } else if (m->step_graph != nullptr) {
                HALO_HIP_CHECK(hipGraphLaunch(m->step_graph, m->stream));
            } else {
                m->run_ddim_step_ptrs(m->d_cur_time_emb, m->d_cur_coeffs, m->d_cur_step_noise, guidance);
            }
        }
    }

    HALO_HIP_CHECK(hipMemcpyAsync(out_80x265, m->d_noise, n_mot * sizeof(float), hipMemcpyDeviceToHost, m->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(m->stream));
    return 0;
}

}  // extern "C"
