// Bare-metal AMD Strix Halo (gfx1151) HIP Engine for NVIDIA Dory 2.0 4B
// - Supports Hybrid U4A16 (g=32) + W8A16 + BF16 weights auto-detected per matrix
// - Host-mmap BF16 embedding table (zero GTT bloat for 131072 x 3072 embeddings)
// - Exact FP32 Gated DeltaProduct (m=3 Householder) + NoPE GQA (24Q/8KV, D=128)
// - Supports both last_loop (6 KV caches) and per_loop (15 KV caches)
// - Per-loop-count (1..4) thread-local HIP Graph capture for autoregressive decode

#include "halo_dory2.h"
#include "safetensors_io.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace halo_dory2_ops {
void launch_u4a16_g32_gemv(const uint8_t* qw, const __half* scales, const __half* mins,
                           const hip_bfloat16* x, hip_bfloat16* y,
                           int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_gemv_relu2(const uint8_t* qw, const __half* scales, const __half* mins,
                                 const hip_bfloat16* x, hip_bfloat16* y,
                                 int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_gemv_add(const uint8_t* qw, const __half* scales, const __half* mins,
                               const hip_bfloat16* x, hip_bfloat16* y,
                               int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_gemv_gated_add(const uint8_t* qw, const __half* scales, const __half* mins,
                                     const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                     int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_gemv_gated_store(const uint8_t* qw, const __half* scales, const __half* mins,
                                       const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                       int rows, int cols, hipStream_t stream);

void launch_w8a16_gemv(const int8_t* w, const float* scale, const hip_bfloat16* x,
                       hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_w8a16_gemv_relu2(const int8_t* w, const float* scale, const hip_bfloat16* x,
                             hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_w8a16_gemv_add(const int8_t* w, const float* scale, const hip_bfloat16* x,
                           hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_w8a16_gemv_gated_add(const int8_t* w, const float* scale, const hip_bfloat16* x,
                                 const hip_bfloat16* gate, hip_bfloat16* y,
                                 int rows, int cols, hipStream_t stream);
void launch_w8a16_gemv_gated_store(const int8_t* w, const float* scale, const hip_bfloat16* x,
                                   const hip_bfloat16* gate, hip_bfloat16* y,
                                   int rows, int cols, hipStream_t stream);

void launch_bf16_gemv(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* y,
                      int rows, int cols, hipStream_t stream);
void launch_bf16_gemv_relu2(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* y,
                            int rows, int cols, hipStream_t stream);
void launch_bf16_gemv_add(const hip_bfloat16* w, const hip_bfloat16* x, hip_bfloat16* y,
                          int rows, int cols, hipStream_t stream);
void launch_bf16_gemv_gated_add(const hip_bfloat16* w, const hip_bfloat16* x,
                                const hip_bfloat16* gate, hip_bfloat16* y,
                                int rows, int cols, hipStream_t stream);
void launch_bf16_gemv_gated_store(const hip_bfloat16* w, const hip_bfloat16* x,
                                  const hip_bfloat16* gate, hip_bfloat16* y,
                                  int rows, int cols, hipStream_t stream);

void launch_w8a16_lm_head(const int8_t* w, const float* scale, const hip_bfloat16* x,
                          float* logits, int rows, int cols, hipStream_t stream);
void launch_bf16_lm_head(const hip_bfloat16* w, const hip_bfloat16* x,
                         float* logits, int rows, int cols, hipStream_t stream);
void launch_u4a16_g32_lm_head(const uint8_t* qw, const __half* scales, const __half* mins,
                              const hip_bfloat16* x, float* logits,
                              int rows, int cols, hipStream_t stream);

void launch_w8a16_dequant_bf16(const int8_t* w, const float* scale, hip_bfloat16* out,
                               size_t num_vec16, int vec16_cols, hipStream_t stream);
void launch_u4a16_g32_dequant_bf16(const uint8_t* qw, const __half* scales, const __half* mins,
                                   hip_bfloat16* out, size_t num_groups, hipStream_t stream);

void launch_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* weight, hip_bfloat16* y,
                    int rows, int cols, hipStream_t stream);
void launch_rmsnorm_film(const hip_bfloat16* x, const hip_bfloat16* weight,
                         const hip_bfloat16* scale, const hip_bfloat16* shift,
                         hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_adapter_gate_mul(const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                             int rows, int rank, hipStream_t stream);
void launch_relu2(hip_bfloat16* x, int n, hipStream_t stream);
void launch_residual_add(hip_bfloat16* y, const hip_bfloat16* x, int n, hipStream_t stream);
void launch_gated_residual_add(hip_bfloat16* y, const hip_bfloat16* x,
                               const hip_bfloat16* gate, int rows, int cols, hipStream_t stream);

void launch_seam_entry(const hip_bfloat16* state, const hip_bfloat16* input_h,
                       const hip_bfloat16* entry_norm, const hip_bfloat16* entry_scale,
                       const hip_bfloat16* entry_shift, const hip_bfloat16* input_mix,
                       hip_bfloat16* loop_input, hip_bfloat16* out_h,
                       int rows, int cols, int k, hipStream_t stream);
void launch_state_update_exit(hip_bfloat16* state, const hip_bfloat16* new_h,
                              const hip_bfloat16* proj_out, const float* proj_bias,
                              const float* alpha, const hip_bfloat16* exit_gate,
                              int rows, int cols, hipStream_t stream);

void launch_gdp_conv1d_silu_decode(const hip_bfloat16* in_row, float* conv_state,
                                   const float* conv_w, hip_bfloat16* conv_out,
                                   int conv_dim, hipStream_t stream);
void launch_gdp_conv1d_silu_prefill_split(const hip_bfloat16* v_mat,
                                          const hip_bfloat16* k_mat,
                                          const hip_bfloat16* q_mat,
                                          float* conv_state, const float* conv_w,
                                          hip_bfloat16* conv_out, int n_tokens,
                                          hipStream_t stream);
void launch_gdp_recurrent(const hip_bfloat16* conv_out, const hip_bfloat16* b_proj,
                          const hip_bfloat16* a_proj, const float* neg_A,
                          const float* dt_bias, float* state, hip_bfloat16* out,
                          int n_tokens, hipStream_t stream);
void launch_gdp_gated_group_rmsnorm(const hip_bfloat16* x, const hip_bfloat16* z,
                                    const hip_bfloat16* weight, hip_bfloat16* out,
                                    int rows, int dim, int group_size, hipStream_t stream);

void launch_kv_write_one(const hip_bfloat16* k, const hip_bfloat16* v,
                         hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                         const int32_t* pos_dev, int kv_heads, int max_seq,
                         int head_dim, hipStream_t stream);
void launch_kv_write_batch(const hip_bfloat16* k, const hip_bfloat16* v,
                           hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                           int pos0, int n_tokens, int kv_heads, int max_seq,
                           int head_dim, hipStream_t stream);
void launch_kv_write_batch_dev(const hip_bfloat16* k, const hip_bfloat16* v,
                               hip_bfloat16* k_cache, hip_bfloat16* v_cache,
                               const int32_t* pos0_dev, int n_tokens, int kv_heads, int max_seq,
                               int head_dim, hipStream_t stream);
void launch_gqa_decode(const hip_bfloat16* q, const hip_bfloat16* k_cache,
                       const hip_bfloat16* v_cache, const int32_t* seq_len,
                       float* partial_buf, hip_bfloat16* out,
                       int q_heads, int max_seq, hipStream_t stream);
void launch_gqa_prefill_causal(const hip_bfloat16* q, const hip_bfloat16* k_cache,
                               const hip_bfloat16* v_cache, hip_bfloat16* out,
                               int pos0, int n_tokens, int max_seq, hipStream_t stream);
void launch_gqa_prefill_causal_dev(const hip_bfloat16* q, const hip_bfloat16* k_cache,
                                   const hip_bfloat16* v_cache, hip_bfloat16* out,
                                   const int32_t* pos0_dev, int n_tokens, int max_seq, hipStream_t stream);
void launch_argmax_f32(const float* logits, int32_t* out_ids, int n_rows, int vocab_size, hipStream_t stream);

struct FusedProjDesc {
    int kind;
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

void launch_fused_multi_gemv(const FusedProjBatch& batch, const hip_bfloat16* x, int cols, hipStream_t stream);
void launch_fused_multi_gemm_smallm(const FusedProjBatch& batch, const hip_bfloat16* x, int cols, int m, hipStream_t stream);

void launch_u4a16_g32_gemm_smallm(const uint8_t* qw, const __half* scales, const __half* mins,
                                  const hip_bfloat16* x, hip_bfloat16* y,
                                  int rows, int cols, int m, int epilogue,
                                  const hip_bfloat16* gate, hipStream_t stream);
void launch_w8a16_gemm_smallm(const int8_t* w, const float* scale, const hip_bfloat16* x,
                              hip_bfloat16* y, int rows, int cols, int m, int epilogue,
                              const hip_bfloat16* gate, hipStream_t stream);
void launch_bf16_gemm_smallm(const hip_bfloat16* w, const hip_bfloat16* x,
                             hip_bfloat16* y, int rows, int cols, int m, int epilogue,
                             const hip_bfloat16* gate, hipStream_t stream);
void launch_u4a16_g32_lm_head_smallm(const uint8_t* qw, const __half* scales, const __half* mins,
                                     const hip_bfloat16* x, float* logits,
                                     int rows, int cols, int m, hipStream_t stream);
void launch_w8a16_lm_head_smallm(const int8_t* w, const float* scale, const hip_bfloat16* x,
                                 float* logits, int rows, int cols, int m, hipStream_t stream);
void launch_bf16_lm_head_smallm(const hip_bfloat16* w, const hip_bfloat16* x,
                                 float* logits, int rows, int cols, int m, hipStream_t stream);
void launch_gdp_conv1d_silu_prefill_split_ckpt(const hip_bfloat16* v_mat,
                                               const hip_bfloat16* k_mat,
                                               const hip_bfloat16* q_mat,
                                               float* conv_state, const float* conv_w,
                                               hip_bfloat16* conv_out, float* conv_ckpts,
                                               int n_tokens, hipStream_t stream);
void launch_gdp_wy_prefill(const hip_bfloat16* conv_out, const hip_bfloat16* b_proj,
                           const hip_bfloat16* a_proj, const float* neg_A,
                           const float* dt_bias, float* state, hip_bfloat16* out,
                           int n_tokens, hip_bfloat16* wy_W, hip_bfloat16* wy_U0,
                           hip_bfloat16* wy_Kend, hip_bfloat16* wy_Qsc,
                           hip_bfloat16* wy_Mqk, float* wy_decay, hipStream_t stream);

void launch_nvfp4_g16_gemv(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                           const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_nvfp4_g16_gemv_relu2(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                 const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_nvfp4_g16_gemv_add(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                               const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_nvfp4_g16_gemv_gated_add(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                     const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                     int rows, int cols, hipStream_t stream);
void launch_nvfp4_g16_gemv_gated_store(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                       const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                       int rows, int cols, hipStream_t stream);
void launch_nvfp4_g16_gemm_smallm(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                  const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols,
                                  int m, int epilogue, const hip_bfloat16* gate, hipStream_t stream);
void launch_nvfp4_g16_lm_head(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                              const hip_bfloat16* x, float* logits, int rows, int cols, hipStream_t stream);
void launch_nvfp4_g16_lm_head_smallm(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                     const hip_bfloat16* x, float* logits, int rows, int cols, int m, hipStream_t stream);
void launch_nvfp4_g16_dequant_bf16(const uint8_t* qw, const uint8_t* sc, const float* row_sc,
                                   hip_bfloat16* out, size_t num_g32, int g32_cols, hipStream_t stream);

void launch_q6a16_g32_gemv(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                           const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_q6a16_g32_gemv_relu2(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                 const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_q6a16_g32_gemv_add(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                               const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols, hipStream_t stream);
void launch_q6a16_g32_gemv_gated_add(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                     const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                     int rows, int cols, hipStream_t stream);
void launch_q6a16_g32_gemv_gated_store(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                       const hip_bfloat16* x, const hip_bfloat16* gate, hip_bfloat16* y,
                                       int rows, int cols, hipStream_t stream);
void launch_q6a16_g32_gemm_smallm(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                  const hip_bfloat16* x, hip_bfloat16* y, int rows, int cols,
                                  int m, int epilogue, const hip_bfloat16* gate, hipStream_t stream);
void launch_q6a16_g32_lm_head(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                              const hip_bfloat16* x, float* logits, int rows, int cols, hipStream_t stream);
void launch_q6a16_g32_lm_head_smallm(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                     const hip_bfloat16* x, float* logits, int rows, int cols, int m, hipStream_t stream);
void launch_q6a16_g32_dequant_bf16(const uint8_t* qlo, const uint8_t* qhi, const __half* sc,
                                   hip_bfloat16* out, size_t num_groups, hipStream_t stream);
}  // namespace halo_dory2_ops

namespace {

constexpr int kHidden = 3072;
constexpr int kInter = 12288;
constexpr int kVocab = 131072;
constexpr int kLayers = 52;
constexpr int kInputLayers = 14;
constexpr int kRecLayers = 24;
constexpr int kMaxLoops = 4;
constexpr int kAdapterRank = 256;

constexpr int kQHeads = 24;
constexpr int kKvHeads = 8;
constexpr int kHeadDim = 128;
constexpr int kQDim = kQHeads * kHeadDim;    // 3072
constexpr int kKvDim = kKvHeads * kHeadDim;  // 1024

constexpr int kGdpVHeads = 96;
constexpr int kGdpKHeads = 8;
constexpr int kGdpVDim = 32;
constexpr int kGdpKDim = 64;
constexpr int kGdpM = 3;
constexpr int kGdpConvK = 4;
constexpr int kGdpValTotal = kGdpVHeads * kGdpVDim;  // 3072
constexpr int kGdpKeyTotal = kGdpKHeads * kGdpKDim;  // 512
constexpr int kGdpConvDim = kGdpM * kGdpValTotal + (kGdpM + 1) * kGdpKeyTotal;  // 11264
constexpr int kGdpGroupSize = kGdpValTotal / kGdpKHeads;  // 384

constexpr int kGqaSplits = 32;
constexpr int kGqaPartialStride = 130;
constexpr int kPrefillChunk = 2048;
constexpr int kMaxVerifyM = 4;
constexpr int kPrefixCacheCap = 4;
constexpr int kDefaultMaxCtx = 32768;
constexpr int kMaxSupportedCtx = 262144;

constexpr const char* kPattern =
    "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-";

inline int cond_slot(int loops, int k) {
    return (loops - 1) * loops / 2 + k;
}

struct QuantLinear {
    enum class Kind { None, U4A16, W8A16, BF16, NVFP4_G16, Q6A16_G32 };
    Kind kind = Kind::None;
    int rows = 0;
    int cols = 0;
    uint8_t* u4_qw = nullptr;
    __half* u4_sc = nullptr;
    __half* u4_mn = nullptr;
    int8_t* w8_q = nullptr;
    float* w8_sc = nullptr;
    hip_bfloat16* bf16_w = nullptr;
    uint8_t* fp4_qw = nullptr;
    uint8_t* fp4_sc = nullptr;
    float* fp4_row = nullptr;
    uint8_t* q6_lo = nullptr;
    uint8_t* q6_hi = nullptr;
    __half* q6_sc = nullptr;
};

inline void push_fused_proj(halo_dory2_ops::FusedProjBatch& b,
                            const QuantLinear& q, hip_bfloat16* out) {
    halo_dory2_ops::FusedProjDesc d{};
    d.rows = q.rows;
    d.row_start = b.total_rows;
    d.out = out;
    if (q.kind == QuantLinear::Kind::U4A16) {
        d.kind = 1; d.p0 = q.u4_qw; d.p1 = q.u4_sc; d.p2 = q.u4_mn;
    } else if (q.kind == QuantLinear::Kind::W8A16) {
        d.kind = 2; d.p0 = q.w8_q; d.p1 = q.w8_sc;
    } else if (q.kind == QuantLinear::Kind::BF16) {
        d.kind = 3; d.p0 = q.bf16_w;
    } else if (q.kind == QuantLinear::Kind::NVFP4_G16) {
        d.kind = 4; d.p0 = q.fp4_qw; d.p1 = q.fp4_sc; d.p2 = q.fp4_row;
    } else {
        d.kind = 5; d.p0 = q.q6_lo; d.p1 = q.q6_hi; d.p2 = q.q6_sc;
    }
    b.items[b.count++] = d;
    b.total_rows += q.rows;
}

struct LayerWeights {
    char kind = 0;  // 'M', '*', '-'
    hip_bfloat16* norm = nullptr;

    // Conditioning (p >= 14)
    hip_bfloat16* cond_scale = nullptr;
    hip_bfloat16* cond_shift = nullptr;
    hip_bfloat16* cond_gate = nullptr;
    hip_bfloat16* cond_adapter_gate = nullptr;
    QuantLinear adapter_down;
    QuantLinear adapter_up;

    // GDP ('M')
    QuantLinear gdp_q, gdp_k, gdp_v, gdp_z, gdp_b, gdp_a, gdp_out;
    float* gdp_conv_w = nullptr;
    float* gdp_neg_A = nullptr;
    float* gdp_dt_bias = nullptr;
    hip_bfloat16* gdp_norm = nullptr;
    int gdp_slot_base = -1;
    int gdp_slot_stride = 0;

    // Full Attention ('*')
    QuantLinear attn_q, attn_k, attn_v, attn_o;
    int kv_slot_base = -1;
    int kv_slot_stride = 0;  // 0 if shared (last_loop), 1 if per_loop

    // MLP ('-')
    QuantLinear mlp_up, mlp_down;
};

struct GemmPlan {
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t layA = nullptr;
    hipblasLtMatrixLayout_t layB = nullptr;
    hipblasLtMatrixLayout_t layC = nullptr;
    hipblasLtMatmulAlgo_t algo{};
};

inline uint64_t gemm_key(int M, int N, int K) {
    return (static_cast<uint64_t>(M) << 40) | (static_cast<uint64_t>(N) << 20) | static_cast<uint64_t>(K);
}

struct StMappedFile {
    int fd = -1;
    size_t size = 0;
    const uint8_t* base = nullptr;
    const uint8_t* data = nullptr;
    std::unordered_map<std::string, HaloStTensorMeta> tensors;

    bool open(const char* path) {
        fd = ::open(path, O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 8) {
            ::close(fd);
            fd = -1;
            return false;
        }
        size = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) {
            ::close(fd);
            fd = -1;
            return false;
        }
        base = static_cast<const uint8_t*>(p);
        uint64_t hlen = 0;
        std::memcpy(&hlen, base, sizeof(uint64_t));
        if (hlen + 8 > size) {
            close();
            return false;
        }
        const char* json = reinterpret_cast<const char*>(base + 8);
        if (!halo_parse_safetensors_header(json, static_cast<size_t>(hlen), tensors)) {
            close();
            return false;
        }
        data = base + 8 + hlen;
        return true;
    }

    void close() {
        if (base != nullptr) {
            ::munmap(const_cast<uint8_t*>(base), size);
            base = nullptr;
            data = nullptr;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
    }

    const HaloStTensorMeta* find(const std::string& name) const {
        auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    }

    const uint8_t* ptr(const HaloStTensorMeta* m) const {
        return data + m->off0;
    }
};

}  // namespace

struct HaloDory2Engine {
    int32_t max_ctx = kDefaultMaxCtx;
    int32_t active_loops = 2;
    int32_t seq_pos = 0;
    int32_t kv_mode = HALO_DORY2_KV_LAST_LOOP;

    hipStream_t stream = nullptr;
    hipblasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = 32 * 1024 * 1024;
    std::unordered_map<uint64_t, GemmPlan> gemm_cache;

    std::vector<void*> device_allocs;
    hipGraphExec_t decode_graphs[kMaxLoops + 1]{};
    hipGraphExec_t verify_graphs[kMaxLoops + 1][kMaxVerifyM + 1]{};
    bool profiling_enabled = false;
    HaloDory2ProfileStats prof{};
    hipEvent_t prof_ev0 = nullptr;
    hipEvent_t prof_ev1 = nullptr;
    hipEvent_t tune_ev0 = nullptr;
    hipEvent_t tune_ev1 = nullptr;
    bool use_wy_gdp = false;
    bool wy_alloc_done = false;
    hip_bfloat16* d_wy_W = nullptr;
    hip_bfloat16* d_wy_U0 = nullptr;
    hip_bfloat16* d_wy_Kend = nullptr;
    hip_bfloat16* d_wy_Qsc = nullptr;
    hip_bfloat16* d_wy_Mqk = nullptr;
    float* d_wy_decay = nullptr;

    std::string tune_cache_path;
    bool tune_cache_loaded = false;
    std::unordered_map<uint64_t, hipblasLtMatmulAlgo_t> saved_algos;

    // Host-mmap embedding table
    int embed_fd = -1;
    size_t embed_bytes = 0;
    const uint16_t* embed_host = nullptr;

    // Model weights
    hip_bfloat16* norm_f = nullptr;
    QuantLinear lm_head;

    hip_bfloat16* seam_entry_norm = nullptr;
    hip_bfloat16* seam_entry_scale = nullptr;
    hip_bfloat16* seam_entry_shift = nullptr;
    hip_bfloat16* seam_input_mix = nullptr;
    hip_bfloat16* seam_exit_gate = nullptr;

    float* state_alpha = nullptr;
    float* state_proj_bias = nullptr;
    QuantLinear state_proj;

    LayerWeights layers[kLayers];

    // Recurrent & KV state pools
    int num_kv_slots = 0;
    int num_gdp_slots = 0;
    std::vector<hip_bfloat16*> k_caches;
    std::vector<hip_bfloat16*> v_caches;
    std::vector<float*> gdp_states;
    std::vector<float*> gdp_conv_states;

    // Scratch buffers (sized for kPrefillChunk)
    hip_bfloat16* d_h = nullptr;
    hip_bfloat16* d_input_h = nullptr;
    hip_bfloat16* d_state = nullptr;
    hip_bfloat16* d_loop_input = nullptr;
    hip_bfloat16* d_norm = nullptr;
    hip_bfloat16* d_tmp = nullptr;
    hip_bfloat16* d_adapter = nullptr;
    hip_bfloat16* d_conv_in = nullptr;
    hip_bfloat16* d_conv_out = nullptr;
    hip_bfloat16* d_gdp_v = nullptr;
    hip_bfloat16* d_gdp_k = nullptr;
    hip_bfloat16* d_gdp_q = nullptr;
    hip_bfloat16* d_gdp_z = nullptr;
    hip_bfloat16* d_gdp_b = nullptr;
    hip_bfloat16* d_gdp_a = nullptr;
    hip_bfloat16* d_gdp_o = nullptr;
    hip_bfloat16* d_attn_q = nullptr;
    hip_bfloat16* d_attn_k = nullptr;
    hip_bfloat16* d_attn_v = nullptr;
    hip_bfloat16* d_attn_o = nullptr;
    hip_bfloat16* d_mlp = nullptr;
    hip_bfloat16* d_dequant = nullptr;  // 12288 * 3072 * 2B (~72 MiB)
    float* d_gqa_partial = nullptr;
    float* d_logits = nullptr;
    float* d_logits_multi = nullptr;
    int32_t* d_pos = nullptr;
    int32_t* d_seq_len = nullptr;
    int32_t* d_argmax = nullptr;
    bool use_gtt_nc = false;

    // Lazy speculative verify & rollback state
    bool verify_alloc_done = false;
    bool verify_active = false;
    int32_t verify_pos0 = 0;
    int32_t verify_n_tokens = 0;
    std::vector<int> gdp_slot_layer;
    std::vector<float*> backup_gdp_states;
    std::vector<float*> backup_conv_states;
    std::vector<float*> verify_conv_ckpts;
    std::vector<hip_bfloat16*> verify_saved_conv_out;
    std::vector<hip_bfloat16*> verify_saved_b;
    std::vector<hip_bfloat16*> verify_saved_a;
    std::vector<float> h_spec_logits;

    // Host LRU prefix cache
    struct PrefixCacheEntry {
        int32_t loops = 0;
        std::vector<int32_t> tokens;
        std::vector<uint16_t> kv_data;
        std::vector<float> gdp_data;
        std::vector<float> conv_data;
        std::vector<float> last_logits;
        uint64_t lru_tick = 0;
    };
    std::vector<PrefixCacheEntry> prefix_cache;
    uint64_t prefix_lru_clock = 0;

    template <typename T>
    T* alloc_dev(size_t count) {
        T* p = nullptr;
        const size_t bytes = count * sizeof(T);
#ifdef hipDeviceMallocUncached
        if (use_gtt_nc) {
            if (hipExtMallocWithFlags(reinterpret_cast<void**>(&p), bytes, hipDeviceMallocUncached) != hipSuccess) {
                p = nullptr;
            }
        }
#endif
        if (!p) HALO_HIP_CHECK(hipMalloc(&p, bytes));
        device_allocs.push_back(p);
        return p;
    }

    template <typename T>
    T* upload_tensor(const StMappedFile& sf, const std::string& name, size_t expected_elems = 0) {
        const auto* m = sf.find(name);
        if (!m) {
            std::fprintf(stderr, "[dory2] missing tensor: %s\n", name.c_str());
            std::abort();
        }
        size_t bytes = m->off1 - m->off0;
        if (expected_elems > 0 && bytes != expected_elems * sizeof(T)) {
            std::fprintf(stderr, "[dory2] tensor size mismatch %s: got %zu bytes, expected %zu\n",
                         name.c_str(), bytes, expected_elems * sizeof(T));
            std::abort();
        }
        T* d = nullptr;
#ifdef hipDeviceMallocUncached
        if (use_gtt_nc) {
            if (hipExtMallocWithFlags(reinterpret_cast<void**>(&d), bytes, hipDeviceMallocUncached) != hipSuccess) {
                d = nullptr;
            }
        }
#endif
        if (!d) HALO_HIP_CHECK(hipMalloc(&d, bytes));
        HALO_HIP_CHECK(hipMemcpy(d, sf.ptr(m), bytes, hipMemcpyHostToDevice));
        device_allocs.push_back(d);
        return d;
    }

    QuantLinear load_linear(const StMappedFile& sf, const std::string& stem, int rows, int cols) {
        QuantLinear ql;
        ql.rows = rows;
        ql.cols = cols;
        if (sf.find(stem + ".fp4_qw") != nullptr) {
            ql.kind = QuantLinear::Kind::NVFP4_G16;
            ql.fp4_qw = upload_tensor<uint8_t>(sf, stem + ".fp4_qw", static_cast<size_t>(rows) * (cols / 2));
            ql.fp4_sc = upload_tensor<uint8_t>(sf, stem + ".fp4_sc", static_cast<size_t>(rows) * (cols / 16));
            ql.fp4_row = upload_tensor<float>(sf, stem + ".fp4_row", static_cast<size_t>(rows));
        } else if (sf.find(stem + ".q6_lo") != nullptr) {
            ql.kind = QuantLinear::Kind::Q6A16_G32;
            ql.q6_lo = upload_tensor<uint8_t>(sf, stem + ".q6_lo", static_cast<size_t>(rows) * (cols / 2));
            ql.q6_hi = upload_tensor<uint8_t>(sf, stem + ".q6_hi", static_cast<size_t>(rows) * (cols / 4));
            ql.q6_sc = upload_tensor<__half>(sf, stem + ".q6_sc", static_cast<size_t>(rows) * (cols / 32));
        } else if (sf.find(stem + ".qw") != nullptr) {
            ql.kind = QuantLinear::Kind::U4A16;
            ql.u4_qw = upload_tensor<uint8_t>(sf, stem + ".qw", static_cast<size_t>(rows) * (cols / 2));
            ql.u4_sc = upload_tensor<__half>(sf, stem + ".scales", static_cast<size_t>(rows) * (cols / 32));
            ql.u4_mn = upload_tensor<__half>(sf, stem + ".mins", static_cast<size_t>(rows) * (cols / 32));
        } else if (sf.find(stem + ".q") != nullptr) {
            ql.kind = QuantLinear::Kind::W8A16;
            ql.w8_q = upload_tensor<int8_t>(sf, stem + ".q", static_cast<size_t>(rows) * cols);
            ql.w8_sc = upload_tensor<float>(sf, stem + ".scale", static_cast<size_t>(rows));
        } else {
            ql.kind = QuantLinear::Kind::BF16;
            ql.bf16_w = upload_tensor<hip_bfloat16>(sf, stem + ".weight", static_cast<size_t>(rows) * cols);
        }
        return ql;
    }

    template <typename Fn>
    void timed_op(double& bucket_ms, Fn&& fn) {
        if (!profiling_enabled) {
            fn();
            return;
        }
        HALO_HIP_CHECK(hipEventRecord(prof_ev0, stream));
        fn();
        HALO_HIP_CHECK(hipEventRecord(prof_ev1, stream));
        HALO_HIP_CHECK(hipEventSynchronize(prof_ev1));
        float ms = 0.0f;
        HALO_HIP_CHECK(hipEventElapsedTime(&ms, prof_ev0, prof_ev1));
        bucket_ms += static_cast<double>(ms);
        prof.total_ms += static_cast<double>(ms);
        prof.launches += 1;
    }

    void run_gemv(const QuantLinear& q, const hip_bfloat16* x, hip_bfloat16* y,
                  int epilogue = 0, const hip_bfloat16* gate = nullptr) {
        using namespace halo_dory2_ops;
        timed_op(prof.gemv_gemm_ms, [&]() {
            if (q.kind == QuantLinear::Kind::U4A16) {
                if (epilogue == 0) launch_u4a16_g32_gemv(q.u4_qw, q.u4_sc, q.u4_mn, x, y, q.rows, q.cols, stream);
                else if (epilogue == 1) launch_u4a16_g32_gemv_relu2(q.u4_qw, q.u4_sc, q.u4_mn, x, y, q.rows, q.cols, stream);
                else if (epilogue == 2) launch_u4a16_g32_gemv_add(q.u4_qw, q.u4_sc, q.u4_mn, x, y, q.rows, q.cols, stream);
                else if (epilogue == 3) launch_u4a16_g32_gemv_gated_add(q.u4_qw, q.u4_sc, q.u4_mn, x, gate, y, q.rows, q.cols, stream);
                else launch_u4a16_g32_gemv_gated_store(q.u4_qw, q.u4_sc, q.u4_mn, x, gate, y, q.rows, q.cols, stream);
            } else if (q.kind == QuantLinear::Kind::NVFP4_G16) {
                if (epilogue == 0) launch_nvfp4_g16_gemv(q.fp4_qw, q.fp4_sc, q.fp4_row, x, y, q.rows, q.cols, stream);
                else if (epilogue == 1) launch_nvfp4_g16_gemv_relu2(q.fp4_qw, q.fp4_sc, q.fp4_row, x, y, q.rows, q.cols, stream);
                else if (epilogue == 2) launch_nvfp4_g16_gemv_add(q.fp4_qw, q.fp4_sc, q.fp4_row, x, y, q.rows, q.cols, stream);
                else if (epilogue == 3) launch_nvfp4_g16_gemv_gated_add(q.fp4_qw, q.fp4_sc, q.fp4_row, x, gate, y, q.rows, q.cols, stream);
                else launch_nvfp4_g16_gemv_gated_store(q.fp4_qw, q.fp4_sc, q.fp4_row, x, gate, y, q.rows, q.cols, stream);
            } else if (q.kind == QuantLinear::Kind::Q6A16_G32) {
                if (epilogue == 0) launch_q6a16_g32_gemv(q.q6_lo, q.q6_hi, q.q6_sc, x, y, q.rows, q.cols, stream);
                else if (epilogue == 1) launch_q6a16_g32_gemv_relu2(q.q6_lo, q.q6_hi, q.q6_sc, x, y, q.rows, q.cols, stream);
                else if (epilogue == 2) launch_q6a16_g32_gemv_add(q.q6_lo, q.q6_hi, q.q6_sc, x, y, q.rows, q.cols, stream);
                else if (epilogue == 3) launch_q6a16_g32_gemv_gated_add(q.q6_lo, q.q6_hi, q.q6_sc, x, gate, y, q.rows, q.cols, stream);
                else launch_q6a16_g32_gemv_gated_store(q.q6_lo, q.q6_hi, q.q6_sc, x, gate, y, q.rows, q.cols, stream);
            } else if (q.kind == QuantLinear::Kind::W8A16) {
                if (epilogue == 0) launch_w8a16_gemv(q.w8_q, q.w8_sc, x, y, q.rows, q.cols, stream);
                else if (epilogue == 1) launch_w8a16_gemv_relu2(q.w8_q, q.w8_sc, x, y, q.rows, q.cols, stream);
                else if (epilogue == 2) launch_w8a16_gemv_add(q.w8_q, q.w8_sc, x, y, q.rows, q.cols, stream);
                else if (epilogue == 3) launch_w8a16_gemv_gated_add(q.w8_q, q.w8_sc, x, gate, y, q.rows, q.cols, stream);
                else launch_w8a16_gemv_gated_store(q.w8_q, q.w8_sc, x, gate, y, q.rows, q.cols, stream);
            } else {
                if (epilogue == 0) launch_bf16_gemv(q.bf16_w, x, y, q.rows, q.cols, stream);
                else if (epilogue == 1) launch_bf16_gemv_relu2(q.bf16_w, x, y, q.rows, q.cols, stream);
                else if (epilogue == 2) launch_bf16_gemv_add(q.bf16_w, x, y, q.rows, q.cols, stream);
                else if (epilogue == 3) launch_bf16_gemv_gated_add(q.bf16_w, x, gate, y, q.rows, q.cols, stream);
                else launch_bf16_gemv_gated_store(q.bf16_w, x, gate, y, q.rows, q.cols, stream);
            }
        });
    }

    void load_tune_cache_once() {
        if (tune_cache_loaded) return;
        tune_cache_loaded = true;
        if (tune_cache_path.empty()) return;
        FILE* f = std::fopen(tune_cache_path.c_str(), "rb");
        if (!f) return;
        uint32_t magic = 0, ver = 0, cnt = 0;
        int lt_ver = 0;
        hipblasLtGetVersion(lt, &lt_ver);
        if (std::fread(&magic, 4, 1, f) != 1 || std::fread(&ver, 4, 1, f) != 1 ||
            std::fread(&cnt, 4, 1, f) != 1 || magic != 0x4E543244u ||
            ver != static_cast<uint32_t>(lt_ver) || cnt > 4096) {
            std::fclose(f);
            return;
        }
        for (uint32_t i = 0; i < cnt; ++i) {
            uint64_t key = 0;
            hipblasLtMatmulAlgo_t algo{};
            if (std::fread(&key, sizeof(key), 1, f) != 1 ||
                std::fread(&algo, sizeof(algo), 1, f) != 1) break;
            saved_algos[key] = algo;
        }
        std::fclose(f);
    }

    void save_tune_cache() {
        if (tune_cache_path.empty()) return;
        FILE* f = std::fopen(tune_cache_path.c_str(), "wb");
        if (!f) return;
        const uint32_t magic = 0x4E543244u;  // "D2TN"
        int lt_ver = 0;
        hipblasLtGetVersion(lt, &lt_ver);
        const uint32_t ver = static_cast<uint32_t>(lt_ver);
        const uint32_t cnt = static_cast<uint32_t>(saved_algos.size());
        std::fwrite(&magic, 4, 1, f);
        std::fwrite(&ver, 4, 1, f);
        std::fwrite(&cnt, 4, 1, f);
        for (const auto& kv : saved_algos) {
            std::fwrite(&kv.first, sizeof(kv.first), 1, f);
            std::fwrite(&kv.second, sizeof(kv.second), 1, f);
        }
        std::fclose(f);
    }

    const GemmPlan& ensure_gemm_plan(const hip_bfloat16* X, const hip_bfloat16* W, hip_bfloat16* Y, int M, int N, int K) {
        const uint64_t key = gemm_key(M, N, K);
        auto it = gemm_cache.find(key);
        if (it != gemm_cache.end()) return it->second;

        load_tune_cache_once();
        GemmPlan p{};
        hipblasOperation_t transT = HIPBLAS_OP_T, transN = HIPBLAS_OP_N;
        hipblasLtMatmulDescCreate(&p.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F);
        hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &transT, sizeof(transT));
        hipblasLtMatmulDescSetAttribute(p.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN));
        hipblasLtMatrixLayoutCreate(&p.layA, HIP_R_16BF, K, N, K);
        hipblasLtMatrixLayoutCreate(&p.layB, HIP_R_16BF, K, M, K);
        hipblasLtMatrixLayoutCreate(&p.layC, HIP_R_16BF, N, M, N);

        auto sit = saved_algos.find(key);
        if (sit != saved_algos.end()) {
            p.algo = sit->second;
            return gemm_cache.emplace(key, p).first->second;
        }

        hipblasLtMatmulPreference_t pref = nullptr;
        hipblasLtMatmulPreferenceCreate(&pref);
        hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &lt_ws_bytes, sizeof(lt_ws_bytes));
        constexpr int kMaxHeur = 8;
        hipblasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        hipblasLtMatmulAlgoGetHeuristic(lt, p.desc, p.layA, p.layB, p.layC, p.layC, pref, kMaxHeur, heurs, &returned);
        hipblasLtMatmulPreferenceDestroy(pref);
        if (returned == 0) {
            std::fprintf(stderr, "[dory2] no hipBLASLt heuristic for M=%d N=%d K=%d\n", M, N, K);
            std::abort();
        }
        p.algo = heurs[0].algo;
        if (returned > 1 && M >= 16) {
            float best_ms = 1.0e30f;
            const float alpha = 1.0f, beta = 0.0f;
            for (int i = 0; i < returned; ++i) {
                if (heurs[i].state != HIPBLAS_STATUS_SUCCESS || heurs[i].workspaceSize > lt_ws_bytes) continue;
                hipblasStatus_t st = hipblasLtMatmul(
                    lt, p.desc, &alpha, W, p.layA, X, p.layB, &beta, Y, p.layC, Y, p.layC,
                    &heurs[i].algo, lt_ws, lt_ws_bytes, stream);
                if (st != HIPBLAS_STATUS_SUCCESS) continue;
                HALO_HIP_CHECK(hipEventRecord(tune_ev0, stream));
                for (int r = 0; r < 3; ++r) {
                    hipblasLtMatmul(lt, p.desc, &alpha, W, p.layA, X, p.layB, &beta, Y, p.layC, Y, p.layC,
                                    &heurs[i].algo, lt_ws, lt_ws_bytes, stream);
                }
                HALO_HIP_CHECK(hipEventRecord(tune_ev1, stream));
                HALO_HIP_CHECK(hipEventSynchronize(tune_ev1));
                float ms = 0.0f;
                HALO_HIP_CHECK(hipEventElapsedTime(&ms, tune_ev0, tune_ev1));
                if (ms < best_ms) {
                    best_ms = ms;
                    p.algo = heurs[i].algo;
                }
            }
        }
        saved_algos[key] = p.algo;
        save_tune_cache();
        return gemm_cache.emplace(key, p).first->second;
    }

    void gemm_bf16_nt(const hip_bfloat16* X, const hip_bfloat16* W, hip_bfloat16* Y, int M, int N, int K) {
        const float alpha = 1.0f, beta = 0.0f;
        const GemmPlan& p = ensure_gemm_plan(X, W, Y, M, N, K);
        hipblasLtMatmul(lt, p.desc, &alpha, W, p.layA, X, p.layB, &beta, Y, p.layC, Y, p.layC,
                        &p.algo, lt_ws, lt_ws_bytes, stream);
    }

    void run_gemm_smallm(const QuantLinear& q, const hip_bfloat16* x, hip_bfloat16* y,
                         int m, int epilogue = 0, const hip_bfloat16* gate = nullptr) {
        using namespace halo_dory2_ops;
        timed_op(prof.gemv_gemm_ms, [&]() {
            if (q.kind == QuantLinear::Kind::U4A16) {
                launch_u4a16_g32_gemm_smallm(q.u4_qw, q.u4_sc, q.u4_mn, x, y, q.rows, q.cols, m, epilogue, gate, stream);
            } else if (q.kind == QuantLinear::Kind::NVFP4_G16) {
                launch_nvfp4_g16_gemm_smallm(q.fp4_qw, q.fp4_sc, q.fp4_row, x, y, q.rows, q.cols, m, epilogue, gate, stream);
            } else if (q.kind == QuantLinear::Kind::Q6A16_G32) {
                launch_q6a16_g32_gemm_smallm(q.q6_lo, q.q6_hi, q.q6_sc, x, y, q.rows, q.cols, m, epilogue, gate, stream);
            } else if (q.kind == QuantLinear::Kind::W8A16) {
                launch_w8a16_gemm_smallm(q.w8_q, q.w8_sc, x, y, q.rows, q.cols, m, epilogue, gate, stream);
            } else {
                launch_bf16_gemm_smallm(q.bf16_w, x, y, q.rows, q.cols, m, epilogue, gate, stream);
            }
        });
    }

    void run_gemm_batch(const QuantLinear& q, const hip_bfloat16* x, hip_bfloat16* y, int n_tokens) {
        if (n_tokens == 1) {
            run_gemv(q, x, y);
            return;
        }
        if (n_tokens >= 2 && n_tokens <= 4) {
            run_gemm_smallm(q, x, y, n_tokens, 0, nullptr);
            return;
        }
        const hip_bfloat16* w_bf16 = q.bf16_w;
        if (q.kind == QuantLinear::Kind::U4A16) {
            timed_op(prof.dequant_ms, [&]() {
                halo_dory2_ops::launch_u4a16_g32_dequant_bf16(
                    q.u4_qw, q.u4_sc, q.u4_mn, d_dequant,
                    static_cast<size_t>(q.rows) * (q.cols >> 5), stream);
            });
            w_bf16 = d_dequant;
        } else if (q.kind == QuantLinear::Kind::NVFP4_G16) {
            timed_op(prof.dequant_ms, [&]() {
                halo_dory2_ops::launch_nvfp4_g16_dequant_bf16(
                    q.fp4_qw, q.fp4_sc, q.fp4_row, d_dequant,
                    static_cast<size_t>(q.rows) * (q.cols >> 5), q.cols >> 5, stream);
            });
            w_bf16 = d_dequant;
        } else if (q.kind == QuantLinear::Kind::Q6A16_G32) {
            timed_op(prof.dequant_ms, [&]() {
                halo_dory2_ops::launch_q6a16_g32_dequant_bf16(
                    q.q6_lo, q.q6_hi, q.q6_sc, d_dequant,
                    static_cast<size_t>(q.rows) * (q.cols >> 5), stream);
            });
            w_bf16 = d_dequant;
        } else if (q.kind == QuantLinear::Kind::W8A16) {
            timed_op(prof.dequant_ms, [&]() {
                halo_dory2_ops::launch_w8a16_dequant_bf16(
                    q.w8_q, q.w8_sc, d_dequant,
                    static_cast<size_t>(q.rows) * (q.cols >> 4), q.cols >> 4, stream);
            });
            w_bf16 = d_dequant;
        }
        (void)ensure_gemm_plan(x, w_bf16, y, n_tokens, q.rows, q.cols);
        timed_op(prof.gemv_gemm_ms, [&]() {
            gemm_bf16_nt(x, w_bf16, y, n_tokens, q.rows, q.cols);
        });
    }

    void ensure_wy_alloc() {
        if (wy_alloc_done) return;
        const size_t max_chunks = static_cast<size_t>(kPrefillChunk) / 16;
        const size_t chv = max_chunks * kGdpVHeads;
        d_wy_W = alloc_dev<hip_bfloat16>(chv * 48 * 64);
        d_wy_U0 = alloc_dev<hip_bfloat16>(chv * 48 * 32);
        d_wy_Kend = alloc_dev<hip_bfloat16>(chv * 48 * 64);
        d_wy_Qsc = alloc_dev<hip_bfloat16>(chv * 16 * 64);
        d_wy_Mqk = alloc_dev<hip_bfloat16>(chv * 16 * 48);
        d_wy_decay = alloc_dev<float>(chv);
        wy_alloc_done = true;
    }

    void run_layer_forward(int p, int loop_k, int cond_idx, int n_tokens, int pos0,
                           bool is_decode, bool record_verify_ckpt = false,
                           bool use_dev_pos = false) {
        using namespace halo_dory2_ops;
        const LayerWeights& L = layers[p];
        const bool is_smallm = (!is_decode && n_tokens >= 2 && n_tokens <= 4);

        if (p < kInputLayers) {
            timed_op(prof.norm_seam_ms, [&]() {
                launch_rmsnorm(d_h, L.norm, d_norm, n_tokens, kHidden, stream);
            });
        } else {
            const hip_bfloat16* sc = L.cond_scale + static_cast<size_t>(cond_idx) * kHidden;
            const hip_bfloat16* sh = L.cond_shift + static_cast<size_t>(cond_idx) * kHidden;
            const hip_bfloat16* ag = L.cond_adapter_gate + static_cast<size_t>(cond_idx) * kAdapterRank;
            timed_op(prof.norm_seam_ms, [&]() {
                launch_rmsnorm_film(d_h, L.norm, sc, sh, d_norm, n_tokens, kHidden, stream);
            });
            if (is_decode) {
                run_gemv(L.adapter_down, d_norm, d_adapter, 4, ag);
                run_gemv(L.adapter_up, d_adapter, d_norm, 2);
            } else if (is_smallm) {
                run_gemm_smallm(L.adapter_down, d_norm, d_adapter, n_tokens, 4, ag);
                run_gemm_smallm(L.adapter_up, d_adapter, d_norm, n_tokens, 2, nullptr);
            } else {
                run_gemm_batch(L.adapter_down, d_norm, d_adapter, n_tokens);
                timed_op(prof.norm_seam_ms, [&]() {
                    launch_adapter_gate_mul(d_adapter, ag, d_adapter, n_tokens, kAdapterRank, stream);
                });
                run_gemm_batch(L.adapter_up, d_adapter, d_tmp, n_tokens);
                timed_op(prof.norm_seam_ms, [&]() {
                    launch_residual_add(d_norm, d_tmp, n_tokens * kHidden, stream);
                });
            }
        }

        const hip_bfloat16* out_gate = (p >= kInputLayers)
            ? (L.cond_gate + static_cast<size_t>(cond_idx) * kHidden)
            : nullptr;

        if (L.kind == 'M') {
            const int gslot = L.gdp_slot_base + loop_k * L.gdp_slot_stride;
            if (is_decode) {
                FusedProjBatch batch{};
                push_fused_proj(batch, L.gdp_v, d_conv_in);
                push_fused_proj(batch, L.gdp_k, d_conv_in + kGdpM * kGdpValTotal);
                push_fused_proj(batch, L.gdp_q, d_conv_in + kGdpM * kGdpValTotal + kGdpM * kGdpKeyTotal);
                push_fused_proj(batch, L.gdp_z, d_gdp_z);
                push_fused_proj(batch, L.gdp_b, d_gdp_b);
                push_fused_proj(batch, L.gdp_a, d_gdp_a);
                timed_op(prof.gemv_gemm_ms, [&]() {
                    launch_fused_multi_gemv(batch, d_norm, kHidden, stream);
                });
                timed_op(prof.gdp_conv_ms, [&]() {
                    launch_gdp_conv1d_silu_decode(d_conv_in, gdp_conv_states[gslot], L.gdp_conv_w, d_conv_out, kGdpConvDim, stream);
                });
                timed_op(prof.gdp_rec_ms, [&]() {
                    launch_gdp_recurrent(d_conv_out, d_gdp_b, d_gdp_a, L.gdp_neg_A, L.gdp_dt_bias, gdp_states[gslot], d_gdp_o, 1, stream);
                });
                timed_op(prof.gdp_norm_ms, [&]() {
                    launch_gdp_gated_group_rmsnorm(d_gdp_o, d_gdp_z, L.gdp_norm, d_tmp, 1, kGdpValTotal, kGdpGroupSize, stream);
                });
                if (out_gate) run_gemv(L.gdp_out, d_tmp, d_h, 3, out_gate);
                else run_gemv(L.gdp_out, d_tmp, d_h, 2);
            } else {
                // Batched prefill: zero-copy split-input conv1d
                if (is_smallm) {
                    FusedProjBatch batch{};
                    push_fused_proj(batch, L.gdp_v, d_gdp_v);
                    push_fused_proj(batch, L.gdp_k, d_gdp_k);
                    push_fused_proj(batch, L.gdp_q, d_gdp_q);
                    push_fused_proj(batch, L.gdp_z, d_gdp_z);
                    push_fused_proj(batch, L.gdp_b, d_gdp_b);
                    push_fused_proj(batch, L.gdp_a, d_gdp_a);
                    timed_op(prof.gemv_gemm_ms, [&]() {
                        launch_fused_multi_gemm_smallm(batch, d_norm, kHidden, n_tokens, stream);
                    });
                } else {
                    run_gemm_batch(L.gdp_v, d_norm, d_gdp_v, n_tokens);
                    run_gemm_batch(L.gdp_k, d_norm, d_gdp_k, n_tokens);
                    run_gemm_batch(L.gdp_q, d_norm, d_gdp_q, n_tokens);
                    run_gemm_batch(L.gdp_z, d_norm, d_gdp_z, n_tokens);
                    run_gemm_batch(L.gdp_b, d_norm, d_gdp_b, n_tokens);
                    run_gemm_batch(L.gdp_a, d_norm, d_gdp_a, n_tokens);
                }
                timed_op(prof.gdp_conv_ms, [&]() {
                    if (record_verify_ckpt) {
                        launch_gdp_conv1d_silu_prefill_split_ckpt(
                            d_gdp_v, d_gdp_k, d_gdp_q, gdp_conv_states[gslot], L.gdp_conv_w,
                            d_conv_out, verify_conv_ckpts[gslot], n_tokens, stream);
                        HALO_HIP_CHECK(hipMemcpyAsync(
                            verify_saved_conv_out[gslot], d_conv_out,
                            static_cast<size_t>(n_tokens) * kGdpConvDim * sizeof(hip_bfloat16),
                            hipMemcpyDeviceToDevice, stream));
                        HALO_HIP_CHECK(hipMemcpyAsync(
                            verify_saved_b[gslot], d_gdp_b,
                            static_cast<size_t>(n_tokens) * kGdpM * kGdpVHeads * sizeof(hip_bfloat16),
                            hipMemcpyDeviceToDevice, stream));
                        HALO_HIP_CHECK(hipMemcpyAsync(
                            verify_saved_a[gslot], d_gdp_a,
                            static_cast<size_t>(n_tokens) * kGdpVHeads * sizeof(hip_bfloat16),
                            hipMemcpyDeviceToDevice, stream));
                    } else {
                        launch_gdp_conv1d_silu_prefill_split(d_gdp_v, d_gdp_k, d_gdp_q, gdp_conv_states[gslot], L.gdp_conv_w, d_conv_out, n_tokens, stream);
                    }
                });
                const bool use_wy = (use_wy_gdp && !record_verify_ckpt && n_tokens >= 32);
                if (use_wy) ensure_wy_alloc();
                timed_op(prof.gdp_rec_ms, [&]() {
                    if (use_wy) {
                        launch_gdp_wy_prefill(
                            d_conv_out, d_gdp_b, d_gdp_a, L.gdp_neg_A, L.gdp_dt_bias,
                            gdp_states[gslot], d_gdp_o, n_tokens,
                            d_wy_W, d_wy_U0, d_wy_Kend, d_wy_Qsc, d_wy_Mqk, d_wy_decay, stream);
                    } else {
                        launch_gdp_recurrent(d_conv_out, d_gdp_b, d_gdp_a, L.gdp_neg_A, L.gdp_dt_bias, gdp_states[gslot], d_gdp_o, n_tokens, stream);
                    }
                });
                timed_op(prof.gdp_norm_ms, [&]() {
                    launch_gdp_gated_group_rmsnorm(d_gdp_o, d_gdp_z, L.gdp_norm, d_tmp, n_tokens, kGdpValTotal, kGdpGroupSize, stream);
                });
                if (is_smallm) {
                    if (out_gate) run_gemm_smallm(L.gdp_out, d_tmp, d_h, n_tokens, 3, out_gate);
                    else run_gemm_smallm(L.gdp_out, d_tmp, d_h, n_tokens, 2, nullptr);
                } else {
                    run_gemm_batch(L.gdp_out, d_tmp, d_norm, n_tokens);
                    timed_op(prof.norm_seam_ms, [&]() {
                        if (out_gate) launch_gated_residual_add(d_h, d_norm, out_gate, n_tokens, kHidden, stream);
                        else launch_residual_add(d_h, d_norm, n_tokens * kHidden, stream);
                    });
                }
            }
        } else if (L.kind == '*') {
            const int kslot = L.kv_slot_base + loop_k * L.kv_slot_stride;
            if (is_decode) {
                FusedProjBatch batch{};
                push_fused_proj(batch, L.attn_q, d_attn_q);
                push_fused_proj(batch, L.attn_k, d_attn_k);
                push_fused_proj(batch, L.attn_v, d_attn_v);
                timed_op(prof.gemv_gemm_ms, [&]() {
                    launch_fused_multi_gemv(batch, d_norm, kHidden, stream);
                });
                timed_op(prof.gqa_ms, [&]() {
                    launch_kv_write_one(d_attn_k, d_attn_v, k_caches[kslot], v_caches[kslot], d_pos, kKvHeads, max_ctx, kHeadDim, stream);
                });
                timed_op(prof.gqa_ms, [&]() {
                    launch_gqa_decode(d_attn_q, k_caches[kslot], v_caches[kslot], d_seq_len, d_gqa_partial, d_attn_o, kQHeads, max_ctx, stream);
                });
                if (out_gate) run_gemv(L.attn_o, d_attn_o, d_h, 3, out_gate);
                else run_gemv(L.attn_o, d_attn_o, d_h, 2);
            } else {
                if (is_smallm) {
                    FusedProjBatch batch{};
                    push_fused_proj(batch, L.attn_q, d_attn_q);
                    push_fused_proj(batch, L.attn_k, d_attn_k);
                    push_fused_proj(batch, L.attn_v, d_attn_v);
                    timed_op(prof.gemv_gemm_ms, [&]() {
                        launch_fused_multi_gemm_smallm(batch, d_norm, kHidden, n_tokens, stream);
                    });
                } else {
                    run_gemm_batch(L.attn_q, d_norm, d_attn_q, n_tokens);
                    run_gemm_batch(L.attn_k, d_norm, d_attn_k, n_tokens);
                    run_gemm_batch(L.attn_v, d_norm, d_attn_v, n_tokens);
                }
                timed_op(prof.gqa_ms, [&]() {
                    if (use_dev_pos) {
                        launch_kv_write_batch_dev(d_attn_k, d_attn_v, k_caches[kslot], v_caches[kslot], d_pos, n_tokens, kKvHeads, max_ctx, kHeadDim, stream);
                    } else {
                        launch_kv_write_batch(d_attn_k, d_attn_v, k_caches[kslot], v_caches[kslot], pos0, n_tokens, kKvHeads, max_ctx, kHeadDim, stream);
                    }
                });
                timed_op(prof.gqa_ms, [&]() {
                    if (use_dev_pos) {
                        launch_gqa_prefill_causal_dev(d_attn_q, k_caches[kslot], v_caches[kslot], d_attn_o, d_pos, n_tokens, max_ctx, stream);
                    } else {
                        launch_gqa_prefill_causal(d_attn_q, k_caches[kslot], v_caches[kslot], d_attn_o, pos0, n_tokens, max_ctx, stream);
                    }
                });
                if (is_smallm) {
                    if (out_gate) run_gemm_smallm(L.attn_o, d_attn_o, d_h, n_tokens, 3, out_gate);
                    else run_gemm_smallm(L.attn_o, d_attn_o, d_h, n_tokens, 2, nullptr);
                } else {
                    run_gemm_batch(L.attn_o, d_attn_o, d_tmp, n_tokens);
                    timed_op(prof.norm_seam_ms, [&]() {
                        if (out_gate) launch_gated_residual_add(d_h, d_tmp, out_gate, n_tokens, kHidden, stream);
                        else launch_residual_add(d_h, d_tmp, n_tokens * kHidden, stream);
                    });
                }
            }
        } else {
            if (is_decode) {
                run_gemv(L.mlp_up, d_norm, d_mlp, 1);  // fused relu2
                if (out_gate) run_gemv(L.mlp_down, d_mlp, d_h, 3, out_gate);
                else run_gemv(L.mlp_down, d_mlp, d_h, 2);
            } else if (is_smallm) {
                run_gemm_smallm(L.mlp_up, d_norm, d_mlp, n_tokens, 1, nullptr);
                if (out_gate) run_gemm_smallm(L.mlp_down, d_mlp, d_h, n_tokens, 3, out_gate);
                else run_gemm_smallm(L.mlp_down, d_mlp, d_h, n_tokens, 2, nullptr);
            } else {
                run_gemm_batch(L.mlp_up, d_norm, d_mlp, n_tokens);
                timed_op(prof.norm_seam_ms, [&]() {
                    launch_relu2(d_mlp, n_tokens * kInter, stream);
                });
                run_gemm_batch(L.mlp_down, d_mlp, d_tmp, n_tokens);
                timed_op(prof.norm_seam_ms, [&]() {
                    if (out_gate) launch_gated_residual_add(d_h, d_tmp, out_gate, n_tokens, kHidden, stream);
                    else launch_residual_add(d_h, d_tmp, n_tokens * kHidden, stream);
                });
            }
        }
    }

    void run_forward(int n_tokens, int pos0, bool is_decode,
                     bool all_token_logits = false, bool record_verify_ckpt = false,
                     bool use_dev_pos = false) {
        using namespace halo_dory2_ops;
        const int loops = active_loops;

        for (int p = 0; p < kInputLayers; ++p) {
            run_layer_forward(p, 0, 0, n_tokens, pos0, is_decode, record_verify_ckpt, use_dev_pos);
        }
        timed_op(prof.norm_seam_ms, [&]() {
            HALO_HIP_CHECK(hipMemcpyAsync(d_input_h, d_h, static_cast<size_t>(n_tokens) * kHidden * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream));
            HALO_HIP_CHECK(hipMemcpyAsync(d_state, d_h, static_cast<size_t>(n_tokens) * kHidden * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        });

        for (int k = 0; k < loops; ++k) {
            const int s = cond_slot(loops, k);
            timed_op(prof.norm_seam_ms, [&]() {
                launch_seam_entry(
                    d_state, d_input_h, seam_entry_norm,
                    seam_entry_scale + static_cast<size_t>(s) * kHidden,
                    seam_entry_shift + static_cast<size_t>(s) * kHidden,
                    seam_input_mix + static_cast<size_t>(s) * kHidden,
                    d_loop_input, d_h, n_tokens, kHidden, k, stream);
            });
            for (int p = kInputLayers; p < kInputLayers + kRecLayers; ++p) {
                run_layer_forward(p, k, s, n_tokens, pos0, is_decode, record_verify_ckpt, use_dev_pos);
            }
            run_gemm_batch(state_proj, d_loop_input, d_tmp, n_tokens);
            timed_op(prof.norm_seam_ms, [&]() {
                launch_state_update_exit(
                    d_state, d_h, d_tmp, state_proj_bias, state_alpha,
                    seam_exit_gate + static_cast<size_t>(s) * kHidden,
                    n_tokens, kHidden, stream);
            });
        }

        timed_op(prof.norm_seam_ms, [&]() {
            HALO_HIP_CHECK(hipMemcpyAsync(d_h, d_state, static_cast<size_t>(n_tokens) * kHidden * sizeof(hip_bfloat16), hipMemcpyDeviceToDevice, stream));
        });
        const int out_cond = loops - 1;
        for (int p = kInputLayers + kRecLayers; p < kLayers; ++p) {
            run_layer_forward(p, 0, out_cond, n_tokens, pos0, is_decode, record_verify_ckpt, use_dev_pos);
        }

        if (all_token_logits && n_tokens >= 2 && n_tokens <= 4) {
            timed_op(prof.lm_head_ms, [&]() {
                launch_rmsnorm(d_h, norm_f, d_norm, n_tokens, kHidden, stream);
                if (lm_head.kind == QuantLinear::Kind::W8A16) {
                    launch_w8a16_lm_head_smallm(lm_head.w8_q, lm_head.w8_sc, d_norm, d_logits_multi, kVocab, kHidden, n_tokens, stream);
                } else if (lm_head.kind == QuantLinear::Kind::NVFP4_G16) {
                    launch_nvfp4_g16_lm_head_smallm(lm_head.fp4_qw, lm_head.fp4_sc, lm_head.fp4_row, d_norm, d_logits_multi, kVocab, kHidden, n_tokens, stream);
                } else if (lm_head.kind == QuantLinear::Kind::Q6A16_G32) {
                    launch_q6a16_g32_lm_head_smallm(lm_head.q6_lo, lm_head.q6_hi, lm_head.q6_sc, d_norm, d_logits_multi, kVocab, kHidden, n_tokens, stream);
                } else if (lm_head.kind == QuantLinear::Kind::U4A16) {
                    launch_u4a16_g32_lm_head_smallm(lm_head.u4_qw, lm_head.u4_sc, lm_head.u4_mn, d_norm, d_logits_multi, kVocab, kHidden, n_tokens, stream);
                } else {
                    launch_bf16_lm_head_smallm(lm_head.bf16_w, d_norm, d_logits_multi, kVocab, kHidden, n_tokens, stream);
                }
            });
        } else {
            const hip_bfloat16* last_h = d_h + static_cast<size_t>(n_tokens - 1) * kHidden;
            timed_op(prof.lm_head_ms, [&]() {
                launch_rmsnorm(last_h, norm_f, d_norm, 1, kHidden, stream);
                if (lm_head.kind == QuantLinear::Kind::W8A16) {
                    launch_w8a16_lm_head(lm_head.w8_q, lm_head.w8_sc, d_norm, d_logits, kVocab, kHidden, stream);
                } else if (lm_head.kind == QuantLinear::Kind::NVFP4_G16) {
                    launch_nvfp4_g16_lm_head(lm_head.fp4_qw, lm_head.fp4_sc, lm_head.fp4_row, d_norm, d_logits, kVocab, kHidden, stream);
                } else if (lm_head.kind == QuantLinear::Kind::Q6A16_G32) {
                    launch_q6a16_g32_lm_head(lm_head.q6_lo, lm_head.q6_hi, lm_head.q6_sc, d_norm, d_logits, kVocab, kHidden, stream);
                } else if (lm_head.kind == QuantLinear::Kind::U4A16) {
                    launch_u4a16_g32_lm_head(lm_head.u4_qw, lm_head.u4_sc, lm_head.u4_mn, d_norm, d_logits, kVocab, kHidden, stream);
                } else {
                    launch_bf16_lm_head(lm_head.bf16_w, d_norm, d_logits, kVocab, kHidden, stream);
                }
            });
        }
    }

    void ensure_verify_alloc() {
        if (verify_alloc_done) return;
        const size_t gdp_elems = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim;
        const size_t conv_elems = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1);
        backup_gdp_states.resize(num_gdp_slots);
        backup_conv_states.resize(num_gdp_slots);
        verify_conv_ckpts.resize(num_gdp_slots);
        verify_saved_conv_out.resize(num_gdp_slots);
        verify_saved_b.resize(num_gdp_slots);
        verify_saved_a.resize(num_gdp_slots);
        for (int i = 0; i < num_gdp_slots; ++i) {
            backup_gdp_states[i] = alloc_dev<float>(gdp_elems);
            backup_conv_states[i] = alloc_dev<float>(conv_elems);
            verify_conv_ckpts[i] = alloc_dev<float>(static_cast<size_t>(kMaxVerifyM) * conv_elems);
            verify_saved_conv_out[i] = alloc_dev<hip_bfloat16>(static_cast<size_t>(kMaxVerifyM) * kGdpConvDim);
            verify_saved_b[i] = alloc_dev<hip_bfloat16>(static_cast<size_t>(kMaxVerifyM) * kGdpM * kGdpVHeads);
            verify_saved_a[i] = alloc_dev<hip_bfloat16>(static_cast<size_t>(kMaxVerifyM) * kGdpVHeads);
        }
        if (!d_logits_multi) {
            d_logits_multi = alloc_dev<float>(static_cast<size_t>(kMaxVerifyM) * kVocab);
        }
        verify_alloc_done = true;
    }

    std::vector<int> active_gdp_slots(int loops) const {
        std::vector<int> slots;
        slots.reserve(kLayers);
        for (int p = 0; p < kLayers; ++p) {
            const LayerWeights& L = layers[p];
            if (L.kind != 'M') continue;
            if (p >= kInputLayers && p < kInputLayers + kRecLayers) {
                for (int k = 0; k < loops; ++k) slots.push_back(L.gdp_slot_base + k * L.gdp_slot_stride);
            } else {
                slots.push_back(L.gdp_slot_base);
            }
        }
        return slots;
    }

    void backup_active_gdp(const std::vector<int>& slots) {
        const size_t gdp_bytes = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim * sizeof(float);
        const size_t conv_bytes = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1) * sizeof(float);
        for (int s : slots) {
            HALO_HIP_CHECK(hipMemcpyAsync(backup_gdp_states[s], gdp_states[s], gdp_bytes, hipMemcpyDeviceToDevice, stream));
            HALO_HIP_CHECK(hipMemcpyAsync(backup_conv_states[s], gdp_conv_states[s], conv_bytes, hipMemcpyDeviceToDevice, stream));
        }
    }

    void restore_active_gdp(const std::vector<int>& slots) {
        const size_t gdp_bytes = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim * sizeof(float);
        const size_t conv_bytes = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1) * sizeof(float);
        for (int s : slots) {
            HALO_HIP_CHECK(hipMemcpyAsync(gdp_states[s], backup_gdp_states[s], gdp_bytes, hipMemcpyDeviceToDevice, stream));
            HALO_HIP_CHECK(hipMemcpyAsync(gdp_conv_states[s], backup_conv_states[s], conv_bytes, hipMemcpyDeviceToDevice, stream));
        }
    }
};

extern "C" {

HaloDory2Engine* halo_dory2_create(const char* weights_path,
                                   const char* embed_path,
                                   const HaloDory2Config* cfg) {
    if (!weights_path || !embed_path) return nullptr;
    StMappedFile sf;
    if (!sf.open(weights_path)) {
        std::fprintf(stderr, "[dory2] failed to open weights: %s\n", weights_path);
        return nullptr;
    }

    int efd = ::open(embed_path, O_RDONLY);
    if (efd < 0) {
        std::fprintf(stderr, "[dory2] failed to open embed: %s\n", embed_path);
        sf.close();
        return nullptr;
    }
    struct stat est{};
    const size_t expected_emb = static_cast<size_t>(kVocab) * kHidden * sizeof(uint16_t);
    if (::fstat(efd, &est) != 0 || static_cast<size_t>(est.st_size) != expected_emb) {
        std::fprintf(stderr, "[dory2] embed size mismatch: expected %zu bytes\n", expected_emb);
        ::close(efd);
        sf.close();
        return nullptr;
    }
    void* ep = ::mmap(nullptr, expected_emb, PROT_READ, MAP_PRIVATE, efd, 0);
    if (ep == MAP_FAILED) {
        ::close(efd);
        sf.close();
        return nullptr;
    }

    auto* eng = new HaloDory2Engine();
    const char* nc_env = std::getenv("DORY2_GTT_NC");
    eng->use_gtt_nc = (nc_env != nullptr && std::strcmp(nc_env, "1") == 0);
    const char* wy_env = std::getenv("DORY2_GDP_WY");
    eng->use_wy_gdp = (wy_env != nullptr && std::strcmp(wy_env, "1") == 0);
    if (const char* tc = std::getenv("DORY2_TUNE_CACHE")) {
        eng->tune_cache_path = tc;
    }
    eng->embed_fd = efd;
    eng->embed_bytes = expected_emb;
    eng->embed_host = static_cast<const uint16_t*>(ep);

    if (cfg) {
        eng->max_ctx = cfg->max_ctx > 0 ? std::min(cfg->max_ctx, kMaxSupportedCtx) : kDefaultMaxCtx;
        eng->active_loops = (cfg->default_loops >= 1 && cfg->default_loops <= kMaxLoops) ? cfg->default_loops : 2;
        eng->kv_mode = (cfg->kv_mode == HALO_DORY2_KV_PER_LOOP) ? HALO_DORY2_KV_PER_LOOP : HALO_DORY2_KV_LAST_LOOP;
    }

    HALO_HIP_CHECK(hipStreamCreateWithFlags(&eng->stream, hipStreamNonBlocking));
    HALO_HIP_CHECK(hipEventCreate(&eng->prof_ev0));
    HALO_HIP_CHECK(hipEventCreate(&eng->prof_ev1));
    HALO_HIP_CHECK(hipEventCreate(&eng->tune_ev0));
    HALO_HIP_CHECK(hipEventCreate(&eng->tune_ev1));
    hipblasLtCreate(&eng->lt);
    eng->lt_ws = eng->alloc_dev<uint8_t>(eng->lt_ws_bytes);

    // Load global weights
    eng->norm_f = eng->upload_tensor<hip_bfloat16>(sf, "norm_f.weight", kHidden);
    eng->lm_head = eng->load_linear(sf, "lm_head", kVocab, kHidden);

    eng->seam_entry_norm = eng->upload_tensor<hip_bfloat16>(sf, "seam.entry_norm.weight", kHidden);
    eng->seam_entry_scale = eng->upload_tensor<hip_bfloat16>(sf, "seam.entry_scale", 10 * kHidden);
    eng->seam_entry_shift = eng->upload_tensor<hip_bfloat16>(sf, "seam.entry_shift", 10 * kHidden);
    eng->seam_input_mix = eng->upload_tensor<hip_bfloat16>(sf, "seam.input_mix", 10 * kHidden);
    eng->seam_exit_gate = eng->upload_tensor<hip_bfloat16>(sf, "seam.exit_gate", 10 * kHidden);

    eng->state_alpha = eng->upload_tensor<float>(sf, "state_update.alpha", kHidden);
    eng->state_proj_bias = eng->upload_tensor<float>(sf, "state_update.proj.bias", kHidden);
    eng->state_proj = eng->load_linear(sf, "state_update.proj", kHidden, kHidden);

    int kv_slot = 0;
    int gdp_slot = 0;
    for (int p = 0; p < kLayers; ++p) {
        LayerWeights& L = eng->layers[p];
        L.kind = kPattern[p];
        const std::string lp = "layers." + std::to_string(p);
        L.norm = eng->upload_tensor<hip_bfloat16>(sf, lp + ".norm.weight", kHidden);
        if (p >= kInputLayers) {
            const size_t nrows = (p < kInputLayers + kRecLayers) ? 10 : 4;
            L.cond_scale = eng->upload_tensor<hip_bfloat16>(sf, lp + ".cond_scale", nrows * kHidden);
            L.cond_shift = eng->upload_tensor<hip_bfloat16>(sf, lp + ".cond_shift", nrows * kHidden);
            L.cond_gate = eng->upload_tensor<hip_bfloat16>(sf, lp + ".cond_gate", nrows * kHidden);
            L.cond_adapter_gate = eng->upload_tensor<hip_bfloat16>(sf, lp + ".cond_adapter_gate", nrows * kAdapterRank);
            L.adapter_down = eng->load_linear(sf, lp + ".adapter.down_proj", kAdapterRank, kHidden);
            L.adapter_up = eng->load_linear(sf, lp + ".adapter.up_proj", kHidden, kAdapterRank);
        }
        if (L.kind == 'M') {
            const bool is_rec = (p >= kInputLayers && p < kInputLayers + kRecLayers);
            L.gdp_slot_base = gdp_slot;
            L.gdp_slot_stride = is_rec ? 1 : 0;
            const int nslots = is_rec ? kMaxLoops : 1;
            gdp_slot += nslots;
            for (int k = 0; k < nslots; ++k) eng->gdp_slot_layer.push_back(p);

            L.gdp_q = eng->load_linear(sf, lp + ".mixer.q_proj", kGdpKeyTotal, kHidden);
            L.gdp_k = eng->load_linear(sf, lp + ".mixer.k_proj", kGdpM * kGdpKeyTotal, kHidden);
            L.gdp_v = eng->load_linear(sf, lp + ".mixer.v_proj", kGdpM * kGdpValTotal, kHidden);
            L.gdp_z = eng->load_linear(sf, lp + ".mixer.z_proj", kGdpValTotal, kHidden);
            L.gdp_b = eng->load_linear(sf, lp + ".mixer.b_proj", kGdpM * kGdpVHeads, kHidden);
            L.gdp_a = eng->load_linear(sf, lp + ".mixer.a_proj", kGdpVHeads, kHidden);
            L.gdp_out = eng->load_linear(sf, lp + ".mixer.out_proj", kHidden, kGdpValTotal);
            L.gdp_conv_w = eng->upload_tensor<float>(sf, lp + ".mixer.conv1d.weight", static_cast<size_t>(kGdpConvDim) * kGdpConvK);
            L.gdp_neg_A = eng->upload_tensor<float>(sf, lp + ".mixer.neg_A", kGdpVHeads);
            L.gdp_dt_bias = eng->upload_tensor<float>(sf, lp + ".mixer.dt_bias", kGdpVHeads);
            L.gdp_norm = eng->upload_tensor<hip_bfloat16>(sf, lp + ".mixer.norm.weight", kGdpValTotal);
        } else if (L.kind == '*') {
            const bool is_rec = (p >= kInputLayers && p < kInputLayers + kRecLayers);
            const bool per_loop = is_rec && (eng->kv_mode == HALO_DORY2_KV_PER_LOOP);
            L.kv_slot_base = kv_slot;
            L.kv_slot_stride = per_loop ? 1 : 0;
            kv_slot += per_loop ? kMaxLoops : 1;

            L.attn_q = eng->load_linear(sf, lp + ".mixer.q_proj", kQDim, kHidden);
            L.attn_k = eng->load_linear(sf, lp + ".mixer.k_proj", kKvDim, kHidden);
            L.attn_v = eng->load_linear(sf, lp + ".mixer.v_proj", kKvDim, kHidden);
            L.attn_o = eng->load_linear(sf, lp + ".mixer.o_proj", kHidden, kQDim);
        } else {
            L.mlp_up = eng->load_linear(sf, lp + ".mixer.up_proj", kInter, kHidden);
            L.mlp_down = eng->load_linear(sf, lp + ".mixer.down_proj", kHidden, kInter);
        }
    }
    sf.close();

    eng->num_kv_slots = kv_slot;
    eng->num_gdp_slots = gdp_slot;
    const size_t kv_elems = static_cast<size_t>(kKvHeads) * eng->max_ctx * kHeadDim;
    for (int i = 0; i < kv_slot; ++i) {
        eng->k_caches.push_back(eng->alloc_dev<hip_bfloat16>(kv_elems));
        eng->v_caches.push_back(eng->alloc_dev<hip_bfloat16>(kv_elems));
    }
    const size_t gdp_elems = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim;
    const size_t conv_elems = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1);
    for (int i = 0; i < gdp_slot; ++i) {
        eng->gdp_states.push_back(eng->alloc_dev<float>(gdp_elems));
        eng->gdp_conv_states.push_back(eng->alloc_dev<float>(conv_elems));
    }

    // Scratch allocations
    eng->d_h = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kHidden);
    eng->d_input_h = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kHidden);
    eng->d_state = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kHidden);
    eng->d_loop_input = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kHidden);
    eng->d_norm = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kHidden);
    eng->d_tmp = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kHidden);
    eng->d_adapter = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kAdapterRank);
    eng->d_conv_in = eng->alloc_dev<hip_bfloat16>(kGdpConvDim);
    eng->d_conv_out = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpConvDim);
    eng->d_gdp_v = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpM * kGdpValTotal);
    eng->d_gdp_k = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpM * kGdpKeyTotal);
    eng->d_gdp_q = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpKeyTotal);
    eng->d_gdp_z = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpValTotal);
    eng->d_gdp_b = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpM * kGdpVHeads);
    eng->d_gdp_a = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpVHeads);
    eng->d_gdp_o = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kGdpValTotal);
    eng->d_attn_q = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kQDim);
    eng->d_attn_k = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kKvDim);
    eng->d_attn_v = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kKvDim);
    eng->d_attn_o = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kQDim);
    eng->d_mlp = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kPrefillChunk) * kInter);
    eng->d_dequant = eng->alloc_dev<hip_bfloat16>(static_cast<size_t>(kInter) * kHidden);
    eng->d_gqa_partial = eng->alloc_dev<float>(static_cast<size_t>(kQHeads) * kGqaSplits * kGqaPartialStride);
    eng->d_logits = eng->alloc_dev<float>(kVocab);
    eng->d_pos = eng->alloc_dev<int32_t>(1);
    eng->d_seq_len = eng->alloc_dev<int32_t>(1);
    eng->d_argmax = eng->alloc_dev<int32_t>(kMaxVerifyM);

    halo_dory2_reset(eng, eng->active_loops);
    return eng;
}

void halo_dory2_destroy(HaloDory2Engine* eng) {
    if (!eng) return;
    if (eng->stream) (void)hipStreamSynchronize(eng->stream);
    for (int l = 0; l <= kMaxLoops; ++l) {
        if (eng->decode_graphs[l]) (void)hipGraphExecDestroy(eng->decode_graphs[l]);
        for (int m = 0; m <= kMaxVerifyM; ++m) {
            if (eng->verify_graphs[l][m]) (void)hipGraphExecDestroy(eng->verify_graphs[l][m]);
        }
    }
    for (auto& kv : eng->gemm_cache) {
        if (kv.second.layC) hipblasLtMatrixLayoutDestroy(kv.second.layC);
        if (kv.second.layB) hipblasLtMatrixLayoutDestroy(kv.second.layB);
        if (kv.second.layA) hipblasLtMatrixLayoutDestroy(kv.second.layA);
        if (kv.second.desc) hipblasLtMatmulDescDestroy(kv.second.desc);
    }
    if (eng->lt) hipblasLtDestroy(eng->lt);
    for (void* p : eng->device_allocs) (void)hipFree(p);
    if (eng->prof_ev0) (void)hipEventDestroy(eng->prof_ev0);
    if (eng->prof_ev1) (void)hipEventDestroy(eng->prof_ev1);
    if (eng->tune_ev0) (void)hipEventDestroy(eng->tune_ev0);
    if (eng->tune_ev1) (void)hipEventDestroy(eng->tune_ev1);
    if (eng->stream) (void)hipStreamDestroy(eng->stream);
    if (eng->embed_host) {
        ::munmap(const_cast<uint16_t*>(eng->embed_host), eng->embed_bytes);
    }
    if (eng->embed_fd >= 0) ::close(eng->embed_fd);
    delete eng;
}

int halo_dory2_reset(HaloDory2Engine* eng, int32_t num_loops) {
    if (!eng || num_loops < 1 || num_loops > kMaxLoops) return -1;
    eng->active_loops = num_loops;
    eng->seq_pos = 0;
    const size_t gdp_bytes = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim * sizeof(float);
    const size_t conv_bytes = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1) * sizeof(float);
    for (float* p : eng->gdp_states) HALO_HIP_CHECK(hipMemsetAsync(p, 0, gdp_bytes, eng->stream));
    for (float* p : eng->gdp_conv_states) HALO_HIP_CHECK(hipMemsetAsync(p, 0, conv_bytes, eng->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    return 0;
}

int halo_dory2_prefill(HaloDory2Engine* eng, const int32_t* token_ids,
                       int32_t n_tokens, float* logits_out) {
    if (!eng || !token_ids || n_tokens <= 0 || !logits_out) return -1;
    if (eng->seq_pos + n_tokens > eng->max_ctx) return -2;

    std::vector<uint16_t> h_emb(static_cast<size_t>(kPrefillChunk) * kHidden);
    int32_t offset = 0;
    while (offset < n_tokens) {
        const int32_t chunk = std::min(n_tokens - offset, kPrefillChunk);
        for (int32_t t = 0; t < chunk; ++t) {
            const int32_t tid = token_ids[offset + t];
            if (tid < 0 || tid >= kVocab) return -3;
            std::memcpy(h_emb.data() + static_cast<size_t>(t) * kHidden,
                        eng->embed_host + static_cast<size_t>(tid) * kHidden,
                        static_cast<size_t>(kHidden) * sizeof(uint16_t));
        }
        HALO_HIP_CHECK(hipMemcpyAsync(
            eng->d_h, h_emb.data(),
            static_cast<size_t>(chunk) * kHidden * sizeof(uint16_t),
            hipMemcpyHostToDevice, eng->stream));
        if (chunk == 1) {
            const int32_t pos = eng->seq_pos;
            const int32_t sl = pos + 1;
            HALO_HIP_CHECK(hipMemcpyAsync(eng->d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));
            HALO_HIP_CHECK(hipMemcpyAsync(eng->d_seq_len, &sl, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));
            eng->run_forward(1, pos, true);
        } else {
            eng->run_forward(chunk, eng->seq_pos, false);
        }
        eng->seq_pos += chunk;
        offset += chunk;
    }

    HALO_HIP_CHECK(hipMemcpyAsync(logits_out, eng->d_logits, static_cast<size_t>(kVocab) * sizeof(float),
                                  hipMemcpyDeviceToHost, eng->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    return 0;
}

int halo_dory2_decode_step(HaloDory2Engine* eng, int32_t token_id, float* logits_out) {
    if (!eng || !logits_out || token_id < 0 || token_id >= kVocab) return -1;
    if (eng->seq_pos >= eng->max_ctx) return -2;

    const int32_t pos = eng->seq_pos;
    const int32_t sl = pos + 1;
    HALO_HIP_CHECK(hipMemcpyAsync(
        eng->d_h, eng->embed_host + static_cast<size_t>(token_id) * kHidden,
        static_cast<size_t>(kHidden) * sizeof(uint16_t), hipMemcpyHostToDevice, eng->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(eng->d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(eng->d_seq_len, &sl, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));

    if (eng->profiling_enabled) {
        eng->run_forward(1, pos, true);
    } else {
        const int l = eng->active_loops;
        if (eng->decode_graphs[l] == nullptr) {
            hipGraph_t graph = nullptr;
            HALO_HIP_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeThreadLocal));
            eng->run_forward(1, 0, true);
            HALO_HIP_CHECK(hipStreamEndCapture(eng->stream, &graph));
            HALO_HIP_CHECK(hipGraphInstantiate(&eng->decode_graphs[l], graph, nullptr, nullptr, 0));
            HALO_HIP_CHECK(hipGraphDestroy(graph));
        }
        HALO_HIP_CHECK(hipGraphLaunch(eng->decode_graphs[l], eng->stream));
    }
    if (logits_out) {
        HALO_HIP_CHECK(hipMemcpyAsync(logits_out, eng->d_logits, static_cast<size_t>(kVocab) * sizeof(float),
                                      hipMemcpyDeviceToHost, eng->stream));
    }
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    eng->seq_pos += 1;
    return 0;
}

int halo_dory2_verify_begin(HaloDory2Engine* eng,
                            const int32_t* tokens,
                            int32_t n_tokens,
                            float* logits_out) {
    if (!eng || !tokens || !logits_out || n_tokens < 2 || n_tokens > kMaxVerifyM) return -1;
    if (eng->verify_active) return -2;
    if (eng->seq_pos + n_tokens > eng->max_ctx) return -3;

    eng->ensure_verify_alloc();
    const std::vector<int> slots = eng->active_gdp_slots(eng->active_loops);
    eng->backup_active_gdp(slots);

    std::vector<uint16_t> h_emb(static_cast<size_t>(n_tokens) * kHidden);
    for (int32_t t = 0; t < n_tokens; ++t) {
        const int32_t tid = tokens[t];
        if (tid < 0 || tid >= kVocab) return -4;
        std::memcpy(h_emb.data() + static_cast<size_t>(t) * kHidden,
                    eng->embed_host + static_cast<size_t>(tid) * kHidden,
                    static_cast<size_t>(kHidden) * sizeof(uint16_t));
    }
    HALO_HIP_CHECK(hipMemcpyAsync(eng->d_h, h_emb.data(),
                                  static_cast<size_t>(n_tokens) * kHidden * sizeof(uint16_t),
                                  hipMemcpyHostToDevice, eng->stream));
    eng->verify_pos0 = eng->seq_pos;
    eng->verify_n_tokens = n_tokens;
    eng->verify_active = true;

    eng->run_forward(n_tokens, eng->verify_pos0, /*is_decode=*/false,
                     /*all_token_logits=*/true, /*record_verify_ckpt=*/true);
    HALO_HIP_CHECK(hipMemcpyAsync(logits_out, eng->d_logits_multi,
                                  static_cast<size_t>(n_tokens) * kVocab * sizeof(float),
                                  hipMemcpyDeviceToHost, eng->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    return 0;
}

int halo_dory2_verify_commit(HaloDory2Engine* eng, int32_t accept_count) {
    if (!eng || !eng->verify_active) return -1;
    if (accept_count < 1 || accept_count > eng->verify_n_tokens) return -2;

    if (accept_count < eng->verify_n_tokens) {
        const std::vector<int> slots = eng->active_gdp_slots(eng->active_loops);
        const size_t gdp_bytes = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim * sizeof(float);
        const size_t conv_elems = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1);
        const size_t conv_bytes = conv_elems * sizeof(float);
        for (int s : slots) {
            const LayerWeights& L = eng->layers[eng->gdp_slot_layer[s]];
            HALO_HIP_CHECK(hipMemcpyAsync(eng->gdp_states[s], eng->backup_gdp_states[s],
                                          gdp_bytes, hipMemcpyDeviceToDevice, eng->stream));
            halo_dory2_ops::launch_gdp_recurrent(
                eng->verify_saved_conv_out[s], eng->verify_saved_b[s], eng->verify_saved_a[s],
                L.gdp_neg_A, L.gdp_dt_bias, eng->gdp_states[s], eng->d_gdp_o,
                accept_count, eng->stream);
            HALO_HIP_CHECK(hipMemcpyAsync(
                eng->gdp_conv_states[s],
                eng->verify_conv_ckpts[s] + static_cast<size_t>(accept_count - 1) * conv_elems,
                conv_bytes, hipMemcpyDeviceToDevice, eng->stream));
        }
        HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    }

    eng->seq_pos = eng->verify_pos0 + accept_count;
    eng->verify_active = false;
    eng->verify_n_tokens = 0;
    return 0;
}

int halo_dory2_decode_greedy(HaloDory2Engine* eng,
                             int32_t token_id,
                             int32_t* out_token) {
    if (!eng || !out_token || token_id < 0 || token_id >= kVocab) return -1;
    if (eng->seq_pos >= eng->max_ctx) return -2;

    const int32_t pos = eng->seq_pos;
    const int32_t sl = pos + 1;
    HALO_HIP_CHECK(hipMemcpyAsync(
        eng->d_h, eng->embed_host + static_cast<size_t>(token_id) * kHidden,
        static_cast<size_t>(kHidden) * sizeof(uint16_t), hipMemcpyHostToDevice, eng->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(eng->d_pos, &pos, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));
    HALO_HIP_CHECK(hipMemcpyAsync(eng->d_seq_len, &sl, sizeof(int32_t), hipMemcpyHostToDevice, eng->stream));

    if (eng->profiling_enabled) {
        eng->run_forward(1, pos, true);
    } else {
        const int l = eng->active_loops;
        if (eng->decode_graphs[l] == nullptr) {
            hipGraph_t graph = nullptr;
            HALO_HIP_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeThreadLocal));
            eng->run_forward(1, 0, true);
            HALO_HIP_CHECK(hipStreamEndCapture(eng->stream, &graph));
            HALO_HIP_CHECK(hipGraphInstantiate(&eng->decode_graphs[l], graph, nullptr, nullptr, 0));
            HALO_HIP_CHECK(hipGraphDestroy(graph));
        }
        HALO_HIP_CHECK(hipGraphLaunch(eng->decode_graphs[l], eng->stream));
    }
    halo_dory2_ops::launch_argmax_f32(eng->d_logits, eng->d_argmax, 1, kVocab, eng->stream);
    HALO_HIP_CHECK(hipMemcpyAsync(out_token, eng->d_argmax, sizeof(int32_t),
                                  hipMemcpyDeviceToHost, eng->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    eng->seq_pos += 1;
    return 0;
}

int halo_dory2_spec_verify_greedy(HaloDory2Engine* eng,
                                  const int32_t* tokens,
                                  int32_t n_tokens,
                                  int32_t* out_tokens,
                                  HaloDory2SpecStats* stats_accum) {
    if (!eng || !tokens || !out_tokens || n_tokens < 2 || n_tokens > kMaxVerifyM) return -1;
    if (eng->verify_active) return -2;
    if (eng->seq_pos + n_tokens > eng->max_ctx) return -3;

    const int M = n_tokens;
    const int K = M - 1;
    const int l = eng->active_loops;

    eng->ensure_verify_alloc();
    const std::vector<int> slots = eng->active_gdp_slots(l);
    eng->backup_active_gdp(slots);

    std::vector<uint16_t> h_emb(static_cast<size_t>(M) * kHidden);
    for (int t = 0; t < M; ++t) {
        const int32_t tid = tokens[t];
        if (tid < 0 || tid >= kVocab) return -4;
        std::memcpy(h_emb.data() + static_cast<size_t>(t) * kHidden,
                    eng->embed_host + static_cast<size_t>(tid) * kHidden,
                    static_cast<size_t>(kHidden) * sizeof(uint16_t));
    }
    HALO_HIP_CHECK(hipMemcpyAsync(eng->d_h, h_emb.data(),
                                  static_cast<size_t>(M) * kHidden * sizeof(uint16_t),
                                  hipMemcpyHostToDevice, eng->stream));
    eng->verify_pos0 = eng->seq_pos;
    eng->verify_n_tokens = M;
    eng->verify_active = true;
    HALO_HIP_CHECK(hipMemcpyAsync(eng->d_pos, &eng->verify_pos0, sizeof(int32_t),
                                  hipMemcpyHostToDevice, eng->stream));

    if (eng->profiling_enabled) {
        eng->run_forward(M, eng->verify_pos0, /*is_decode=*/false,
                         /*all_token_logits=*/true, /*record_verify_ckpt=*/true,
                         /*use_dev_pos=*/true);
    } else {
        if (eng->verify_graphs[l][M] == nullptr) {
            hipGraph_t graph = nullptr;
            HALO_HIP_CHECK(hipStreamBeginCapture(eng->stream, hipStreamCaptureModeThreadLocal));
            eng->run_forward(M, 0, /*is_decode=*/false,
                             /*all_token_logits=*/true, /*record_verify_ckpt=*/true,
                             /*use_dev_pos=*/true);
            HALO_HIP_CHECK(hipStreamEndCapture(eng->stream, &graph));
            HALO_HIP_CHECK(hipGraphInstantiate(&eng->verify_graphs[l][M], graph, nullptr, nullptr, 0));
            HALO_HIP_CHECK(hipGraphDestroy(graph));
        }
        HALO_HIP_CHECK(hipGraphLaunch(eng->verify_graphs[l][M], eng->stream));
    }
    halo_dory2_ops::launch_argmax_f32(eng->d_logits_multi, eng->d_argmax, M, kVocab, eng->stream);
    int32_t target_toks[kMaxVerifyM]{};
    HALO_HIP_CHECK(hipMemcpyAsync(target_toks, eng->d_argmax, static_cast<size_t>(M) * sizeof(int32_t),
                                  hipMemcpyDeviceToHost, eng->stream));
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));

    int accepted = 0;
    for (int i = 0; i < K; ++i) {
        if (target_toks[i] == tokens[i + 1]) {
            out_tokens[accepted++] = target_toks[i];
        } else {
            out_tokens[accepted] = target_toks[i];
            break;
        }
    }
    if (accepted == K) {
        out_tokens[K] = target_toks[K];
    }
    const int emitted = accepted + 1;

    if (halo_dory2_verify_commit(eng, emitted) != 0) return -5;

    if (stats_accum) {
        stats_accum->total_cycles += 1;
        stats_accum->total_drafted += K;
        stats_accum->total_accepted += accepted;
        stats_accum->total_emitted += emitted;
    }
    return emitted;
}

int halo_dory2_spec_decode_greedy(HaloDory2Engine* eng,
                                  int32_t pending_token,
                                  int32_t draft_k,
                                  int32_t* out_tokens,
                                  HaloDory2SpecStats* stats_accum) {
    if (!eng || !out_tokens || pending_token < 0 || pending_token >= kVocab) return -1;

    if (eng->active_loops <= 1 || draft_k <= 0 ||
        eng->seq_pos + draft_k + 1 > eng->max_ctx) {
        if (halo_dory2_decode_greedy(eng, pending_token, &out_tokens[0]) != 0) return -2;
        if (stats_accum) {
            stats_accum->total_cycles += 1;
            stats_accum->total_emitted += 1;
        }
        return 1;
    }

    const int K = std::min(draft_k, kMaxVerifyM - 1);
    const int M = K + 1;
    const int orig_loops = eng->active_loops;
    const int32_t pos0 = eng->seq_pos;

    eng->ensure_verify_alloc();
    const std::vector<int> draft_slots = eng->active_gdp_slots(1);
    eng->backup_active_gdp(draft_slots);

    int32_t draft_toks[kMaxVerifyM]{};
    draft_toks[0] = pending_token;

    eng->active_loops = 1;
    for (int i = 0; i < K; ++i) {
        if (halo_dory2_decode_greedy(eng, draft_toks[i], &draft_toks[i + 1]) != 0) {
            eng->active_loops = orig_loops;
            return -3;
        }
    }
    eng->active_loops = orig_loops;
    eng->seq_pos = pos0;
    eng->restore_active_gdp(draft_slots);

    return halo_dory2_spec_verify_greedy(eng, draft_toks, M, out_tokens, stats_accum);
}

int halo_dory2_prefix_save(HaloDory2Engine* eng,
                           const int32_t* tokens,
                           int32_t n_tokens,
                           const float* last_logits) {
    if (!eng || !tokens || n_tokens <= 0 || n_tokens != eng->seq_pos) return -1;

    // Update existing exact match or evict LRU if full
    HaloDory2Engine::PrefixCacheEntry* dst = nullptr;
    for (auto& e : eng->prefix_cache) {
        if (e.loops == eng->active_loops &&
            static_cast<int32_t>(e.tokens.size()) == n_tokens &&
            std::memcmp(e.tokens.data(), tokens, static_cast<size_t>(n_tokens) * sizeof(int32_t)) == 0) {
            dst = &e;
            break;
        }
    }
    if (!dst) {
        if (static_cast<int>(eng->prefix_cache.size()) < kPrefixCacheCap) {
            eng->prefix_cache.emplace_back();
            dst = &eng->prefix_cache.back();
        } else {
            dst = &eng->prefix_cache[0];
            for (auto& e : eng->prefix_cache) {
                if (e.lru_tick < dst->lru_tick) dst = &e;
            }
        }
    }

    dst->loops = eng->active_loops;
    dst->tokens.assign(tokens, tokens + n_tokens);
    dst->lru_tick = ++eng->prefix_lru_clock;

    const size_t slice_elems = static_cast<size_t>(n_tokens) * kHeadDim;
    const size_t per_slot_kv = static_cast<size_t>(kKvHeads) * slice_elems;
    dst->kv_data.resize(static_cast<size_t>(eng->num_kv_slots) * 2 * per_slot_kv);
    uint16_t* kv_out = dst->kv_data.data();
    for (int slot = 0; slot < eng->num_kv_slots; ++slot) {
        for (int h = 0; h < kKvHeads; ++h) {
            const size_t dev_off = static_cast<size_t>(h) * eng->max_ctx * kHeadDim;
            HALO_HIP_CHECK(hipMemcpyAsync(kv_out, eng->k_caches[slot] + dev_off,
                                          slice_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, eng->stream));
            kv_out += slice_elems;
            HALO_HIP_CHECK(hipMemcpyAsync(kv_out, eng->v_caches[slot] + dev_off,
                                          slice_elems * sizeof(uint16_t), hipMemcpyDeviceToHost, eng->stream));
            kv_out += slice_elems;
        }
    }

    const size_t gdp_elems = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim;
    const size_t conv_elems = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1);
    dst->gdp_data.resize(static_cast<size_t>(eng->num_gdp_slots) * gdp_elems);
    dst->conv_data.resize(static_cast<size_t>(eng->num_gdp_slots) * conv_elems);
    for (int s = 0; s < eng->num_gdp_slots; ++s) {
        HALO_HIP_CHECK(hipMemcpyAsync(dst->gdp_data.data() + static_cast<size_t>(s) * gdp_elems,
                                      eng->gdp_states[s], gdp_elems * sizeof(float),
                                      hipMemcpyDeviceToHost, eng->stream));
        HALO_HIP_CHECK(hipMemcpyAsync(dst->conv_data.data() + static_cast<size_t>(s) * conv_elems,
                                      eng->gdp_conv_states[s], conv_elems * sizeof(float),
                                      hipMemcpyDeviceToHost, eng->stream));
    }

    if (last_logits) {
        dst->last_logits.assign(last_logits, last_logits + kVocab);
    } else {
        dst->last_logits.clear();
    }
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    return 0;
}

int32_t halo_dory2_prefix_match_restore(HaloDory2Engine* eng,
                                        const int32_t* tokens,
                                        int32_t n_tokens,
                                        float* logits_out) {
    if (!eng || !tokens || n_tokens <= 0) return -1;
    HaloDory2Engine::PrefixCacheEntry* best = nullptr;
    int32_t best_len = 0;
    for (auto& e : eng->prefix_cache) {
        if (e.loops != eng->active_loops) continue;
        const int32_t clen = static_cast<int32_t>(e.tokens.size());
        if (clen <= n_tokens && clen > best_len &&
            std::memcmp(e.tokens.data(), tokens, static_cast<size_t>(clen) * sizeof(int32_t)) == 0) {
            best = &e;
            best_len = clen;
        }
    }
    if (!best) return 0;

    best->lru_tick = ++eng->prefix_lru_clock;
    const size_t slice_elems = static_cast<size_t>(best_len) * kHeadDim;
    const uint16_t* kv_in = best->kv_data.data();
    for (int slot = 0; slot < eng->num_kv_slots; ++slot) {
        for (int h = 0; h < kKvHeads; ++h) {
            const size_t dev_off = static_cast<size_t>(h) * eng->max_ctx * kHeadDim;
            HALO_HIP_CHECK(hipMemcpyAsync(eng->k_caches[slot] + dev_off, kv_in,
                                          slice_elems * sizeof(uint16_t), hipMemcpyHostToDevice, eng->stream));
            kv_in += slice_elems;
            HALO_HIP_CHECK(hipMemcpyAsync(eng->v_caches[slot] + dev_off, kv_in,
                                          slice_elems * sizeof(uint16_t), hipMemcpyHostToDevice, eng->stream));
            kv_in += slice_elems;
        }
    }

    const size_t gdp_elems = static_cast<size_t>(kGdpVHeads) * kGdpVDim * kGdpKDim;
    const size_t conv_elems = static_cast<size_t>(kGdpConvDim) * (kGdpConvK - 1);
    for (int s = 0; s < eng->num_gdp_slots; ++s) {
        HALO_HIP_CHECK(hipMemcpyAsync(eng->gdp_states[s],
                                      best->gdp_data.data() + static_cast<size_t>(s) * gdp_elems,
                                      gdp_elems * sizeof(float), hipMemcpyHostToDevice, eng->stream));
        HALO_HIP_CHECK(hipMemcpyAsync(eng->gdp_conv_states[s],
                                      best->conv_data.data() + static_cast<size_t>(s) * conv_elems,
                                      conv_elems * sizeof(float), hipMemcpyHostToDevice, eng->stream));
    }

    if (best_len == n_tokens && logits_out && !best->last_logits.empty()) {
        std::memcpy(logits_out, best->last_logits.data(), static_cast<size_t>(kVocab) * sizeof(float));
    }
    HALO_HIP_CHECK(hipStreamSynchronize(eng->stream));
    eng->seq_pos = best_len;
    return best_len;
}

void halo_dory2_prefix_clear(HaloDory2Engine* eng) {
    if (eng) eng->prefix_cache.clear();
}

int32_t halo_dory2_vocab_size(const HaloDory2Engine*) { return kVocab; }
int32_t halo_dory2_max_ctx(const HaloDory2Engine* eng) { return eng ? eng->max_ctx : 0; }
int32_t halo_dory2_seq_pos(const HaloDory2Engine* eng) { return eng ? eng->seq_pos : 0; }

void halo_dory2_set_profiling(HaloDory2Engine* eng, int enable) {
    if (eng) eng->profiling_enabled = (enable != 0);
}

void halo_dory2_reset_profile(HaloDory2Engine* eng) {
    if (eng) eng->prof = HaloDory2ProfileStats{};
}

void halo_dory2_get_profile(const HaloDory2Engine* eng, HaloDory2ProfileStats* out) {
    if (!out) return;
    if (!eng) {
        *out = HaloDory2ProfileStats{};
        return;
    }
    *out = eng->prof;
}

}  // extern "C"
