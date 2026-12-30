#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct HaloDory2Engine HaloDory2Engine;

typedef enum HaloDory2KvMode {
    HALO_DORY2_KV_LAST_LOOP = 0,
    HALO_DORY2_KV_PER_LOOP = 1,
} HaloDory2KvMode;

typedef struct HaloDory2Config {
    int32_t max_ctx;       // <= 0 defaults to 32768 (max 262144)
    int32_t default_loops; // 1..4 (defaults to 2 if <= 0)
    int32_t kv_mode;       // HaloDory2KvMode
} HaloDory2Config;

HaloDory2Engine* halo_dory2_create(const char* weights_path,
                                   const char* embed_path,
                                   const HaloDory2Config* cfg);

void halo_dory2_destroy(HaloDory2Engine* engine);

// Reset KV/GDP/conv state and set loop budget (1..4) for a new sequence.
// Returns 0 on success, non-zero on invalid argument or HIP error.
int halo_dory2_reset(HaloDory2Engine* engine, int32_t num_loops);

// Batched prefill for `n_tokens` token IDs; writes logits[vocab_size] for the LAST token.
// Returns 0 on success.
int halo_dory2_prefill(HaloDory2Engine* engine,
                       const int32_t* token_ids,
                       int32_t n_tokens,
                       float* logits_out);

// Single-token autoregressive decode step at current sequence position; writes logits[vocab_size].
// Uses per-loop-count HIP Graph capture on gfx1151.
// Returns 0 on success.
int halo_dory2_decode_step(HaloDory2Engine* engine,
                           int32_t token_id,
                           float* logits_out);

// Single-token greedy decode step with device-side argmax (4-byte D2H).
int halo_dory2_decode_greedy(HaloDory2Engine* engine,
                             int32_t token_id,
                             int32_t* out_token);

int32_t halo_dory2_vocab_size(const HaloDory2Engine* engine);
int32_t halo_dory2_max_ctx(const HaloDory2Engine* engine);
int32_t halo_dory2_seq_pos(const HaloDory2Engine* engine);

typedef struct HaloDory2ProfileStats {
    double gemv_gemm_ms;
    double dequant_ms;
    double gdp_conv_ms;
    double gdp_rec_ms;
    double gdp_norm_ms;
    double gqa_ms;
    double norm_seam_ms;
    double lm_head_ms;
    double total_ms;
    int64_t launches;
} HaloDory2ProfileStats;

void halo_dory2_set_profiling(HaloDory2Engine* engine, int enable);
void halo_dory2_reset_profile(HaloDory2Engine* engine);
void halo_dory2_get_profile(const HaloDory2Engine* engine, HaloDory2ProfileStats* out);

typedef struct HaloDory2SpecStats {
    int64_t total_cycles;
    int64_t total_drafted;
    int64_t total_accepted;
    int64_t total_emitted;
} HaloDory2SpecStats;

int halo_dory2_spec_decode_greedy(HaloDory2Engine* engine,
                                  int32_t pending_token,
                                  int32_t draft_k,
                                  int32_t* out_tokens,
                                  HaloDory2SpecStats* stats_accum);

// Verify `n_tokens` (2..4) where tokens[0] is the pending token and tokens[1..n_tokens-1]
// are externally drafted tokens (e.g. from CPU Prompt/N-gram lookup).
// Writes accepted tokens + 1 bonus/correction token into `out_tokens` and returns emitted count.
int halo_dory2_spec_verify_greedy(HaloDory2Engine* engine,
                                  const int32_t* tokens,
                                  int32_t n_tokens,
                                  int32_t* out_tokens,
                                  HaloDory2SpecStats* stats_accum);

int halo_dory2_verify_begin(HaloDory2Engine* engine,
                            const int32_t* tokens,
                            int32_t n_tokens,
                            float* logits_out);
int halo_dory2_verify_commit(HaloDory2Engine* engine, int32_t accept_count);

int halo_dory2_prefix_save(HaloDory2Engine* engine,
                           const int32_t* tokens,
                           int32_t n_tokens,
                           const float* last_logits);
int32_t halo_dory2_prefix_match_restore(HaloDory2Engine* engine,
                                        const int32_t* tokens,
                                        int32_t n_tokens,
                                        float* logits_out);
void halo_dory2_prefix_clear(HaloDory2Engine* engine);

#ifdef __cplusplus
}
#endif
