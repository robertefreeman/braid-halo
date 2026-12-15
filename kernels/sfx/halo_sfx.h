#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Stable Audio 3 Small-SFX diffusion transformer (0.5B, 20 blocks, dim 1024, 16 heads x 64, 64 memory tokens).
 * F16 weights, F32 residual stream, hipBLASLt F16 GEMMs with F32 accumulate. Predicts the rectified-flow velocity.
 * Layouts (all row-major, time-major):
 *   latent x / velocity : [T][256] float
 *   cross conditioning  : [257][768] float (256 T5Gemma tokens + 1 seconds token)
 *   global conditioning : [768] float (seconds embedding)
 *   t_feat              : [256] float (ExpoFourierFeatures of sigma, computed by the caller)
 */
/* Persist tuned hipBLASLt algorithms to this file (shared by every SFX engine in the process). NULL/"" disables. Call before loading engines. */
void halo_sfx_set_tune_cache(const char* path);

typedef struct HaloSfxDit HaloSfxDit;

#define HALO_SFX_IO 256
#define HALO_SFX_CTX_TOKENS 257
#define HALO_SFX_COND_DIM 768
#define HALO_SFX_TIME_DIM 256
#define HALO_SFX_MAX_FRAMES 512

HaloSfxDit* halo_sfx_dit_create(const char* dit_safetensors_path);
void halo_sfx_dit_destroy(HaloSfxDit* e);

/* Per-request, step-independent work: context MLP, cached cross-attention K/V for all blocks, global embedding. */
int halo_sfx_dit_set_context(HaloSfxDit* e, const float* cross, const float* glob);

/* One DiT evaluation. x: [frames][256] in, velocity: [frames][256] out. Returns 0 on success. */
int halo_sfx_dit_velocity(HaloSfxDit* e, const float* x, size_t frames, const float* t_feat, float* velocity);


/* ---- T5Gemma-b-b-ul2 text encoder (12 layers, dim 768, 12 heads x 64, GeGLU 2048, logit softcap 50) ---------------
 * The 256000 x 768 F16 embedding table stays in host memory (mmap of the .embed.f16 sidecar). Sequences are padded to 256
 * tokens; keys beyond n_valid are masked. Output is the final-norm hidden state [256][768] (F32). */
#define HALO_SFX_TE_LEN 256
#define HALO_SFX_TE_DIM 768
typedef struct HaloSfxTe HaloSfxTe;
HaloSfxTe* halo_sfx_te_create(const char* te_safetensors, const char* embed_f16_path);
void halo_sfx_te_destroy(HaloSfxTe* t);
int halo_sfx_te_encode(HaloSfxTe* t, const int32_t* ids /* [256], padded with the pad id */, int n_valid, float* hidden);

/* ---- per-variant conditioner: seconds embedding + padding embedding (host only) ---------------------------------- */
typedef struct HaloSfxCond HaloSfxCond;
HaloSfxCond* halo_sfx_cond_create(const char* cond_safetensors);
void halo_sfx_cond_destroy(HaloSfxCond* c);
/* cross: [257][768] = T5 hidden (padding rows replaced by the pad embedding) + seconds token; glob: [768] seconds embedding. */
int halo_sfx_cond_assemble(const HaloSfxCond* c, const float* hidden, int n_valid, float secs, float* cross, float* glob);

/* ---- SAME-S audio decoder (6 blocks, dim 768, 12 heads, chunk-34 block-diagonal attention with a mid-point shift) ---
 * latent [T][256] (T even, 2..HALO_SFX_MAX_FRAMES) -> planar stereo float [2][T*4096] at 44.1 kHz. Scratch grows on demand. */
typedef struct HaloSfxDec HaloSfxDec;
HaloSfxDec* halo_sfx_dec_create(const char* dec_safetensors_path);
void halo_sfx_dec_destroy(HaloSfxDec* d);
int halo_sfx_dec_decode(HaloSfxDec* d, const float* latent, size_t frames, float* planar);

/* Truncate the planar canvas to n_out samples per channel, then sa3.cpp's default output chain: peak-normalise to +2 dB,
 * soft limiter (ceiling -0.3 dB, knee 0.8), true-peak safety gain, interleave to 16-bit PCM (clip, truncate toward zero).
 * peak_before / gain_out may be NULL. Returns 0 on success. */
int halo_sfx_finalize_pcm16(const float* planar, size_t n_total, size_t n_out, int16_t* interleaved, float* peak_before,
                            float* gain_out);

#ifdef __cplusplus
}
#endif
