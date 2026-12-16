#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Persist tuned hipBLASLt algorithms to this file (shared by every DITTO engine in the process).
 * NULL or "" disables persistence. Call before creating engines. */
void halo_ditto_set_tune_cache(const char* path);

/* ---- LivePortrait Renderer (stitch + dense_motion_network + warp + SPADEDecoder) ---- */
typedef struct HaloDittoRenderer HaloDittoRenderer;

#define HALO_DITTO_APP_C 32
#define HALO_DITTO_APP_D 16
#define HALO_DITTO_APP_H 64
#define HALO_DITTO_APP_W 64
#define HALO_DITTO_KP_COUNT 21
#define HALO_DITTO_OUT_H 512
#define HALO_DITTO_OUT_W 512
#define HALO_DITTO_RENDER_MAX_BATCH 1

HaloDittoRenderer* halo_ditto_renderer_create(const char* renderer_safetensors_path);
void halo_ditto_renderer_destroy(HaloDittoRenderer* r);

/* Returns size of reusable GPU scratch buffer in bytes (for telemetry/verification). */
size_t halo_ditto_renderer_scratch_bytes(const HaloDittoRenderer* r);

/* Returns 1 if HIP graph mode is active for render_frame, 0 if eager. */
int halo_ditto_renderer_uses_graph(const HaloDittoRenderer* r);

/* Prepare source portrait features once per image/frame:
 *   appearance: [32][16][64][64] F32
 *   source_kp : [21][3] F32
 * Returns 0 on success. */
int halo_ditto_renderer_set_source(HaloDittoRenderer* r, const float* appearance, const float* source_kp);

/* Optional GPU paste-back compositor setup (once per portrait):
 *   width, height: target RGB24 frame dimensions
 *   bg_rgb24     : [height][width][3] U8 background image
 *   mask         : [height][width] F32 blend alpha in [0, 1]
 *   inv_affine   : [6] F64 inverse of crop_to_source affine matrix
 * Returns 0 on success. */
int halo_ditto_renderer_set_composition(HaloDittoRenderer* r, int width, int height,
                                        const uint8_t* bg_rgb24, const float* mask,
                                        const double* inv_affine);

/* Render one frame and composite directly on GPU into host RGB24 [height][width][3]:
 * Requires halo_ditto_renderer_set_composition() to have been called.
 * Returns 0 on success. */
int halo_ditto_renderer_render_composited_rgb24(HaloDittoRenderer* r, const float* driving_kp,
                                                uint8_t* out_rgb24);

/* Async double-buffered composited rendering (overlaps D2H + host copy of frame N-1 with GPU of frame N):
 *   submit: enqueues frame into slot (0 or 1); does NOT wait for completion.
 *   collect: waits for slot's D2H to finish and copies [H][W][3] RGB24 into out_rgb24. */
int halo_ditto_renderer_submit_composited(HaloDittoRenderer* r, const float* driving_kp, int slot);
int halo_ditto_renderer_collect_composited(HaloDittoRenderer* r, int slot, uint8_t* out_rgb24);

/* Pre-warm U8 render HIP graph at engine load time so Frame 0/1 pay zero capture latency. */
int halo_ditto_renderer_warmup_u8(HaloDittoRenderer* r);

/* Render one frame using cached source features + driving keypoints:
 *   driving_kp: [21][3] F32 (raw transformed keypoints before stitch)
 *   out_rgb   : [3][512][512] F32 in [0, 1]
 * Returns 0 on success. */
int halo_ditto_renderer_render_frame(HaloDittoRenderer* r, const float* driving_kp, float* out_rgb);

/* Batched render (1 <= batch <= HALO_DITTO_RENDER_MAX_BATCH):
 *   driving_kp_bx63       : [batch][21][3] F32
 *   out_rgb_bx3x512x512   : [batch][3][512][512] F32 in [0, 1]
 *   out_rgb_u8_bx3x512x512: [batch][3][512][512] U8 in [0, 255]
 * Returns 0 on success. */
int halo_ditto_renderer_render_batch(HaloDittoRenderer* r, const float* driving_kp_bx63, int batch,
                                     float* out_rgb_bx3x512x512);
int halo_ditto_renderer_render_batch_u8(HaloDittoRenderer* r, const float* driving_kp_bx63, int batch,
                                        uint8_t* out_rgb_u8_bx3x512x512);

/* Per-stage verification hooks for golden parity tests: */
int halo_ditto_renderer_stitch(HaloDittoRenderer* r, const float* source_kp, const float* driving_kp, float* out_kp);
int halo_ditto_renderer_warp_only(HaloDittoRenderer* r, const float* appearance, const float* source_kp,
                                  const float* driving_kp_stitched, float* out_warped);
int halo_ditto_renderer_decode_only(HaloDittoRenderer* r, const float* warped_256x64x64, float* out_rgb);

/* One-shot source portrait feature extractors:
 *   crop_rgb_3x256x256: [1, 3, 256, 256] F32 NCHW
 *   out_appearance    : [32, 16, 64, 64] F32 */
int halo_ditto_renderer_extract_appearance(HaloDittoRenderer* r,
                                           const float* crop_rgb_3x256x256,
                                           float* out_appearance);
int halo_ditto_renderer_extract_motion(HaloDittoRenderer* r,
                                       const float* crop_rgb_3x256x256,
                                       float* out_pitch_66, float* out_yaw_66,
                                       float* out_roll_66, float* out_t_3,
                                       float* out_exp_63, float* out_scale_1,
                                       float* out_kp_63);
/* crop_rgb_3x224x224: [1, 3, 224, 224] F32 NCHW -> out_406: [203, 2] F32 in [0, 1] */
int halo_ditto_renderer_extract_landmarks203(HaloDittoRenderer* r,
                                             const float* crop_rgb_3x224x224,
                                             float* out_406);

/* ---- LMDM Motion Diffusion (8-layer RoPE + FiLM Transformer, 80-frame DDIM) ---- */
typedef struct HaloDittoLmdm HaloDittoLmdm;

#define HALO_DITTO_LMDM_FRAMES 80
#define HALO_DITTO_LMDM_MOTION_DIM 265
#define HALO_DITTO_LMDM_AUDIO_DIM 1103

HaloDittoLmdm* halo_ditto_lmdm_create(const char* lmdm_safetensors_path);
void halo_ditto_lmdm_destroy(HaloDittoLmdm* m);
int halo_ditto_lmdm_uses_graph(const HaloDittoLmdm* m);
int halo_ditto_lmdm_sample_ddim(HaloDittoLmdm* m,
                                const float* noise_80x265,
                                const float* initial_265,
                                const float* audio_80x1103,
                                const float* step_noise_stepsm1x80x265,
                                int steps,
                                float guidance,
                                float* out_80x265);

/* ---- HuBERT Speech Encoder (7-layer Conv1D + 24-layer Prefix-Attention Transformer) ---- */
typedef struct HaloDittoHubert HaloDittoHubert;

#define HALO_DITTO_HUBERT_IN_SAMPLES 6480
#define HALO_DITTO_HUBERT_OUT_TOKENS 20
#define HALO_DITTO_HUBERT_HIDDEN 1024
#define HALO_DITTO_HUBERT_MAX_BATCH 8

HaloDittoHubert* halo_ditto_hubert_create(const char* hubert_safetensors_path);
void halo_ditto_hubert_destroy(HaloDittoHubert* h);
int halo_ditto_hubert_uses_graph(const HaloDittoHubert* h);
void halo_ditto_hubert_input_norm(const HaloDittoHubert* h, float* out_mean, float* out_std);
int halo_ditto_hubert_encode(HaloDittoHubert* h, const float* norm_pcm_6480, float* out_20x1024);
int halo_ditto_hubert_encode_batch(HaloDittoHubert* h, const float* norm_pcm_bx6480,
                                   int batch, float* out_bx20x1024);

#ifdef __cplusplus
}
#endif
