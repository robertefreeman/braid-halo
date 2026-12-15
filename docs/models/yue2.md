# YuE2-3B (`yue2`) — Custom Kernels & Runtime Optimizations

The `yue2` engine in `braid-halo` (`kernels/music/yue2_engine.hip`, `yue2_vae.hip` → `libhalo_music.a`, Rust pipeline in `src/engines/music/yue2_pipeline.rs`) is a standalone **HIP + Rust** inference engine for **`m-a-p/YuE2-3B`** + **`m-a-p/YuE2-Vae`** on AMD **Strix Halo** (`gfx1151`). The API plans a chord-annotated score by default. The 54.57 s result for three minutes of audio is a warm pipeline measurement **with ABC planning disabled**.

---

## Architecture Overview

```text
  Style + Lyrics Prompt (Qwen Tiktoken BPE in Rust)
         │
         ▼
  28-Layer AR Mixture-of-Transformers (U4A16 g=32 / W8A16, 2Q-per-KV Split-K GQA, Fused HIP Graph)
         │  (optional ABC score, then semantic tokens; live KV reused for single-chunk NAR)
         ▼
  28-Layer NAR Flow-Matching MoT (native BF16, Fused WMMA FlashAttention-2, 9-NFE AB3 / 32-NFE Midpoint)
         │  (predicts continuous latents from semantic tokens)
         ▼
  Oobleck 1D VAE Decoder (MIOpen-free FP16 convs w/ cached hipBLASLt plans + F32 SnakeBeta, 52.76 dB SNR)
         │
         ▼
  44.1 kHz Stereo WAV (/v1/music/generations -> /v1/jobs/{id}/audio)
```

---

## Key Kernel & Runtime Optimizations

### 1. 2Q-per-KV Split-K GQA & Fused `U4A16 g=32` AR Decode Graph (`yue2_engine.hip`)
Autoregressive semantic token generation is strictly LPDDR5X-8000 bandwidth-bound, and at 3 minutes (`4,500+` tokens) the BF16 KV cache reaches `~516 MB` per step:
- **2Q-per-KV Shared Split-K GQA (`y2_gqa_decode_splitk_s1`):** YuE2 uses 16 query heads over 8 KV heads (`2:1` GQA). Launching 1 wave32 block per `(kvh, split)` (`8 × 32 = 256` blocks) loads each `K[t]` and `V[t]` vector **once** and updates both paired query heads (`2*kvh`, `2*kvh+1`) in registers using hardware `exp2f()` (`v_exp_f32`) with `scale * log2(e)`.
- **Fused Decode Epilogues (`y2_u4a16_g32_gate_up_swiglu_kernel`, `y2_u4a16_g32_gemv_add_1row_kernel`, `W8A16` equivalents):** Adapted from `breeze2`, `gate_up + SwiGLU` keeps the intermediate gate/up activations in registers, while `o_proj` and `down_proj` accumulate directly onto the residual stream `d_h` via L1/L2 direct loads — removing 84 kernel launches and intermediate GTT round-trips per token.
- **Fused QK-Norm + RoPE + Direct KV Write (`y2_qkv_qknorm_rope_kernel`):** Uses a precomputed 64-float `__constant__ c_rope_inv_freq` table (eliminating per-head `powf(1e6, ...)`) and writes K/V directly to `k_cache`/`v_cache` at `*d_pos` during single-token decode, eliminating the separate `y2_kv_write_one_kernel` launch.
- **Thread-Local HIP Graph:** Captures the entire 28-layer decode step + restricted-vocab `lm_head` (`32,769` tokens) via `hipStreamCaptureModeThreadLocal` (`top64_cos = 0.999658`, exact argmax match).

### 2. Single-Chunk Live AR KV Cache Reuse (`yue2_engine.hip`, `yue2_pipeline.rs`)
- `halo_yue2_nar_synthesize` can reuse `k_cache` and `v_cache` from AR decoding rather than prefill `[prefix + codec_tokens + MUSIC_END]` again.
- For single-chunk tracks (`frames <= (8192 - prefix - 4) / 2`), `yue2_pipeline.rs` runs one final `decode_step(MUSIC_END, pos)` and invokes `halo_yue2_nar_synthesize` with `ar_tokens = NULL`, skipping the redundant prefill completely (zero numerical drift; chunked tracks still prefill per chunk).

### 3. Fused RDNA 3.5 BF16 WMMA FlashAttention-2 for NAR (`y2_nar_wmma_flash_attn_kernel`)
- The NAR path uses a single tiled **`y2_nar_wmma_flash_attn_kernel`** (`BR = 64, BC = 64`, 4 wave32 warps/block, 42 KiB LDS) using native RDNA 3.5 **`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`** intrinsics and online `exp2f()` softmax over `[K_ar | K_nar]` directly in `[S, H, 128]` layout.
- The kernel avoids separate pack and unpack launches and does not materialize the quadratic score and probability matrices in GTT.

### 4. Adams-Bashforth 3 (AB3) Multistep Flow-ODE Solver & `hipBLASLt` Plan Caching
- **AB3 Multistep Solver (`steps < 0` in `halo_yue2_nar_synthesize`):** Ported from `ace`'s `dit_engine.hip`. Uses a midpoint start on step 0 and then reuses the last 3 velocity evaluations (`1 NFE/step`) via Gauss-Legendre Lagrange integration weights (`y2_ab_weights`).
  - **Max-Speed (`ms`, `8 intervals = 9 NFE`):** Achieves **`25.10 dB` SNR** (`0.99847` cosine vs. 32-step Midpoint golden).
  - **High-Precision (`hp`):** Retains `16-step Midpoint` (`32 NFE`, **`34.66 dB`** SNR, `0.99983` cosine).
- **Cached `hipBLASLt` Plans (`gemm_cache`):** Both `yue2_engine.hip` (`gemm_bf16_nt`) and `yue2_vae.hip` (`gemm_fp16_f32`) cache `hipblasLtMatmulDesc_t`, matrix layouts, and `hipblasLtMatmulAlgo_t` heuristics by `(M, N, K)`, eliminating thousands of per-song host heuristic lookups.

### 5. Pre-Folded MIOpen-Free Oobleck 1D VAE (`yue2_vae.hip`)
- Folds PyTorch `weight_norm` (`weight_g`, `weight_v`) into `FP16` weights offline (`yue2_vae_fp16.safetensors`, `127 MB`).
- Runs 1D strided convolutions and transposed convolutions through custom `im2col`/`col2im` + cached-plan `hipBLASLt` FP16 GEMMs with `FP32` `SnakeBeta` parameters and biases, matching FP32 PyTorch at **`52.76 dB` SNR** (`0.027×` RTF, `<0.8 s` for a 30 s song).

---

## Summary Results (`gfx1151`)

### Default HTTP generation (ABC on)

The API generates a chord-annotated ABC score by default (`generate_score: true`). The longest measured vocal ended naturally at 138 s. There is no full 180 s result with planning on.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s vocal | Unmeasured | **13.44 s** |
| 60 s vocal | Unmeasured | **29.82 s** |
| 138 s vocal | Unmeasured | **65.32 s** |
| 180 s vocal | Unmeasured | Unmeasured |

### Warm pipeline (ABC off)

With `generate_score: false`, YuE2 skips the score. The warm pipeline benchmark used an 80-token prefix and fixed lengths of 750, 1,500 and 4,500 frames. These are not default HTTP response times.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s vocal | 48.08 s (cold) | **6.48 s** |
| 60 s vocal | 32.05 s (warm) | **13.22 s** |
| 180 s vocal | Unmeasured | **54.57 s** |

The original `audiocpp` Q8_0 runs used a cold start for 30 s and a warm start for 60 s. Their planning settings were not recorded, so the times are for context, not a controlled speed comparison.

For the 30, 60 and 180 s tests without planning, AR decode reached 163.1, 157.0 and 136.9 tokens/s. NAR synthesis took 1.02, 2.21 and 17.38 s, respectively.

In the 200-frame `test_yue2` check, the `ms` solver took 0.541 s and reached 0.998471 cosine and 25.10 dB SNR against the 32-step midpoint reference. See [YuE2 benchmarks](../BENCHMARKS.md#default-http-generation-abc-on) for the High-Precision profile and memory use.
