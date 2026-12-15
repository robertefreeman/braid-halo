# YuE2-3B (`yue2`) — Custom Kernels & Runtime Optimizations

The `yue2` engine in `braid-halo` (`kernels/music/yue2_engine.hip`, `yue2_vae.hip` → `libhalo_music.a`, Rust pipeline in `src/engines/music/yue2_pipeline.rs`) is a standalone **HIP + Rust** inference engine for **`m-a-p/YuE2-3B`** + **`m-a-p/YuE2-Vae`** on AMD **Strix Halo** (`gfx1151`). It cuts GPU memory footprint by **`>2.8×`** (`5.86 GiB` resident vs. `19.9 GiB` on `audiocpp`) and generates a 3-minute song in **`54.57 s` (`0.303×` RTF)** warm — **`1.81×` faster** than our initial custom HIP implementation (`99.03 s`) while improving NAR latent SNR by **`+1.15 dB`**.

---

## Architecture Overview

```text
  Style + Lyrics Prompt (Qwen Tiktoken BPE in Rust)
         │
         ▼
  28-Layer AR Mixture-of-Transformers (U4A16 g=32 / W8A16, 2Q-per-KV Split-K GQA, Fused HIP Graph)
         │  (generates semantic acoustic tokens @ 137–165 tok/s; live KV reused for single-chunk NAR)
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
- **2Q-per-KV Shared Split-K GQA (`y2_gqa_decode_splitk_s1`):** YuE2 uses 16 query heads over 8 KV heads (`2:1` GQA). Launching 1 wave32 block per `(kvh, split)` (`8 × 32 = 256` blocks) loads each `K[t]` and `V[t]` vector **once** and updates both paired query heads (`2*kvh`, `2*kvh+1`) in registers using hardware `exp2f()` (`v_exp_f32`) with `scale * log2(e)`. This cuts long-context KV cache memory traffic by **50%**, lifting 180 s AR decode from **`91.8 → 136.9–140.3 tok/s` (+49–53%)**.
- **Fused Decode Epilogues (`y2_u4a16_g32_gate_up_swiglu_kernel`, `y2_u4a16_g32_gemv_add_1row_kernel`, `W8A16` equivalents):** Adapted from `breeze2`, `gate_up + SwiGLU` keeps the intermediate gate/up activations in registers, while `o_proj` and `down_proj` accumulate directly onto the residual stream `d_h` via L1/L2 direct loads — removing 84 kernel launches and intermediate GTT round-trips per token.
- **Fused QK-Norm + RoPE + Direct KV Write (`y2_qkv_qknorm_rope_kernel`):** Uses a precomputed 64-float `__constant__ c_rope_inv_freq` table (eliminating per-head `powf(1e6, ...)`) and writes K/V directly to `k_cache`/`v_cache` at `*d_pos` during single-token decode, eliminating the separate `y2_kv_write_one_kernel` launch.
- **Thread-Local HIP Graph:** Captures the entire 28-layer decode step + restricted-vocab `lm_head` (`32,769` tokens) via `hipStreamCaptureModeThreadLocal` (`top64_cos = 0.999658`, exact argmax match).

### 2. Single-Chunk Live AR KV Cache Reuse (`yue2_engine.hip`, `yue2_pipeline.rs`)
- Previously, `halo_yue2_nar_synthesize` always ran a full `ar_prefill_internal()` pass over `[prefix + codec_tokens + MUSIC_END]` even though the AR decode loop had just populated `k_cache`/`v_cache` for those exact tokens.
- For single-chunk tracks (`frames <= (8192 - prefix - 4) / 2`), `yue2_pipeline.rs` now runs one final `decode_step(MUSIC_END, pos)` and invokes `halo_yue2_nar_synthesize` with `ar_tokens = NULL`, skipping the redundant prefill completely (zero numerical drift; chunked tracks still prefill per chunk).

### 3. Fused RDNA 3.5 BF16 WMMA FlashAttention-2 for NAR (`y2_nar_wmma_flash_attn_kernel`)
- The earlier `nar_wmma_attention` path packed Q/KV into `[H, S, 128]`, ran 2 strided-batched `hipBLASLt` calls per 256-row chunk, materialized `O(T²)` FP32 scores and BF16 probabilities in GTT, and ran a 3-pass softmax + unpack.
- Replaced with a single tiled **`y2_nar_wmma_flash_attn_kernel`** (`BR = 64, BC = 64`, 4 wave32 warps/block, 42 KiB LDS) using native RDNA 3.5 **`__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32`** intrinsics and online `exp2f()` softmax over `[K_ar | K_nar]` directly in `[S, H, 128]` layout.
- Eliminates all pack/unpack kernels and frees `~220 MiB` of peak GTT scratch (`d_q_bh`, `d_k_bh`, `d_v_bh`, `d_o_bh`, `d_attn_scores`, `d_attn_probs`), cutting 180 s NAR time by **40%** on top of AB3 (`28.90 s → 17.38 s`).

### 4. Adams-Bashforth 3 (AB3) Multistep Flow-ODE Solver & `hipBLASLt` Plan Caching
- **AB3 Multistep Solver (`steps < 0` in `halo_yue2_nar_synthesize`):** Ported from `ace`'s `dit_engine.hip`. Uses a midpoint start on step 0 and then reuses the last 3 velocity evaluations (`1 NFE/step`) via Gauss-Legendre Lagrange integration weights (`y2_ab_weights`).
  - **Max-Speed (`ms`, `8 intervals = 9 NFE`):** Achieves **`25.10 dB` SNR** (`0.99847` cosine vs. 32-step Midpoint golden) — **+1.15 dB higher fidelity** than the previous `8-step Midpoint` (`16 NFE`, `23.95 dB` SNR) while cutting NAR evaluations by **44%**.
  - **High-Precision (`hp`):** Retains `16-step Midpoint` (`32 NFE`, **`34.66 dB`** SNR, `0.99983` cosine).
- **Cached `hipBLASLt` Plans (`gemm_cache`):** Both `yue2_engine.hip` (`gemm_bf16_nt`) and `yue2_vae.hip` (`gemm_fp16_f32`) cache `hipblasLtMatmulDesc_t`, matrix layouts, and `hipblasLtMatmulAlgo_t` heuristics by `(M, N, K)`, eliminating thousands of per-song host heuristic lookups.

### 5. Pre-Folded MIOpen-Free Oobleck 1D VAE (`yue2_vae.hip`)
- Folds PyTorch `weight_norm` (`weight_g`, `weight_v`) into `FP16` weights offline (`yue2_vae_fp16.safetensors`, `127 MB`).
- Runs 1D strided convolutions and transposed convolutions through custom `im2col`/`col2im` + cached-plan `hipBLASLt` FP16 GEMMs with `FP32` `SnakeBeta` parameters and biases, matching FP32 PyTorch at **`52.76 dB` SNR** (`0.027×` RTF, `<0.8 s` for a 30 s song).

---

## Summary Results (`gfx1151`)

### Matched Warm Timings (No ABC Planning, `yue2-ms`)

| Track | Initial `yue2-ms` (16 NFE Midpoint) | Phase 1 + AB3 (9 NFE) | **Optimized `yue2-ms` (9 NFE AB3 + WMMA FA-2)** | Speedup |
|---|---:|---:|---:|---:|
| **30 s** (`750` frames) | `8.31 s` (`0.277×`) | `6.88 s` (`0.229×`) | **`6.48 s`** (`0.216×` RTF) | **`1.28×` (`-22.0%`)** |
| **60 s** (`1500` frames) | `19.56 s` (`0.326×`) | `14.73 s` (`0.246×`) | **`13.22 s`** (`0.220×` RTF) | **`1.48×` (`-32.4%`)** |
| **180 s** (`4500` frames) | `99.03 s` (`0.550×`) | `65.98 s` (`0.367×`) | **`54.57 s`** (`0.303×` RTF) | **`1.81×` (`-44.9%`)** |

### NAR Solver Ablation (`test_yue2`, 200 Frames vs. 32-Step Midpoint Golden)

| Solver | NFE | Time | Cosine | SNR (dB) |
|---|---:|---:|---:|---:|
| Midpoint 8 steps *(previous `ms`)* | `16` | `0.994 s` | `0.998078` | `23.95 dB` |
| AB3 7 intervals | `8` | `0.546 s` | `0.998086` | `24.14 dB` |
| **AB3 8 intervals *(current `ms`, + WMMA FA-2)*** | **`9`** | **`0.541 s`** | **`0.998471`** | **`25.10 dB`** |
| AB3 9 intervals | `10` | `0.668 s` | `0.998703` | `25.81 dB` |
| AB3 15 intervals | `16` | `1.011 s` | `0.999012` | `27.01 dB` |
