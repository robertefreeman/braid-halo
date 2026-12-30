# Breeze-TTS-2 (`breeze2`) — Custom Kernels & Runtime Optimizations

The `breeze2` engine in `braid-halo` (`kernels/breeze2/` → `libhalo_breeze.a`, Rust integration in `src/engines/breeze2/` and `src/routes/breeze2.rs`) is a standalone **HIP + Rust** inference engine for **`BreezeBlue/Breeze-TTS-2`** (3.47B parameters) on AMD **Strix Halo** (`gfx1151`), eliminating Python, PyTorch, MIOpen, and the 2-container `audiocpp` adapter/engine split.

---

## Architecture Overview

```text
  Text + Style / Voice Prompt
         │
         ▼
  T5Gemma2 Text Encoder (26L, W8A16, CPU-resident 262K embed table)
         │
         ▼
  Qwen3 Semantic Backbone (28L, U4A16 g=32 / W8A16, B=1 & CFG-fused B=2 HIP Graph)
         │  (1 semantic codebook / 80 ms frame @ 12.5 Hz)
         ▼
  Llama-3 Depth Decoder (12L, Hybrid W8A16 attn + U4A16 MLP, single 15-step HIP Graph)
         │  (15 acoustic codebooks / frame)
         ▼
  Qwen3TTSTokenizerV2 Vocoder (MIOpen-free FP16 convs + FP32 SnakeBeta, 0.75 ms/frame)
         │
         ▼
  24 kHz WAV (/v1/audio/speech) or Low-Latency s16le PCM Stream (/v1/audio/speech/stream)
```

---

## Request Parameters and Limits

| Field | Default | Notes |
|---|---:|---|
| `temperature` | `0.9` | `0` is greedy |
| `top_k` | `50` | `0` disables |
| `top_p` | `1.0` | |
| `repetition_penalty` | `1.1` | First codebook only; values below `1.0` are raised to `1.0` |

Sampling defaults follow the official `breezeblue-ai/breeze-tts` runtime.

A prompt may use at most 1024 rows (text tokens plus reference audio frames). `/v1/audio/speech` returns `400` beyond that; the streaming endpoint aborts the body.

Chunked vocoder decode keeps 144 frames of left context (72 when streaming). This is an approximation of a full decode: about 50 dB SNR at 144 frames and 28 dB at 72, measured on two distinct saved voices.

---

## Key Kernel & Runtime Optimizations

### 1. Memory-Bandwidth-Optimal `U4A16 g=32` & `W8A16` GEMV Kernels (`breeze_ops.hip`)
Autoregressive speech synthesis is strictly LPDDR5X-8000 memory-bandwidth bound during decode (`B=1` for saved voices, `B=2` for classifier-free guidance voice design):
- **Coalesced Wave32 `U4A16` (`group_size = 32`):** Asymmetric unsigned INT4 weights are packed into `uint4` (`16-byte`) wave32 transactions with `FP16` `.scales` and `.mins`, dequantizing directly in registers into `BF16`/`FP32` FMA accumulators.
- **Fused Epilogues:**
  - **Fused `Gate+Up+SwiGLU`:** Reads the input vector once and computes `silu(gate) * up` in registers before writing the down-projection input.
  - **Fused `GEMV + ResidualAdd`:** Adds `o_proj` and `down_proj` directly onto the residual stream without an extra read/write pass.
  - **Fused `RMSNorm` + `QK-Norm + RoPE`:** `bb_decode_qkv_rope_kernel` and `dd_qkv_rope_kernel` combine Q/K RMSNorm, RoPE rotation, and KV-cache append into a single kernel launch.

### 2. Hybrid Depth Decoder Quantization — Solving Long-Form Drift (`depth_engine.hip`)
- The 12-layer Llama-3 depth decoder runs **15 autoregressive steps per 80 ms audio frame** (`187.5` steps/second of audio) — accounting for the majority of total synthesis time.
- Pure `U4A16` on depth attention caused subtle high-frequency buzz/drift on 60 s generations.
- **Fix (`ms` profile):** Keep depth-decoder attention projections in **`W8A16`** while quantizing depth MLPs with **MSE-calibrated `U4A16 g=32`**. This preserves crisp acoustic detail over 60+ s speech while keeping the full 15-step depth loop at **`28.0 ms/frame`**.

### 3. Single-Graph 15-Step Unrolled Depth HIP Graph & CFG-Fused `B=2` Backbone Graph
- **Depth Decoder (`depth_engine.hip`):** All 15 codebook steps (`12` layers × `15` steps + `dd_cfg_sample_kernel` on-GPU sampling) are captured into a **single `hipGraphExec_t`** (`hipStreamCaptureModeThreadLocal`) so the CPU issues **1 graph replay per 80 ms frame** instead of ~1,500 individual kernel launches.
- **Backbone (`backbone_engine.hip`):** Both `B=1` (saved voice) and CFG-fused `B=2` (conditional + unconditional batch in one pass for `breeze-design`) are captured as HIP Graphs with Split-K GQA attention (`bb_decode_attn_kernel`).

### 4. CPU-Resident `T5Gemma2` Embedding Table (`text_encoder.hip`)
- `T5Gemma2`'s `262,144 × 1152` BF16 embedding table occupies **`~604 MB`** yet is only indexed once per prompt for a handful of tokens.
- Keeping the embedding table host-resident (CPU lookup → tiny H2D copy of `[T, 1152]`) saves **`~604 MiB` of GPU GTT** with negligible (<0.2 ms) latency impact. Centered `RMSNorm (+1)` weights are pre-baked offline during safetensors export.

### 5. MIOpen-Free Stateful `24 kHz` Vocoder (`codec_engine.hip`)
- Replaces MIOpen 1D convolutions/transposed convolutions with `causal_im2col_1d_kernel` / `causal_col2im_1d_kernel` + `hipBLASLt` FP16 GEMMs and custom `causal_dwconv1d_kernel` for depthwise convs.
- Keeps `SnakeBeta` (`snake_beta_ct_kernel`) and LayerNorm/RMSNorm in `FP32` for **`54.3 dB` SNR** vs. upstream FP32 PyTorch at **`0.75 ms/frame`** (`106×` faster than real-time).

### 6. Native `24 kHz s16le` Streaming & Zero-Copy Voice Profiles (`breeze_engine.hip`, `voices.rs`)
- Decodes and flushes audio chunks every few frames straight into an `axum` HTTP byte stream (`/v1/audio/speech/stream`), delivering **`324–338 ms` Time-To-First-Audio (TTFA)** — vs. no streaming in the legacy container.
- Loads `.voice.json` reference profiles directly in Rust and embeds reference acoustic frames on GPU (`embed_ref_frames_kernel`).

---

## Summary Results (`gfx1151`)

The original baseline is `audiocpp` Q8_0 (`ggml/HIP`). It used separate adapter and engine containers.

### Max-Speed (`ms`, hybrid U4A16)

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| Saved voice (~6 s) | 4.93 s | **3.58 s** |
| Voice design (~10 s) | 9.47 s | **4.34 s** |
| Saved voice (~58 s) | 51.30 s | **27.11 s** |
| Streaming: time to first audio | Not supported | **324–338 ms** |

### High-Precision (`hp`, W8A16)

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| Saved voice (~6 s) | 4.93 s | **3.98 s** |
| Voice design (~10 s) | 9.47 s | **6.74 s** |
| Saved voice (~58 s) | 51.30 s | **32.07 s** |
| Streaming: time to first audio | Not supported | **407 ms** |

Streaming measures the time until the first 24 kHz PCM audio arrives, not the duration of the entire request. The baseline used 4.19 GiB of GPU GTT. Braid used 3.58 GiB for `ms` and 4.26 GiB for `hp`.
