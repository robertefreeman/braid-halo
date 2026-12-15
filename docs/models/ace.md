# ACE Music V1 Flash (`ace`) — Custom Kernels & Runtime Optimizations

The `ace` engine runs `ACE-Music/ACE-Music-V1-Flash` on AMD Strix Halo (`gfx1151`). The [Rust pipeline](../../src/engines/music/ace_pipeline.rs) calls [HIP kernels](../../kernels/music/) through `libhalo_music.a`. The optimized `ms` build generated a three-minute vocal in **78.30 seconds** with the model already loaded.

---

## Architecture Overview

```text
  Style + Lyrics Prompt
         │
         ├──► Looped Qwen3.5-2B Music LM (U4A16 g=32 / W8A16, Gated DeltaNet + Full Attn, HIP Graph)
         │          │  (generates semantic music tokens @ 116–124 tok/s)
         ▼          ▼
  Dual Qwen3.5 Text Encoders (W8A16, host-mmap BF16 embeddings)
         │
         ▼
  24-Layer Bidirectional Flow DiT (native BF16, hipBLASLt WMMA + GDN scan, AB3 solver)
         │
         ▼
  EAR_VAE2 Spectral Audio Decoder (FP16 convolutions + direct 7×7 output layer)
         │
         ▼
  48 kHz Stereo WAV (/v1/music/generations -> /v1/jobs/{id}/audio)
```

---

## Key Kernel & Runtime Optimizations

### 1. Pre-Fused Looped `Qwen3.5-2B` Music LM (`lm_engine.hip`, `lm_ops.hip`)
ACE's autoregressive music LM mixes **Gated DeltaNet (GDN)** linear-attention layers with full GQA layers and a recurrent loop boundary:
- **Offline Weight Fusion:** Pre-fuses `in_proj_qkvzba`, `qkv_proj`, and `gate_up_proj` during safetensors export, cutting per-layer GEMV dispatches and input-vector reads.
- **Coalesced `uint4` Wave32 `U4A16` (`g=32`) & `W8A16`:** Asymmetric per-group `UINT4` weights packed into 16-byte wave32 blocks with `FP16` `.scales`/`.mins` (`1.9 GB` LM file), pushing LM decode from `~30 tok/s` (`audiocpp`) to **`116–124 tok/s`** (`ms`) and **`78–81 tok/s`** (`hp`).
- **Exact `F32` Recurrent States:** Keeps Gated DeltaNet state matrices and precomputed orthogonal loop-boundary injection (`ortho_inject_kernel`) in `FP32` so 3-minute songs stay structurally coherent without drift (`0.999659` top-64 logit cosine, exact argmax).
- **Thread-Local HIP Graph Capture:** Captures the full LM decode step with `hipStreamCaptureModeThreadLocal` so concurrent background eviction/loading in `braid-halo` never conflicts with graph capture.

#### Paired prompt prefill

[The prefill path](../../kernels/music/lm_engine.hip) needs vocabulary scores only for the last prompt token. It processes earlier tokens in pairs when the loop depth is 2, the prompt has at least three tokens and every layer uses U4 gate/up and down projections. `pair_ffn` loads each group of weights once for both tokens. Attention, convolution history and recurrent updates still follow token order.

If one token remains before the last, it runs alone without the vocabulary head. The final token always uses the normal decode step. Short prompts and unsupported layouts use the original single-token path. No prompt state is cached across requests.

### 2. Host-Mmap `BF16` Text Encoder Embeddings (`text_encoder.hip`)
- Both causal `Qwen3.5` text encoders run in weight-only **`W8A16`** with host-mapped `BF16` embedding tables, avoiding GPU GTT bloat for vocabulary tables that are only touched during prompt encoding.
- Custom `gdn_prep`, `gdn_norm_qk`, `gdn_scan` (32-lane wave32 state scan), `gdn_gated`, and `causal_attn` kernels run the entire text encoder pass in milliseconds without PyTorch.

### 3. Native `BF16` Bidirectional DiT + AB3 Solver (`dit_engine.hip`, `dit_ops.hip`)
- **Why native `BF16` beat `W4A4` on the DiT:** On `gfx1151`, the 24-layer bidirectional DiT processes long sequences (`M = 768–2304` frames) where `hipBLASLt` BF16 WMMA hits high compute utilization. Quantizing the DiT to `W4A4` hurt audio fidelity and added dequant/rotation overhead, so `ace_dit_hp.safetensors` stays in native **`BF16`** for both `ms` and `hp` profiles.
- **Custom Bidirectional GDN & FlashAttention:**
  - `gdn_scan_lds32k_kernel` executes the forward/reverse Gated DeltaNet scans in 32 KB LDS per workgroup (paired with `reverse_rows_bf16_kernel` / `reverse_rows_f32_kernel`).
  - `bidir_gqa_flash_attn_kernel` and `refiner_cross_attn_kernel` handle full bidirectional GQA and text cross-attention without materializing `O(T²)` attention matrices.
- **Solver schedule:** `steps` counts intervals. The [AB3 solver](../../kernels/music/dit_engine.hip) makes one extra network evaluation at the first midpoint. The `ms` timing run used `steps = 9` (10 evaluations per window). The separate quality check used `steps = 8` (9 evaluations).

### 4. Pre-Folded MIOpen-Free `EAR_VAE2` Decoder (`audio_decoder.hip`)
- Folds spectral `weight_norm` into `FP16` convolution weights offline (`ace_decoder_fp16.safetensors`, `346 MB`).
- Most convolution layers use `im2col`/`col2im` and `hipBLASLt`. The final 7×7 layer maps 128 channels to just two outputs. [The direct kernel](../../kernels/music/direct7.hpp) computes both outputs together without writing a temporary column matrix. Each 32-lane wave covers eight adjacent frequency bins. It accumulates in FP32 and rounds to FP16 before adding the FP32 bias.

## Results on `gfx1151`

The original baseline is `audiocpp` Q8_0 (`ggml/HIP`). Each Max-Speed (`ms`) result is one warm request, from submission to WAV retrieval, with the model already loaded. The 30 s instrumental took 17.88 s on a cold start including model loading.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s instrumental | 74.11 s | **13.80 s** |
| 60 s vocal | 172.28 s | **26.74 s** |
| 180 s vocal | 526.81 s | **78.30 s** |

See [the ACE benchmarks](../BENCHMARKS.md#warm-generation-time) for High-Precision timings, audio checks and test conditions.
