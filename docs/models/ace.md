# ACE Music V1 Flash (`ace`) — Custom Kernels & Runtime Optimizations

The `ace` engine in `braid-halo` (`kernels/music/` → `libhalo_music.a`, Rust pipeline in `src/engines/music/ace_pipeline.rs`) is a standalone **HIP + Rust** inference engine for **`ACE-Music/ACE-Music-V1-Flash`** on AMD **Strix Halo** (`gfx1151`), achieving **`4.8×–5.9×` faster** song generation than `audiocpp` Q8_0 (`ggml/HIP`).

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
  24-Layer Bidirectional Flow DiT (native BF16, hipBLASLt WMMA + GDN scan, 9 NFE AB3 solver)
         │
         ▼
  EAR_VAE2 Spectral Audio Decoder (MIOpen-free FP16 convs + F32 SnakeBeta, 56.32 dB SNR)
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

### 2. Host-Mmap `BF16` Text Encoder Embeddings (`text_encoder.hip`)
- Both causal `Qwen3.5` text encoders run in weight-only **`W8A16`** with host-mapped `BF16` embedding tables, avoiding GPU GTT bloat for vocabulary tables that are only touched during prompt encoding.
- Custom `gdn_prep`, `gdn_norm_qk`, `gdn_scan` (32-lane wave32 state scan), `gdn_gated`, and `causal_attn` kernels run the entire text encoder pass in milliseconds without PyTorch.

### 3. Native `BF16` Bidirectional DiT + 9-NFE AB3 Solver (`dit_engine.hip`, `dit_ops.hip`)
- **Why native `BF16` beat `W4A4` on the DiT:** On `gfx1151`, the 24-layer bidirectional DiT processes long sequences (`M = 768–2304` frames) where `hipBLASLt` BF16 WMMA hits high compute utilization. Quantizing the DiT to `W4A4` hurt audio fidelity and added dequant/rotation overhead, so `ace_dit_hp.safetensors` stays in native **`BF16`** for both `ms` and `hp` profiles.
- **Custom Bidirectional GDN & FlashAttention:**
  - `gdn_scan_lds32k_kernel` executes the forward/reverse Gated DeltaNet scans in 32 KB LDS per workgroup (paired with `reverse_rows_bf16_kernel` / `reverse_rows_f32_kernel`).
  - `bidir_gqa_flash_attn_kernel` and `refiner_cross_attn_kernel` handle full bidirectional GQA and text cross-attention without materializing `O(T²)` attention matrices.
- **Adams-Bashforth 3 (AB3) Flow Solver:** In `ms` mode, `9 NFE` (`steps = 8`) achieves `0.9978` latent cosine (`23.4 dB` SNR) vs. `16 NFE` in `hp` mode (`0.999956` cosine / `40.57 dB` SNR).

### 4. Pre-Folded MIOpen-Free `EAR_VAE2` Decoder (`audio_decoder.hip`)
- Folds spectral `weight_norm` into `FP16` convolution weights offline (`ace_decoder_fp16.safetensors`, `346 MB`).
- Executes 1D convolutions/transposed convolutions via `im2col`/`col2im` + `hipBLASLt` FP16 GEMMs with `FP32` `SnakeBeta` activations, matching upstream FP32 PyTorch at **`56.32 dB` SNR**.

---

## Summary Results (`gfx1151`)

| Prompt | `audiocpp` Q8_0 | `braid-halo` (`ace` `hp`) | `braid-halo` (`ace` `ms`) | Speedup (`ms`) |
|---|---:|---:|---:|---:|
| 30 s Instrumental | `74.11 s` (`2.47×`) | `21.40 s` (`0.71×`) | **`15.42 s`** (`0.51×` RTF) | **`4.81×`** |
| 60 s Vocal | `172.28 s` (`2.87×`) | `42.94 s` (`0.72×`) | **`30.91 s`** (`0.52×` RTF) | **`5.57×`** |
| 180 s Vocal | `526.81 s` (`2.93×`) | `124.72 s` (`0.69×`) | **`88.72 s`** (`0.49×` RTF) | **`5.94×`** |
| Live GPU GTT | `~10+ GiB` | `8.60 GiB` | **`7.93 GiB`** | — |
