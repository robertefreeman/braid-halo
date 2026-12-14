# YuE2-3B (`yue2`) — Custom Kernels & Runtime Optimizations

The `yue2` engine in `braid-halo` (`kernels/music/yue2_engine.hip`, `yue2_vae.hip` → `libhalo_music.a`, Rust pipeline in `src/engines/music/yue2_pipeline.rs`) is a standalone **HIP + Rust** inference engine for **`m-a-p/YuE2-3B`** + **`m-a-p/YuE2-Vae`** on AMD **Strix Halo** (`gfx1151`). It cuts GPU memory footprint by **`2.8×`** (`5.86 GiB` resident / `~7.2 GiB` peak vs. `19.9 GiB` on `audiocpp`) while delivering **`1.57×–5.48×` faster** vocal & instrumental synthesis.

---

## Architecture Overview

```text
  Style + Lyrics Prompt (Qwen Tiktoken BPE in Rust)
         │
         ▼
  28-Layer AR Mixture-of-Transformers (U4A16 g=32 / W8A16, Split-K GQA, HIP Graph)
         │  (generates semantic acoustic tokens @ 91–152.5 tok/s)
         ▼
  28-Layer NAR Flow-Matching MoT (native BF16, hipBLASLt WMMA batched attn, 8-step midpoint)
         │  (predicts continuous latents from semantic tokens)
         ▼
  Oobleck 1D VAE Decoder (MIOpen-free FP16 convs + F32 SnakeBeta, 52.76 dB SNR, 0.027× RTF)
         │
         ▼
  44.1 kHz Stereo WAV (/v1/music/generations -> /v1/jobs/{id}/audio)
```

---

## Key Kernel & Runtime Optimizations

### 1. Coalesced `U4A16 g=32` AR MoT + Fused QK-Norm/RoPE + Split-K GQA (`yue2_engine.hip`)
- **Pre-Fused Linear Projections:** `qkv_proj` and `gate_up_proj` are fused offline across all 28 Qwen3-style decoder layers (`yue2_ar_u4a16.safetensors`, `1.8 GB`; `yue2_ar_w8a16.safetensors`, `2.4 GB`).
- **Wave32 `U4A16` GEMV (`y2_u4a16_dequant_kernel` + shared `lm_ops.hip` kernels):** Asymmetric `UINT4` (`g=32`) packed into coalesced 16-byte `uint4` loads with `FP16` `.scales`/`.mins` reaches **`152.5 tok/s`** on 30 s tracks (`135.1 tok/s` at 60 s, `91.0 tok/s` at 180 s) with `0.99966` top-64 logit cosine (exact argmax; `0.999987` in `hp`).
- **Fused QK-Norm + RoPE + KV Write:** `y2_qkv_qknorm_rope_kernel` and `y2_kv_write_one_kernel` handle per-head QK-RMSNorm, rotary embeddings, and KV cache updates in minimal launches.
- **Split-K GQA + Thread-Local HIP Graph:** Cooperative Split-K attention keeps all 40 CUs busy across long contexts (up to `max_ctx = 8192`), captured into a `hipGraphExec_t` via `hipStreamCaptureModeThreadLocal`.

### 2. `hipBLASLt` BF16 WMMA Batched Attention for the 28-Layer NAR MoT (`yue2_engine.hip`)
- The Non-Autoregressive (NAR) velocity network processes the full track sequence simultaneously (`[T, D]`), making attention and FFN compute-bound rather than bandwidth-bound.
- **Batched WMMA Attention:** `y2_pack_q_bh_kernel`, `y2_pack_kv_bh_kernel`, and `y2_unpack_o_bh_kernel` pack heads into contiguous `[H, T, Dh]` slabs so `Q @ K^T` and `P @ V` execute via `hipBLASLt` strided-batched **`BF16` WMMA GEMMs** instead of scalar attention kernels.
- **Midpoint ODE Solver:**
  - **Max-Speed (`ms`):** `8-step midpoint` (`16 NFE`) hits **`23.95 dB` SNR** (`0.99808` cosine vs. 32-step reference).
  - **High-Precision (`hp`):** `16-step midpoint` (`32 NFE`) hits **`34.66 dB` SNR** (`0.99983` cosine).
- **Compact Memory Layout:** Reusing scratch buffers across the 28 NAR layers keeps peak GPU memory at **`~7.2 GiB`** (`ms`) / **`~8.1 GiB`** (`hp`) — down from **`19.9 GiB`** in `audiocpp`.

### 3. Pre-Folded MIOpen-Free Oobleck 1D VAE (`yue2_vae.hip`)
- Folds PyTorch `weight_norm` (`weight_g`, `weight_v`) into `FP16` weights offline (`yue2_vae_fp16.safetensors`, `127 MB`).
- Runs 1D strided convolutions and transposed convolutions through custom `im2col`/`col2im` + `hipBLASLt` FP16 GEMMs with `FP32` `SnakeBeta` parameters and biases, matching FP32 PyTorch at **`52.76 dB` SNR** while decoding at **`0.027×` RTF** (<1 s for a 30 s song).

---

## Summary Results (`gfx1151`)

| Prompt | `audiocpp` Q8_0 | `braid-halo` (`yue2` `hp`) | `braid-halo` (`yue2` `ms`) | Speedup (`ms`) |
|---|---:|---:|---:|---:|
| 30 s Vocal | `48.08 s` *(cold, `1.60×`)* | `13.92 s` (`0.46×`) | **`8.77 s`** (`0.29×` RTF) | **`5.48×`** |
| 60 s Vocal | `32.05 s` *(warm, `0.53×`)* | `32.92 s` (`0.55×`) | **`20.41 s`** (`0.34×` RTF) | **`1.57×` warm** |
| 180 s Vocal | — | — | **`99.56 s`** (`0.55×` RTF) | — |
| Resident / Peak GPU GTT | `19.9 GiB` | `~8.1 GiB` | **`5.86 GiB` / `~7.2 GiB`** | **`2.8×` smaller** |
