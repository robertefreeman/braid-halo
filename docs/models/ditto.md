# DITTO Talking-Head (`ditto`) — Custom Kernels & Runtime Optimizations

The `ditto` engine in `braid-halo` (`kernels/ditto/` → `libhalo_ditto.a`, Rust integration in `src/engines/ditto/` and `src/routes/ditto.rs`) is a lossless **HIP + Rust** port of the **DITTO** talking-head synthesis pipeline (`HuBERT` → `LMDM` motion diffusion → `LivePortrait` 3D warp + SPADE renderer) for AMD **Strix Halo** (`gfx1151`, Radeon 8060S) with **zero Python, PyTorch, MIOpen, or FFmpeg** at runtime.

Weights are hosted at [`robrary/ditto-talkinghead-f16-halo`](https://huggingface.co/robrary/ditto-talkinghead-f16-halo) (`1.23 GiB`, lossless FP16/FP32 safetensors converted from `ditto-f16.gguf` with pre-tuned `gfx1151` `ditto_tune.bin`).

---

## Architecture Overview

```text
  Portrait Image ──► CPU Prep (SCRFD + 106-pt + MediaPipe EyeMesh, Zen 5 AVX-512)
                          │
                          ▼
               GPU Source Extract (Appearance 3D + Motion ConvNeXt + 203-pt)
                          │
  16 kHz Audio ──► HuBERT (B=8 batched, HIP Graph) ──► LMDM 50-step DDIM (HIP Graph)
                          │                                      │
                          │         (Overlapped under GTT-first) │
                          ▼                                      ▼
               LivePortrait 3D Warp (Winograd 3D + Wave32 FFT 7×7×7 Mask)
                          │
                          ▼
               SPADE Decoder (Winograd 2D + Non-Atomic Fused InstanceNorm)
                          │
                          ▼
               GPU Affine Paste-Back Compositor (Double-Buffered Async D2H)
                          │
                          ▼
               MJPEG Stream (/v1/avatar/sessions/{id}/render) or WebSocket PCM→JPEG
```

---

## Why `audio.cpp` Was Bottlenecked on Strix Halo (`gfx1151`)

- Prebuilt `audiocpp` Vulkan failed during graph compilation (`IM2COL_3D` unsupported).
- Prebuilt `audiocpp` CPU crashed with `Illegal instruction` (`AMX`).
- Source-built `0xShug0/audio.cpp` HIP (`-DENGINE_HIP_STRIX_HALO_OPTIMIZATIONS=ON`) materialized **`6,199.5 MiB` (~6.2 GiB)** of `IM2COL_3D` compute scratch buffers and rendered at **`882.4 ms/frame` (`1.13 FPS`)** — taking **5m 56s (`355.76 s`, `RTF 22.58`)** for a 15.75 s speech clip.

---

## Key Lossless Optimizations (`libhalo_ditto.a` + Rust)

1. **Bounded 126 MiB GTT-First Scratch Arena (`DITTO_ALLOC_MODE=gtt_nc`):**
   - Replaces GGML's 6.2 GiB graph scratch with a bounded **`126.0 MiB`** reusable GTT arena (`+2.68 MiB` delta on the 2 GiB BIOS UMA VRAM carve-out; `0 MiB` VRAM eviction pressure).
   - Coherent GTT override (`DITTO_MASK_FFT_COH=1`) for the two 33 MiB 7×7×7 FFT weight tables.
2. **Winograd `F(2×2, 3×3)` 2D/3D + Autotuned `hipBLASLt` (`ditto_tune.bin`):**
   - Hourglass 3D Winograd (`run_wino3d`) eliminates zero-padded depth slices (`d_pad = 0, 17`), offsets `kd = 0, 2` GEMMs to `D - 1`, and folds BatchNorm into weights at load time.
   - Decoder `G_middle`, `up_0`, `up_1`, and `conv_img` run as batched Winograd GEMMs with factored 64×64 SPADE shared layers, fused `PixelShuffle + Sigmoid`, and vectorized `__half2` interior loads.
3. **Wave32 32×32 FFT 7×7×7 Mask Conv3D (WMMA Complex Accum):**
   - Replaces 7×7×7 `IM2COL_3D` with 3-chunk 32×32 R2C/C2R Wave32 FFTs + pure-register `v_wmma_f32_16x16x16_f16` complex accumulation.
   - Stores only the 16 valid depth slices (`144` tiles instead of `198`, skipping 54 zero-pad tiles) while keeping `X_re + X_im` at `15 MiB` inside the 32 MiB MALL cache (`mask_7x7x7`: `6.82 -> 5.05 ms`).
4. **Fusions & Memory-Bandwidth Diet:**
   - **Two-pass non-atomic InstanceNorm stats** fused into `winograd_out_2d_f16_kernel` + 1-warp `instnorm_finalize_f32_kernel` (eliminates 14 standalone `instnorm_stats` DRAM passes/frame).
   - **Fused warp input:** `build_and_assemble_hourglass_input_kernel` + on-the-fly `mask_softmax_deform_kernel` drop `28.8 MiB/frame` of `ctx.sparse` + `ctx.hg_b` traffic.
   - **Fused HuBERT (`B=8`, `4.21 ms/chunk`) & LMDM (`134 ms/window` vs `518 ms` in `audio.cpp`)** with per-step HIP graphs and load-time U8 renderer HIP graph warmup.
5. **Overlapped Pipeline & GPU Paste-Back Compositing:**
   - Under GTT-first allocation, Motion (`HuBERT + LMDM`) runs concurrently with LivePortrait rendering window-by-window (`-860 ms` wall time).
   - `composite_paste_back_u8_kernel` performs the affine paste-back on GPU with **double-buffered async D2H (`copy_stream` + 2× pinned buffers)**, leaving Zen 5 CPU threads (`target-cpu=znver5`) free for JPEG encoding.

---

## Summary Results (`gfx1151`, 15.75 s speech, `768×1162` @ `25 FPS`, 394 frames)

| Metric | `audio.cpp` HIP (`ggml`) | `braid-halo` (`ditto`, lossless FP16) | Speedup |
|---|---:|---:|---:|
| Portrait Prep | 212.35 ms | **499.6–547.8 ms** | CPU SCRFD/Eye + GPU extract |
| Audio Motion (`HuBERT + 6× LMDM`) | 7,767.50 ms | **1,311–1,406 ms** (overlapped) | **5.5–5.9× faster** |
| Neural Render (394 frames, `512×512`) | 347,660.81 ms (`882.4 ms/f`, `1.13 FPS`) | **15,044 ms (`38.18 ms/f`, `26.19 FPS`)** | **23.1× faster** |
| Pipeline Wall Time | 355,443.39 ms (`1.11 FPS`) | **16,411 ms (`24.01 FPS`)** | **21.66× faster** |
| Total Session Wall Time | 355,761.30 ms (`RTF 22.58`) | **16,959 ms (`RTF 1.076`)** | **20.98× faster** |
| Renderer GPU Compute Scratch | 6,199.50 MiB | **126.00 MiB** (GTT-first) | **49.2× smaller** |
| Golden Frames `{0, 50, 100, 200, 300, 393}` | reference | **`cos 0.999959–0.999966`, `PSNR 51.04–51.79 dB`** | Exact visual parity |

---

## Optional MP4 output

Build with `cargo build --release --features ditto-mp4`, or pass
`--build-arg BRAID_FEATURES=ditto-mp4` to `docker build`. Default builds do not
link the codecs. The MP4 path adds no service, runtime packages or FFmpeg.

1. `POST /v1/avatar/jobs?output=mp4` with multipart `image` and `audio` (WAV),
   or use `session_id` instead of `image`. `output=mp4` can also be a multipart
   field. Optional query parameter `qp` (0–51, default 23): lower is higher quality.
2. Poll `GET /v1/avatar/jobs/{id}` until `status` is `done`, `error` or `cancelled`
   (`queued` and `running` are in progress).
3. `GET /v1/avatar/jobs/{id}/mp4` downloads the file as `video/mp4`.
   A job that is not ready, failed or cancelled returns `409`; a missing job or an MJPEG
   job returns `404`. MP4 requests on builds without the feature return `501`.
4. `DELETE /v1/avatar/jobs/{id}` cancels a queued or running job (idempotent; a finished job is
   left unchanged). A queued job gives its GPU slot back before the model loads; a running
   job stops at the next frame (measured about 0.5 s). The job then reports `status: "cancelled"`.

MP4 contains H.264 at 25 fps (BT.709, 4:2:0) and AAC-LC at the uploaded WAV's
sample rate and channel count. Use mono or stereo WAV at a standard AAC sample
rate, up to 180 seconds (a 179 s clip rendered in 212 s, RTF 1.19, 13.7 MiB, on `gfx1151`). Odd output dimensions lose one pixel on the right or
bottom to fit 4:2:0. Jobs do not keep JPEG copies. In-memory MP4 results are
lost on restart; new submissions evict the oldest completed MP4 job once eight
MP4 jobs are retained. The H.264 payload is limited to 32 MiB per job.

Omit `output` to keep the existing MJPEG job and `/stream` endpoint. Session
render and WebSocket streaming are unchanged.

## License & Attribution

Engine code in `braid-halo` is **Apache-2.0**. Downloaded model weights (`robrary/ditto-talkinghead-f16-halo`) are **non-commercial research only** because the combined checkpoint bundles **InsightFace** (`SCRFD` / `2d106det`) weights alongside **DITTO** (`Apache-2.0`), **LivePortrait** (`MIT`), and **MediaPipe** (`Apache-2.0`).
