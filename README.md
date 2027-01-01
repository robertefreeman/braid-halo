# braid-halo

**`braid-halo`** builds custom, bare-metal HIP + Rust inference engines for specialized and less-mainstream models—multimodal networks, audio/video generators, and language models that don't have dedicated, heavily optimized community inference engines behind them.

Rather than settling for generic PyTorch or unoptimized runtimes, the goal of this project is to target **AMD Strix Halo** (`Ryzen AI MAX+ 395` / `Radeon 8060S`, `gfx1151`) directly with hand-tuned custom GPU kernels, architecture-aware memory layouts, and zero Python/PyTorch/MIOpen overhead—**maximizing throughput without degrading output quality**.

Today, Braid serves seven local models — **image segmentation**, **text-to-speech & voice design**, **two music generators**, **sound effects**, **talking-head avatar video**, and a **looped hybrid LLM** — behind a single lightweight web dashboard and unified API (`:8000`).

### Why Braid?
- **Custom engines for underserved models:** Mainstream text LLMs get vLLM, SGLang, and llama.cpp; specialized vision, speech, music, SFX, and avatar pipelines are usually left on slow PyTorch or fallback runtimes. Braid brings custom HIP kernels, HIP Graphs, and hardware-tuned GEMMs to those models while enforcing strict numerical parity gates against reference outputs.
- **Tiny ~65.5 MB Docker image:** Typical ROCm PyTorch containers weigh `25+ GB` (and even a minimal ROCm runtime starts over `1 GB`). Braid ships as a `FROM scratch` container with a custom `121 KB` ROCm loader (`mini-comgr`) and zero Python, PyTorch, MIOpen, or LLVM at runtime.
- **Local generation on the Radeon 8060S:** ACE generated a three-minute vocal in 78.30 s, YuE2 took 54.57 s for three minutes (**with ABC planning off**; the HTTP API turns planning on by default), and DITTO renders talking-head video at `26.19 FPS` neural (`24.01 FPS` end-to-end) — **20.98× faster** than `audio.cpp` HIP with lossless parity.
- **Runs all six models on one machine without running out of memory:** Keep interactive tools (vision and speech) loaded for instant responses while larger music, SFX, and avatar models load on demand in `1–2 s` and unload automatically when idle — dropping GPU memory down to `~450 MiB`.
- **Zero weights baked in:** Pick the models you want in the Web UI (or `braid.toml`), and Braid streams the model weights straight from Hugging Face.

## Supported Models

| Model ID | Model | Max-Speed (`ms`, default) | High-Precision (`hp`) | Live GPU GTT (`ms`) |
|---|---|---|---|---:|
| **`sam31`** | **Braid SAM 3.1** (Image Segmentation) | `W4A4 ConvRot` ViT + `FP16` Dual FPN | Hybrid `FP16` global ViT | `2.06 GiB` |
| **`breeze2`** | **Braid Breeze-TTS-2** (Speech & Voice Design) | Hybrid `U4A16` + `W8A16` TE + `FP16` Vocoder | Full `W8A16` + `FP16` | `3.58 GiB` |
| **`ace`** | **Braid ACE Music V1 Flash** (Text-to-Music) | `U4A16` LM + `BF16` DiT | `W8A16` LM + `BF16` DiT | `7.93 GiB` |
| **`yue2`** | **Braid YuE2-3B** (Vocal & Instrumental Music) | `U4A16` AR + `BF16` NAR (`AB3`, 9 NFE + WMMA FA-2) | `W8A16` AR + `16` steps | `5.86 GiB` |
| **`sfx`** | **Braid Stable Audio 3 Small-SFX** (Sound Effects) | `FP16` T5Gemma + `0.5B` DiT (8-step) + `FP16` SAME-S | `FP16` (same) | `1.35 GiB` |
| **`ditto`** | **Braid DITTO Talking-Head** (Avatar Video) | Lossless `FP16` HuBERT + 50-step LMDM + LivePortrait 3D Warp/SPADE (GTT-first) | `FP16` (same) | `1.65 GiB` |
| **`dory2`** | **Braid Dory 2.0 4B** (Looped Hybrid LLM) | Hybrid `NVFP4_G16` + `Q6A16_G32` (near-lossless) + `BF16` host-mmap embed (`1–4` loops) | `W8A16` + `BF16` | `3.99 GiB` *(32K ctx)* |
| **`dory2-abliterated`** | **Braid Dory 2.0 4B Abliterated** (refusals removed, off by default) | Same as `dory2` | `W8A16` + `BF16` | `3.99 GiB` *(32K ctx)* |

## Benchmarks on Strix Halo

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| SAM 3.1 · image encode (1008 × 1008) | 341–370 ms | **224 ms** |
| Breeze-TTS-2 · saved voice (~58 s) | 51.30 s | **27.11 s** |
| ACE · 180 s vocal (warm) | 526.81 s | **78.30 s** |
| YuE2 · 60 s vocal (default HTTP, ABC on) | Unmeasured | **29.82 s** |
| YuE2 · 180 s vocal (warm, ABC off) | Unmeasured | **54.57 s** |
| DITTO · 15.75 s avatar (394 frames, `768×1162` @ `25 FPS`) | 355.76 s (`1.13 FPS`) | **16.96 s (`24.01 FPS` / `26.19 FPS` render)** |

These are Max-Speed (`ms`) results. The baseline is stock ROCm PyTorch for SAM and `audiocpp` Q8_0 for audio. YuE2’s default HTTP runs include score generation. The fixed-length test without planning measures the pipeline only.

See [all benchmarks](docs/BENCHMARKS.md) for test conditions, High-Precision results, memory use and quality checks.

### Kernel & Runtime Deep Dives
- **[SAM 3.1 (`docs/models/sam31.md`)](docs/models/sam31.md)** — ConvRot `W4A4` `iu4` WMMA, fused epilogues, pre-RoPE FlashAttention, MIOpen-free FPN, HIP Graphs, 4K GPU crop post-processing
- **[Breeze-TTS-2 (`docs/models/breeze2.md`)](docs/models/breeze2.md)** — CPU-resident `T5Gemma2` embeddings, `U4A16` CFG-fused `B=2` backbone, single-graph 15-step Hybrid Depth Decoder, MIOpen-free `FP16`/`FP32` vocoder, PCM streaming
- **[ACE Music V1 Flash (`docs/models/ace.md`)](docs/models/ace.md)** — Looped `Qwen3.5-2B` Gated DeltaNet (`U4A16 g=32` + `F32` states), paired prompt prefill, host-mapped text encoders, native `BF16` DiT and direct 7×7 audio output convolution
- **[YuE2-3B (`docs/models/yue2.md`)](docs/models/yue2.md)** — `U4A16` AR MoT with 2Q-per-KV Split-K GQA & fused HIP Graph epilogues, single-chunk AR KV reuse, native RDNA 3.5 BF16 WMMA FlashAttention-2 + 9-NFE AB3 NAR solver, cached-plan Oobleck 1D VAE
- **[Stable Audio 3 Small-SFX (`docs/models/sfx.md`)](docs/models/sfx.md)** — `FP16` T5Gemma + 0.5B DiT (8-step ping-pong) + `FP16` SAME-S decoder (`44.1 kHz` stereo up to 20 s)
- **[DITTO Talking-Head (`docs/models/ditto.md`)](docs/models/ditto.md)** — Lossless `FP16` HuBERT (`B=8`) + 50-step LMDM + LivePortrait Winograd 2D/3D & Wave32 FFT 7×7×7 mask, non-atomic fused InstanceNorm, GTT-first 126 MiB scratch, Motion↔Render overlap, GPU paste-back with async double-buffered D2H (**20.98×** faster than `audio.cpp` HIP)
- **[Dory 2.0 4B (`docs/models/dory2.md`)](docs/models/dory2.md)** — Looped hybrid Gated DeltaProduct (`m=3` Householder) + NoPE GQA (`24Q/8KV`) + `relu²` MLP, near-lossless `NVFP4_G16 + Q6A16_G32`, RDNA 3.5 `v_dot2_f32_bf16` + heterogeneous fused GEMV, Host LRU Prefix Cache, and PLD/hybrid speculative decoding (**`81.9 / 59.1 / 36.9 tok/s`** plain at `L=1/2/4`, up to **`126 / 86 / 62 tok/s`** on structured JSON)

## Key Features

- **Per-Model Hot / Cold Residency:** Pin interactive models (`sam31`, `breeze2`) **Hot** in GPU memory while keeping large music models (`ace`, `yue2`) **Cold**—loading on demand in `~1–2 s` from NVMe and auto-evicting back to **`~450 MiB` GTT** when idle.
- **Global & Per-Model Eviction Timer:** Single `default_evict_after_sec` with per-model `evict_after_sec` overrides, plus an optional `gtt_budget_gib` guard that auto-evicts LRU idle cold models before loading a new one.
- **Priority GPU Scheduler & Slots:** Configurable `max_concurrent_slots` and `max_queued_jobs`. Interactive vision/TTS requests (`High` priority) preempt queued music renders (`Normal` priority).
- **Per-Model Generation Limits:** Configure `max_duration_sec`, `max_chars`, `max_sessions`, `enable_pcs`, `default_steps`, and `max_ctx` per model.
- **Built-in Web UI (`/`):** One dependency-free page (~10 KB gzipped, embedded in the binary, strict CSP, no external requests). Live GTT/RAM/slot/queue telemetry with a near-limit indicator, one primary action per model state (Download / Load / Unload, with confirmation for Unload and Re-download), Hot/Cold and Max-Speed/High-Precision toggles, per-model limits, a sticky unsaved-changes bar with Discard and Save & apply, separate browser-key and server-token fields (both masked), and a phone-friendly layout. Browser test: `python3 tests/ui_test.py` (needs `pip install playwright` and Chrome).

## Quick Start (Strix Halo Linux)

```bash
git clone https://github.com/robertefreeman/braid-halo.git
cd braid-halo
docker compose up -d
```

Open **`http://<your-strix-halo>:8000`** to enable models, download weights from Hugging Face, and tune Hot/Cold, eviction timers, slots, and limits.

To pre-configure headlessly, copy `braid.example.toml` to `./data/braid.toml` before starting. Optional bearer authentication can be enabled with `BRAID_API_TOKEN` or `BRAID_API_TOKEN_FILE`.

## Unified API (`:8000`)

- **Control Plane & UI:** `GET /`, `GET /health/live`, `GET /health/ready`, `GET /v1/models`, `GET /v1/admin/status`, `GET|PUT /v1/admin/config`, `POST /v1/admin/models/{id}/{download|load|evict}`
- **SAM 3.1 Vision:** `POST /v1/vision/sessions` *(alias `/v1/sessions`)*, `POST /v1/vision/sessions/{id}/segment`, `POST /v1/vision/sessions/{id}/detect`, `POST /v1/vision/segment`, `POST /v1/vision/detect`, `DELETE /v1/vision/sessions/{id}`, `GET /v1/vision/ws` *(alias `/v1/ws`)*
- **Breeze-TTS-2 Speech:** `POST /v1/audio/speech` (WAV), `POST /v1/audio/speech/stream` (`24 kHz s16le` PCM), `GET /v1/audio/voices`
- **ACE & YuE2 Music:** `POST /v1/music/generations` (`"model": "ace" | "yue2"`), `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/audio`
- **Stable Audio 3 Small-SFX:** `POST /v1/audio/sound-effects`, `GET /v1/jobs/{id}`, `GET /v1/jobs/{id}/audio`
- **DITTO Talking-Head Avatar:** `POST|GET /v1/avatar/sessions`, `DELETE /v1/avatar/sessions/{id}`, `POST /v1/avatar/sessions/{id}/render` (MJPEG), `GET /v1/avatar/sessions/{id}/stream` (WebSocket PCM16LE → JPEG), `POST /v1/avatar/jobs`, `GET|DELETE /v1/avatar/jobs/{id}` (DELETE cancels), `GET /v1/avatar/jobs/{id}/stream`. Optional [MP4 output](docs/models/ditto.md#optional-mp4-output) accepts a portrait and WAV and returns a downloadable H.264/AAC file.
- **Dory 2.0 4B LLM (OpenAI-compatible):** `POST /v1/chat/completions` (streaming SSE & non-streaming, `<think>` reasoning, `<tool_call>` parsing, per-request `loops: 1..4`), `POST /v1/completions`.

## Licensing

Original Rust server, scheduler, Web UI, and custom HIP kernels in `braid-halo` are licensed under **Apache-2.0**. Downloaded model weights from Hugging Face remain subject to their respective upstream licenses (Meta SAM License, BreezeBlue Research & Non-Commercial License, ACE-Step License, YuE2 License, Stability AI Community License + Gemma Terms of Use, and DITTO Apache-2.0 / LivePortrait MIT / MediaPipe Apache-2.0 / InsightFace Non-Commercial Research).
