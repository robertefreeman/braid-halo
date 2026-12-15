# braid-halo

A single, standalone **HIP + Rust** inference server for **AMD Strix Halo (`gfx1151`, Radeon 8060S)** that bundles custom, zero-PyTorch/zero-MIOpen kernels for four multimodal models behind one port (`:8000`) and a built-in Web UI.

No model weights are baked into the repo or Docker image—select the models you want in the Web UI or `braid.toml`, and `braid-halo` streams them straight from Hugging Face.

## Supported Models

| Model ID | Family | Max-Speed (`ms`, default) | High-Precision (`hp`) | Live GPU GTT (`ms`) | Throughput (`gfx1151`) |
|---|---|---|---|---:|---|
| **`sam31`** | Meta **SAM 3.1** (PVS + Open-Vocab PCS) | `W4A4 ConvRot` ViT + `FP16` Dual FPN | Hybrid `FP16` global ViT | `2.06 GiB` | `224 ms` encode · `3.9 ms` click |
| **`breeze2`** | **Breeze-TTS-2** (3.5B Speech & Voice Design) | Hybrid `U4A16` + `W8A16` TE + `FP16` Vocoder | Full `W8A16` + `FP16` | `3.58 GiB` | **`2.08×` realtime** · `324 ms` PCM TTFA |
| **`ace`** | **ACE Music V1 Flash** (Text-to-Music) | `U4A16` LM + `BF16` DiT | `W8A16` LM + `BF16` DiT | `7.93 GiB` | [78.30 s for a 3 min vocal](docs/BENCHMARKS.md#warm-generation-time) (warm, `0.44` RTF) |
| **`yue2`** | **YuE2-3B** (Vocal & Instrumental Music) | `U4A16` AR + `BF16` NAR (`AB3`, 9 NFE + WMMA FA-2) | `W8A16` AR + `16` steps | `5.86 GiB` | `0.22–0.30×` RTF (`54.6 s` / 3 min song) |

See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** for full `gfx1151` baseline comparisons, quality parity metrics, and all-Hot vs. Cold eviction memory telemetry.

### Kernel & Runtime Deep Dives
- **[SAM 3.1 (`docs/models/sam31.md`)](docs/models/sam31.md)** — ConvRot `W4A4` `iu4` WMMA, fused epilogues, pre-RoPE FlashAttention, MIOpen-free FPN, HIP Graphs, 4K GPU crop post-processing
- **[Breeze-TTS-2 (`docs/models/breeze2.md`)](docs/models/breeze2.md)** — CPU-resident `T5Gemma2` embeddings, `U4A16` CFG-fused `B=2` backbone, single-graph 15-step Hybrid Depth Decoder, MIOpen-free `FP16`/`FP32` vocoder, PCM streaming
- **[ACE Music V1 Flash (`docs/models/ace.md`)](docs/models/ace.md)** — Looped `Qwen3.5-2B` Gated DeltaNet (`U4A16 g=32` + `F32` states), paired prompt prefill, host-mapped text encoders, native `BF16` DiT and direct 7×7 audio output convolution
- **[YuE2-3B (`docs/models/yue2.md`)](docs/models/yue2.md)** — `U4A16` AR MoT with 2Q-per-KV Split-K GQA & fused HIP Graph epilogues, single-chunk AR KV reuse, native RDNA 3.5 BF16 WMMA FlashAttention-2 + 9-NFE AB3 NAR solver, cached-plan Oobleck 1D VAE

## Key Features

- **Per-Model Hot / Cold Residency:** Pin interactive models (`sam31`, `breeze2`) **Hot** in GPU memory while keeping large music models (`ace`, `yue2`) **Cold**—loading on demand in `~1–2 s` from NVMe and auto-evicting back to **`~450 MiB` GTT** when idle.
- **Global & Per-Model Eviction Timer:** Single `default_evict_after_sec` with per-model `evict_after_sec` overrides, plus an optional `gtt_budget_gib` guard that auto-evicts LRU idle cold models before loading a new one.
- **Priority GPU Scheduler & Slots:** Configurable `max_concurrent_slots` and `max_queued_jobs`. Interactive vision/TTS requests (`High` priority) preempt queued music renders (`Normal` priority).
- **Per-Model Generation Limits:** Configure `max_duration_sec`, `max_chars`, `max_sessions`, `enable_pcs`, `default_steps`, and `max_ctx` per model.
- **Built-in Web UI (`/`):** Live Strix Halo GTT/RAM telemetry, one-click Hugging Face downloads with progress bars, hot/cold toggles, eviction & slot controls, and live `braid.toml` persistence.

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

## Licensing

Original Rust server, scheduler, Web UI, and custom HIP kernels in `braid-halo` are licensed under **Apache-2.0**. Downloaded model weights from Hugging Face remain subject to their respective upstream licenses (Meta SAM License, BreezeBlue Research & Non-Commercial License, ACE-Step License, YuE2 License).
