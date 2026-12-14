# braid-halo Benchmarks (`gfx1151` — AMD Strix Halo)

All measurements were recorded on **AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`, ROCm `10.2.0`)** (`60.5 GiB` OS-visible unified RAM, `48.0 GiB` GTT window, zero swap) running inside the `braid-halo:gfx1151` container (`FROM rocm102-min:gfx1151`, zero PyTorch / MIOpen at runtime).

---

## 1. Unified Footprint & Residency Telemetry

| Operating Mode | Live GPU GTT | Container CPU RAM | Cold-Load Latency (NVMe) | Notes |
|---|---:|---:|---:|---|
| **Idle (all models Cold / evicted)** | **`454 MiB`** | `~180 MiB` | — | Auto-evicted after `default_evict_after_sec` |
| **All 4 Models Hot simultaneously (`ms`)** | **`18.92 GiB`** | **`618 MiB`** | `0 ms` (resident) | `sam31` + `breeze2` + `ace` + `yue2` all loaded, zero eviction |
| **Previous 4 Separate Containers** | `19.43 GiB` | `~870 MiB` | — | 4 separate ROCm contexts, 4 ports, no shared GPU scheduler |
| **Docker Image Size** | `~1.02 GB` | — | — | Zero model weights baked in; weights stream from Hugging Face |

---

## 2. Meta SAM 3.1 (`sam31` — Vision PVS + Open-Vocab PCS)

Baseline: eager **`rocm/pytorch:2.15.0`** (`facebookresearch/sam3`) on the same `gfx1151` host.

| Benchmark | Stock ROCm PyTorch | `braid-halo` (`sam31`, `ms`) | Notes |
|---|---:|---:|---|
| Image encode (ViT-H/14 + Dual FPN, `1008×1008`) | `341 – 370 ms` | **`224 ms`** | **`1.5× – 1.7×` faster** (`198 ms` trunk alone) |
| Interactive click decode (kernel) | `5.9 – 6.3 ms` | **`2.19 ms`** | **`2.7×` faster** (`3.9 ms` mean full-res HTTP, `10.9 ms` 4K GF) |
| 2K/4K two-stage ROI refine | `427 – 434 ms` | **`278 ms`** | Full HTTP round-trip |
| PCS DETR + seg (`5` masks, cached text) | `50.4 – 53.2 ms` | **`47.3 ms`** | 43-item 4K `"tree"` detect: `108.5 ms` |
| Runtime weights / Live GTT | `3.50 GB` (`26.7 GB` image) | **`1.01 GB`** / **`2.06 GiB` GTT** | `272 MB` for PVS-only (`enable_pcs = false`) |
| `gfx1151` stability | Needs `MIOPEN_DEBUG_CONV_WINOGRAD=0` | Works out of the box | Zero MIOpen |

**Quality vs. FP16 PyTorch (HTTP/WebSocket E2E across 1800p, 2K, and 4K images):**
- **`0.989`** PVS Mask IoU · **`0.993`** ROI Refine IoU · **`0.987`** PCS Text IoU · **`1.000`** WebSocket vs. REST parity.

---

## 3. Breeze-TTS-2 (`breeze2` — Speech & Voice Design)

Baseline: **`audiocpp` Q8_0** (`ggml/HIP`, 2 containers: adapter + engine) on the same `gfx1151` host.

| Prompt | `audiocpp` Q8_0 (baseline) | `breeze2` `hp` (`W8A16`) | **`breeze2` `ms` (Hybrid `U4A16`)** | Gain vs. `audiocpp` |
|---|---:|---:|---:|---:|
| Short saved voice (`Robert`, ~6 s) | `4.93 s` (`1.07×`, RTF `0.934`) | `3.98 s` (`1.47×`, RTF `0.682`) | **`3.58 s`** (**`1.92×`**, RTF `0.520`) | **`1.79×`** |
| Voice design CFG (`breeze-design`, ~10 s) | `9.47 s` (`1.20×`, RTF `0.834`) | `6.74 s` (`1.66×`, RTF `0.602`) | **`4.34 s`** (**`2.04×`**, RTF `0.489`) | **`1.70×`** |
| Long saved voice (`Robert`, ~58 s) | `51.30 s` (`1.14×`, RTF `0.877`) | `32.07 s` (`1.57×`, RTF `0.636`) | **`27.11 s`** (**`2.08×`**, RTF `0.481`) | **`1.82×`** |
| **HTTP PCM Streaming TTFA** | *(not supported)* | `407 ms` | **`324 – 338 ms`** | Native `24 kHz s16le` |
| **Live GPU GTT** | `4.19 GiB` | `4.26 GiB` | **`3.58 GiB`** | **`-620 MiB` GTT** |

**Quality vs. Upstream BF16/FP32 PyTorch Golden:**
- `hp` (`W8A16`): Backbone `cos = 0.99998` (exact argmax), Depth Decoder **`15/15` exact codebook match** (`mean_cos = 0.99991`), Vocoder **`54.3 dB` SNR**.
- `ms` (Hybrid `U4A16`): Backbone `cos = 0.9996` (exact argmax), Hybrid Depth Decoder (`W8A16` attention + MSE-calibrated `U4A16 g=32` MLP) eliminates long-form high-frequency drift over 60 s audio, Vocoder **`54.3 dB` SNR**.

---

## 4. ACE Music V1 Flash (`ace` — Text-to-Music)

Baseline: **`audiocpp` Q8_0** (`ggml/HIP`) on the same `gfx1151` host.

| Prompt | `audiocpp` Q8_0 (baseline) | `ace` `hp` (`W8A16`, 16 NFE) | **`ace` `ms` (`U4A16`, 9 NFE)** | `ms` vs. `audiocpp` | `ace` `ms` LM Speed |
|---|---:|---:|---:|---:|---:|
| `inst_30s` (30 s instrumental) | `74.11 s` (`2.47×` RTF) | `21.40 s` (`0.71×` RTF) | **`15.42 s`** (`0.51×` RTF) | **`4.81×`** | `124.0 tok/s` |
| `vocal_60s` (60 s vocal) | `172.28 s` (`2.87×` RTF) | `42.94 s` (`0.72×` RTF) | **`30.91 s`** (`0.52×` RTF) | **`5.57×`** | `122.6 tok/s` |
| `vocal_180s` (180 s vocal) | `526.81 s` (`2.93×` RTF) | `124.72 s` (`0.69×` RTF) | **`88.72 s`** (`0.49×` RTF) | **`5.94×`** | `116.0 tok/s` |

**Quality vs. Upstream BF16/FP32 PyTorch Golden:**
- `hp`: LM prefill top-64 logit `cos = 0.999659` (exact argmax), DiT 768-frame latent `cos = 0.999956` (`40.57 dB` SNR), Audio Decoder **`56.32 dB` SNR**.
- `ms`: DiT 9-NFE AB3 solver achieves `0.9978` latent cosine (`23.4 dB` SNR), Audio Decoder **`56.32 dB` SNR**, Live GPU GTT **`7.93 GiB`**.

---

## 5. YuE2-3B (`yue2` — Vocal & Instrumental Music)

Baseline: **`audiocpp` Q8_0** (`ggml/HIP`) on the same `gfx1151` host.

| Prompt | `audiocpp` Q8_0 (baseline) | `yue2` `hp` (`W8A16`, 16 steps) | **`yue2` `ms` (`U4A16`, 8 steps)** | `ms` vs. `audiocpp` | `yue2` `ms` AR Speed |
|---|---:|---:|---:|---:|---:|
| `yue2_vocal_30s` (30 s vocal) | `48.08 s` *(cold, `1.60×`)* | `13.92 s` (`0.46×` RTF) | **`8.77 s`** (`0.29×` RTF) | **`5.48×`** | `152.5 tok/s` |
| `yue2_vocal_60s` (60 s vocal) | `32.05 s` *(warm, `0.53×`)* | `32.92 s` (`0.55×` RTF) | **`20.41 s`** (`0.34×` RTF) | **`1.57×` warm** | `135.1 tok/s` |
| `yue2_vocal_180s` (180 s vocal) | — | — | **`99.56 s`** (`0.55×` RTF) | — | `91.0 tok/s` |

**Memory & Quality:**
- **GPU Footprint:** **`5.86 GiB`** resident GTT (`~7.2 GiB` peak) vs. **`19.9 GiB`** GTT on `audiocpp` (**`2.8×` smaller**).
- **Parity:** `hp` AR top-64 logit `cos = 0.999987` (exact argmax), `ms` AR `cos = 0.99966` (exact argmax); NAR `16-step` **`34.66 dB`** SNR (`0.99983` cos) / `8-step` **`23.95 dB`** SNR (`0.99808` cos); Oobleck 1D VAE **`52.76 dB` SNR** (`0.027×` RTF).
