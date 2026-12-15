# braid-halo Benchmarks (`gfx1151` — AMD Strix Halo)

Hardware: **AMD Ryzen AI MAX+ 395 / Radeon 8060S** (`gfx1151`, ROCm `10.2.0`), with 60.5 GiB of OS-visible unified RAM, a 48 GiB GTT window and no swap. Braid runs in a **`63.2 MB` `FROM scratch`** container with an LLVM-free `mini-comgr` (`121 KB`), stubbed `librocroller`, and zero Python, PyTorch, or MIOpen.

---

## 1. Unified Footprint & Residency Telemetry

| Operating Mode | Live GPU GTT | Container CPU RAM | Cold-Load Latency (NVMe) | Notes |
|---|---:|---:|---:|---|
| **Idle (all models Cold / evicted)** | **`454 MiB`** | `~180 MiB` | — | Auto-evicted after `default_evict_after_sec` |
| **All 4 Models Hot simultaneously (`ms`)** | **`18.92 GiB`** | **`618 MiB`** | `0 ms` (resident) | `sam31` + `breeze2` + `ace` + `yue2` all loaded, zero eviction |
| **Previous 4 Separate Containers** | `19.43 GiB` | `~870 MiB` | — | 4 separate ROCm contexts, 4 ports, no shared GPU scheduler |
| **Docker Image Size** | **`63.2 MB`** | — | — | `FROM scratch` + LLVM-free `mini-comgr` (`121 KB` vs `162 MB`, pre-baked `gfx1151` blit ELF) + stubbed `librocroller` + native `--healthcheck` |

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

### Warm generation time

The optimized `ms` build generated a three-minute vocal in **78.30 s**. In a separate matched test, the [direct decoder and paired prompt prefill](models/ace.md) reduced median time to WAV by **12.31–12.96%**. Most of the saving came from the decoder.

| Build | 30 s instrumental | 60 s vocal | 180 s vocal |
|---|---:|---:|---:|
| Previous `ms` (`f2d75cfa`) | 16.11 s | 30.89 s | 89.32 s |
| Direct decoder only | 14.34 s | 27.52 s | 79.54 s |
| Direct decoder + paired prefill | 14.02 s | 27.09 s | 78.28 s |
| Time saved vs. previous `ms` | 12.96% | 12.31% | 12.36% |
| **Release build, no instrumentation** | **13.80 s** | **26.74 s** | **78.30 s** |

**Matched test.** Each of the first three builds ran twice, in forward and reverse order. Each run used a fresh server, one warm-up and the same three requests, one at a time. Times are medians from submission through WAV retrieval, including identical diagnostic instrumentation. Percentages use unrounded medians. Each track used one fixed seed, the same `U4A16` weights and nine solver intervals per diffusion window (ten evaluations including the initial midpoint). The test used 1, 3 and 9 windows respectively.

**Release check.** The last row shows one warm request per track, not another median. The 30 s track took 17.88 s on its first cold run with model loading. A separate run primed the same worker before timing that track. All three warm WAVs matched the optimized benchmark output byte for byte.

**Audio checks.** Across all 24 requests including warm-ups, the server returned 48 kHz stereo PCM16 WAVs of the requested length. The prefill changes preserved the decoder-only WAVs exactly. Relative to the previous decoder, the optimized path changed some samples: the lowest WAV SNR was 79.27 dB, the largest change was four PCM16 counts, and there were no new clipping positions.

### Historical 8-bit and 4-bit results

The earlier `audiocpp` Q8_0 (`ggml/HIP`), `hp` and `ms` results below used the same GPU. Their speedups refer only to that comparison, not to the release check above.

| Prompt | `audiocpp` Q8_0 (baseline) | `ace` `hp` (`W8A16`, 16 NFE) | **`ace` `ms` (`U4A16`, 9 NFE)** | `ms` vs. `audiocpp` | `ace` `ms` LM Speed |
|---|---:|---:|---:|---:|---:|
| `inst_30s` (30 s instrumental) | `74.11 s` (`2.47×` RTF) | `21.40 s` (`0.71×` RTF) | **`15.42 s`** (`0.51×` RTF) | **`4.81×`** | `124.0 tok/s` |
| `vocal_60s` (60 s vocal) | `172.28 s` (`2.87×` RTF) | `42.94 s` (`0.72×` RTF) | **`30.91 s`** (`0.52×` RTF) | **`5.57×`** | `122.6 tok/s` |
| `vocal_180s` (180 s vocal) | `526.81 s` (`2.93×` RTF) | `124.72 s` (`0.69×` RTF) | **`88.72 s`** (`0.49×` RTF) | **`5.94×`** | `116.0 tok/s` |

**Historical quality vs. the upstream BF16/FP32 PyTorch reference:**
- `hp`: LM prefill top-64 logit `cos = 0.999659` (exact argmax), DiT 768-frame latent `cos = 0.999956` (`40.57 dB` SNR), Audio Decoder **`56.32 dB` SNR**.
- `ms`: DiT 9-NFE AB3 solver achieves `0.9978` latent cosine (`23.4 dB` SNR), Audio Decoder **`56.32 dB` SNR**, Live GPU GTT **`7.93 GiB`**.

---

## 5. YuE2-3B (`yue2` — Vocal & Instrumental Music)

### Matched Warm Kernel & Pipeline Benchmarks (`yue2-ms`, `gfx1151`)

Measured warm on `library` (`gfx1151`, ROCm 10.2.0, `pref_len = 80`, no ABC planning) comparing the original `16-NFE` Midpoint + batched `hipBLASLt` attention baseline against the optimized engine (**2Q-per-KV Split-K GQA + fused AR decode epilogues + single-chunk AR KV reuse + 9-NFE AB3 solver + fused BF16 WMMA FlashAttention-2**):

| Track | Previous `yue2-ms` (16 NFE Midpoint) | **Optimized `yue2-ms` (9 NFE AB3 + WMMA FA-2)** | Speedup | Optimized AR Speed | Optimized NAR Time |
|---|---:|---:|---:|---:|---:|
| **30 s** (`750` frames, 1 chunk) | `8.31 s` (`0.277×` RTF) | **`6.48 s`** (`0.216×` RTF) | **`1.28×` (`-22.0%`)** | `163.1 tok/s` | `1.02 s` *(down from `2.67 s`)* |
| **60 s** (`1500` frames, 1 chunk) | `19.56 s` (`0.326×` RTF) | **`13.22 s`** (`0.220×` RTF) | **`1.48×` (`-32.4%`)** | `157.0 tok/s` | `2.21 s` *(down from `7.20 s`)* |
| **180 s** (`4500` frames, 2 chunks) | `99.03 s` (`0.550×` RTF) | **`54.57 s`** (`0.303×` RTF) | **`1.81×` (`-44.9%`)** | **`136.9 tok/s`** *(was `91.8`)* | **`17.38 s`** *(down from `45.62 s`)* |

**Live E2E HTTP Verification (`braid-halo:yue2-fast-v1`, with ABC symbolic planning enabled by default):**
- 30 s vocal (`915` ABC plan tokens + `750` music tokens): `13.44 s` total (`6.39 s` plan, `5.23 s` AR @ `143.5 tok/s`, `1.12 s` NAR, `0.70 s` VAE).
- 60 s vocal (`1981` ABC plan tokens + `1500` music tokens): `29.82 s` total (`14.03 s` plan, `11.68 s` AR @ `128.4 tok/s`, `2.68 s` NAR, `1.42 s` VAE).
- 138 s vocal (`1981` ABC plan tokens + `3448` music tokens, natural `MUSIC_END`): `65.32 s` total (`0.474×` RTF; `28.96 s` AR @ `119.1 tok/s`, `19.03 s` NAR, `3.31 s` VAE).

### Historical `audiocpp` Q8_0 Comparison (`gfx1151`)

| Prompt | `audiocpp` Q8_0 (baseline) | `yue2` `hp` (`W8A16`, 16 steps) | `yue2` `ms` (initial) | **`yue2` `ms` (AB3 + FA-2)** |
|---|---:|---:|---:|---:|
| `yue2_vocal_30s` (30 s vocal) | `48.08 s` *(cold, `1.60×`)* | `13.92 s` (`0.46×` RTF) | `8.77 s` (`0.29×` RTF) | **`6.48 s`** (`0.22×` RTF, **`7.42×`** vs cold baseline) |
| `yue2_vocal_60s` (60 s vocal) | `32.05 s` *(warm, `0.53×`)* | `32.92 s` (`0.55×` RTF) | `20.41 s` (`0.34×` RTF) | **`13.22 s`** (`0.22×` RTF, **`2.42×`** warm) |
| `yue2_vocal_180s` (180 s vocal) | — | — | `99.56 s` (`0.55×` RTF) | **`54.57 s`** (`0.30×` RTF) |

**Memory & Quality:**
- **GPU Footprint:** **`5.86 GiB`** resident GTT (peak reduced by `~220 MiB` after removing materialized NAR attention score/prob buffers) vs. **`19.9 GiB`** GTT on `audiocpp` (**`>2.8×` smaller**).
- **Parity:** `hp` AR top-64 logit `cos = 0.999987` (exact argmax), `ms` AR `cos = 0.999658` (exact argmax); NAR `16-step` Midpoint **`34.66 dB`** SNR (`0.99983` cos) / **`8-interval` AB3 (`9 NFE`, `ms`) `25.10 dB` SNR (`0.99847` cos)** — **+1.15 dB higher SNR** than the previous `8-step` Midpoint (`16 NFE`, `23.95 dB` SNR); Oobleck 1D VAE **`52.76 dB` SNR** (`0.027×` RTF).
