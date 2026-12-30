# braid-halo Benchmarks (`gfx1151` — AMD Strix Halo)

Hardware: **AMD Ryzen AI MAX+ 395 / Radeon 8060S** (`gfx1151`, ROCm `10.2.0`), with 60.5 GiB of OS-visible unified RAM, a 48 GiB GTT window and no swap. Braid runs in a **`63.2 MB` `FROM scratch`** container with an LLVM-free `mini-comgr` (`121 KB`), stubbed `librocroller`, and zero Python, PyTorch, or MIOpen.

Timing tables compare the original external runtime with `braid-halo` on the same GPU. Lower times are better. **Unmeasured** means no matching result was recorded. Warm runs exclude model loading. Load state is unspecified unless noted.
---

## 1. Unified Footprint & Residency Telemetry

| Operating Mode | Live GPU GTT | Container CPU RAM | Cold-Load Latency (NVMe) | Notes |
|---|---:|---:|---:|---|
| **Idle (all models Cold / evicted)** | **`454 MiB`** | `~180 MiB` | — | Auto-evicted after `default_evict_after_sec` |
| **All 4 Models Hot simultaneously (`ms`)** | **`18.92 GiB`** | **`618 MiB`** | `0 ms` (resident) | `sam31` + `breeze2` + `ace` + `yue2` all loaded, zero eviction |
| **Original four-container baseline** | `19.43 GiB` | `~870 MiB` | — | 4 separate ROCm contexts, 4 ports, no shared GPU scheduler |
| **Docker Image Size** | **`63.2 MB`** | — | — | `FROM scratch` + LLVM-free `mini-comgr` (`121 KB`, pre-baked `gfx1151` blit ELF) + stubbed `librocroller` + native `--healthcheck` |

---

## 2. Meta SAM 3.1 (`sam31` — Vision PVS + Open-Vocab PCS)

Baseline: eager **`rocm/pytorch:2.15.0`** (`facebookresearch/sam3`) on the same `gfx1151` host.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| Image encode (1008 × 1008, dual FPN) | 341–370 ms | **224 ms** |
| Click decode (kernel only) | 5.9–6.3 ms | **2.19 ms** |
| Full-resolution click (HTTP mean) | Unmeasured | **3.9 ms** |
| 2K/4K region refinement (HTTP) | 427–434 ms | **278 ms** |
| Text segmentation (5 masks, cached text) | 50.4–53.2 ms | **47.3 ms** |

The ViT trunk took 198 ms of the 224 ms encode. A 4K guided-filter run took 10.9 ms, and a 43-item 4K “tree” detection took 108.5 ms. Kernel-only times exclude HTTP overhead.

The stock model uses 3.50 GB of weights in a 26.7 GB image and requires `MIOPEN_DEBUG_CONV_WINOGRAD=0` on this GPU. Braid uses 1.01 GB of weights (272 MB for PVS only), occupies 2.06 GiB of GPU GTT and does not use MIOpen.

**Quality vs. FP16 PyTorch (HTTP/WebSocket E2E across 1800p, 2K, and 4K images):**
- **`0.989`** PVS Mask IoU · **`0.993`** ROI Refine IoU · **`0.987`** PCS Text IoU · **`1.000`** WebSocket vs. REST parity.

---

## 3. Breeze-TTS-2 (`breeze2` — Speech & Voice Design)

Baseline: **`audiocpp` Q8_0** (`ggml/HIP`, 2 containers: adapter + engine) on the same `gfx1151` host.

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

**Quality vs. Upstream BF16/FP32 PyTorch Golden:**
- `hp` (`W8A16`): Backbone `cos = 0.99998` (exact argmax), Depth Decoder **`15/15` exact codebook match** (`mean_cos = 0.99991`), Vocoder **`54.3 dB` SNR**.
- `ms` (Hybrid `U4A16`): Backbone `cos = 0.9996` (exact argmax), Hybrid Depth Decoder (`W8A16` attention + MSE-calibrated `U4A16 g=32` MLP) eliminates long-form high-frequency drift over 60 s audio, Vocoder **`54.3 dB` SNR**.

---

## 4. ACE Music V1 Flash (`ace` — Text-to-Music)

### Warm generation time

The original baseline is `audiocpp` Q8_0 (`ggml/HIP`). Each Max-Speed (`ms`) result is one warm request, from submission to WAV retrieval, with the model already loaded. The 30 s instrumental took 17.88 s on a cold start including model loading.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s instrumental | 74.11 s | **13.80 s** |
| 60 s vocal | 172.28 s | **26.74 s** |
| 180 s vocal | 526.81 s | **78.30 s** |

The [ACE pipeline](models/ace.md) used U4A16 weights, one fixed seed per track and nine solver intervals (ten evaluations) per diffusion window. The three tracks used one, three and nine windows, respectively. The published baseline does not specify load state.

### High-Precision (`hp`, W8A16)

These are the latest recorded High-Precision (`hp`) timings. They were not remeasured for the Max-Speed release.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s instrumental | 74.11 s | **21.40 s** |
| 60 s vocal | 172.28 s | **42.94 s** |
| 180 s vocal | 526.81 s | **124.72 s** |

### Audio and numerical checks

- All three warm release WAVs matched the benchmark outputs byte for byte. The 24-request audio check produced 48 kHz stereo PCM16 at the requested lengths. Against the reference decoder, the minimum WAV SNR was 79.27 dB, the largest change was four PCM16 counts and no new clipping positions appeared.
- Against the upstream BF16/FP32 PyTorch reference, `hp` had a top-64 LM logit cosine of 0.999659 (exact argmax) and a 768-frame DiT latent cosine of 0.999956 (40.57 dB SNR). The decoder reference test measured 56.32 dB SNR.
- The separate `ms` DiT quality check used eight intervals (nine evaluations), not the timing configuration above. It measured a latent cosine of 0.9978 and 23.4 dB SNR. Live `ms` GPU GTT was 7.93 GiB.

---

## 5. YuE2-3B (`yue2` — Vocal & Instrumental Music)

### Default HTTP generation (ABC on)

The API generates a chord-annotated ABC score by default (`generate_score: true`). The longest measured vocal ended naturally at 138 s. There is no full 180 s result with planning on.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s vocal | Unmeasured | **13.44 s** |
| 60 s vocal | Unmeasured | **29.82 s** |
| 138 s vocal | Unmeasured | **65.32 s** |
| 180 s vocal | Unmeasured | Unmeasured |

### Warm pipeline (ABC off)

With `generate_score: false`, YuE2 skips the score. The warm pipeline benchmark used an 80-token prefix and fixed lengths of 750, 1,500 and 4,500 frames. These are not default HTTP response times.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s vocal | 48.08 s (cold) | **6.48 s** |
| 60 s vocal | 32.05 s (warm) | **13.22 s** |
| 180 s vocal | Unmeasured | **54.57 s** |

The original `audiocpp` Q8_0 runs used a cold start for 30 s and a warm start for 60 s. Their planning settings were not recorded, so the times are for context, not a controlled speed comparison.

Both tests used Max-Speed (`ms`, U4A16). In the HTTP tests, planning accounted for 6.39 s of the 30 s vocal and 14.03 s of the 60 s vocal. The 138 s vocal reached `MUSIC_END` at 3,448 music tokens. In the fixed-length tests, the first two tracks used one chunk each, and the longest used two. See the [YuE2 implementation](models/yue2.md).

### High-Precision (`hp`, W8A16)

These are the latest recorded High-Precision (`hp`) timings. They were not remeasured for the Max-Speed release. The published `hp` measurements do not specify ABC mode or load state.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| 30 s vocal | 48.08 s (cold) | **13.92 s** |
| 60 s vocal | 32.05 s (warm) | **32.92 s** |
| 180 s vocal | Unmeasured | Unmeasured |

### Memory and numerical checks

- Resident GPU GTT: 5.86 GiB for `ms`. The `audiocpp` baseline used 19.9 GiB.
- Top-64 AR logit cosine: 0.999987 for `hp`, 0.999658 for `ms`, both with exact argmax.
- NAR against the 32-step reference: 34.66 dB SNR (0.99983 cosine) for `hp` with 16 midpoint steps, and 25.10 dB (0.99847 cosine) for `ms` with eight AB3 intervals and nine evaluations. The Oobleck VAE measured 52.76 dB SNR against FP32 (0.027 real-time factor).

---

## 6. DITTO Talking-Head (`ditto` — Audio-Driven Avatar Video)

Baseline: source-built **`0xShug0/audio.cpp` HIP** (`ggml`, `-DENGINE_HIP_STRIX_HALO_OPTIMIZATIONS=ON -DGPU_TARGETS=gfx1151`) on the same `gfx1151` host (`mona-lisa.jpg` `768×1162` + `driving-speech.wav` `15.7547 s`, 394 frames @ `25 FPS`, 50 DDIM steps, lossless FP16). Prebuilt `audiocpp` Vulkan fails on `IM2COL_3D` and CPU crashes on `AMX`.

| Workload / Metric | `audio.cpp` HIP (`ggml`) | Current `braid-halo` (`ditto`) | Improvement |
|---|---:|---:|---:|
| End-to-end session wall (394 frames) | 355.76 s (`RTF 22.58`) | **16.96 s (`RTF 1.076`)** | **20.98× faster** |
| Pipeline wall (motion + render + composite) | 355.44 s (`1.11 FPS`) | **16.41 s (`24.01 FPS`)** | **21.66× faster** |
| Neural render (`512×512` LivePortrait) | 882.4 ms/frame (`1.13 FPS`) | **38.18 ms/frame (`26.19 FPS`)** | **23.1× faster** |
| Motion (`HuBERT + 6× LMDM 50-step`) | 7.77 s (`518 ms/window`) | **1.31–1.41 s (`134 ms/window`, overlapped)** | **5.5–5.9× faster** |
| Renderer GPU compute scratch | 6,199.5 MiB | **126.0 MiB** (GTT-first, `+2.68 MiB` VRAM delta) | **49.2× smaller** |

**Lossless Parity vs. `audio.cpp` HIP Golden:**
- Component tests: HuBERT `cos = 0.999949–0.999953`, LMDM `cos = 0.999991`, LivePortrait render `cos = 0.999993` (`PSNR 56.83–57.13 dB` F32, `58.91 dB` U8).
- End-to-end composited frames `{0, 50, 100, 200, 300, 393}`: **`cos = 0.999959–0.999966`**, **`PSNR = 51.04–51.79 dB`** (`max_px_diff = 13–15`). See [`docs/models/ditto.md`](models/ditto.md).

---

## 7. NVIDIA Dory 2.0 4B (`dory2` — Looped Hybrid LLM)

Measured on `gfx1151` (`last_loop` KV cache, `128` generated tokens for decode, `2048` prompt tokens for peak prefill).

| Engine / Profile | Disk (Weights + Embed) | Cold Load | `L=1` Decode | `L=2` Decode | `L=4` Decode | `2048`-tok Prefill (`L=1`) |
|---|---:|---:|---:|---:|---:|---:|
| **`braid-halo` `ms`** (`nvfp4_q6`: `NVFP4_G16 + Q6A16_G32`) | **`2.2 GiB + 768 MiB`** | **`604 ms`** | **`81.9 tok/s`** | **`57.5–59.1 tok/s`** (`92.1` PLD) | **`36.1–36.9 tok/s`** (`55.1` spec / `73.8` PLD) | **`3,062.9 tok/s`** (`668.7 ms`) |
| **`braid-halo` `ms_legacy`** (`U4A16 + W8A16`) | `2.6 GiB + 768 MiB` | `647 ms` | `67.13 tok/s` | `47.68 tok/s` | `29.76 tok/s` | `2267.1 tok/s` |
| **`braid-halo` `hp`** (`W8A16`) | `3.4 GiB + 768 MiB` | `743 ms` | `50.31 tok/s` | `35.56 tok/s` | `22.34 tok/s` | `2271.4 tok/s` |
| **`braid-halo` `bf16`** (Unquantized reference) | `6.8 GiB + 768 MiB` | `1169 ms` | `27.16 tok/s` | `19.24 tok/s` | `12.10 tok/s` | `2517.9 tok/s` |
| `llama.cpp` `Q4_K_M` (`nemotron-academia`, `gfx1151`) | — | — | `49.6 tok/s` | `34.2 tok/s` | `20.8 tok/s` | — |

**Multi-Prompt Quality Gate (`eval_dory2.py`, 12 seq / 247 tok, `L=1/2/4`):** `ms` (`nvfp4_q6`) Mean KL `0.01847 / 0.01685 / 0.01733`, Top-1 match `97.17% / 96.36% / 95.95%`, PPL `7.05 / 7.04 / 7.07` (vs. BF16 `7.15 / 7.14 / 7.23`); PLD `L=2` `62.3–92.1 tok/s` (`1.06×–1.56×`), `loop_draft` `L=4` `48.8–55.1 tok/s` (`1.32×–1.49×`); Prefix Cache `4.55×–4.67×` TTFT speedup (`max_diff = 0.000e+00`). See [`docs/models/dory2.md`](models/dory2.md).
