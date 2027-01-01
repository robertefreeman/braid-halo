# NVIDIA Dory 2.0 4B (`dory2`) — Custom Kernels & Runtime Guide

The `dory2` engine in `braid-halo` (`kernels/dory2/` → `libhalo_dory2.a`, Rust integration in `src/engines/dory2/` and `src/routes/dory2.rs`) is a standalone **HIP + Rust** inference engine for **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16`** on AMD **Strix Halo** (`gfx1151`).

---

## Architecture Overview

Dory 2.0 4B is a 52-layer looped hybrid language model (`hidden_size = 3072`, `intermediate_size = 12288`, `vocab_size = 131072`, `rms_norm_eps = 1e-5`, up to 256K context):
- **Input Block (`layers 0..13`):** 14 unconditioned layers run once per token.
- **Recurrent Block (`layers 14..37`):** 24 conditioned layers looped `L = 1..4` times per request, joined by gated loop seams (`seam.entry_*`, `seam.exit_gate`, `state_update`).
- **Output Block (`layers 38..51`):** 14 conditioned layers evaluated at the final loop budget `L`.
- **Hybrid Mixers:**
  - **23 Gated DeltaProduct (GDP) layers (`M`):** `HV = 96`, `V = 32`, `H = 8`, `K = 64`, `M = 3` Householder updates per token, causal `conv1d` (`k = 4`, `conv_dim = 11264`), `norm_before_gate = false` grouped RMSNorm (`group_size = 384`).
  - **6 NoPE Full-Attention GQA layers (`*`):** `24` Q heads / `8` KV heads (`3:1`), `head_dim = 128`, no positional encodings (`scale = 1/sqrt(128)`). Supports `last_loop` (6 KV caches) and `per_loop` (15 KV caches).
  - **23 Squared-ReLU MLPs (`-`):** `up_proj` → `relu(x)^2` → `down_proj`.

---

## Quantization Strategy (NVFP4-Guided Near-Lossless `NVFP4_G16 + Q6A16_G32`)

`gfx1151` (RDNA 3.5) has no hardware FP4/FP8 WMMA, and single-request decode is LPDDR5X-8000 bandwidth-bound. [`tools/convert_dory2.py`](../../tools/convert_dory2.py) uses **`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`'s `quantization_allocation.json`** as a per-matrix sensitivity map:
- **Max-Speed (`ms`, default = `nvfp4_q6`):** `NVFP4` matrices → **`NVFP4_G16`** (E2M1 + UE4M4 `g=16` + F32 row scale, `4.50 bpw`), `MXFP8` matrices → **`Q6A16_G32`** (`6.50 bpw`), `BF16` matrices → **`BF16`**. Halves KL divergence vs. `ms_legacy` while fitting in `2.2 GiB + 768 MiB`.
- **Legacy Max-Speed (`ms_legacy`):** `NVFP4` matrices → MSE-calibrated **`U4A16 g=32`**, `MXFP8` matrices → **`W8A16`**.
- **Near-Lossless 6-Bit (`q6`):** All quantized matrices → **`Q6A16_G32`**.
- **High-Precision (`hp`):** All linear matrices → **`W8A16`**.
- **Reference (`bf16`):** Unquantized **`BF16`** for numerical parity verification.
- **Offline Conditioning & Host-Mmap Embeddings:** All 10 `(L, k)` loop-conditioning tables and `neg_A`/`alpha` are precomputed in FP32 at conversion time, and `embed_tokens` (`~768 MiB`) is split into `dory2.embed.bf16` and host-mmapped to save GPU GTT.

---

## Converting Weights on Strix Halo

```bash
# 1. Download source BF16 weights + NVFP4 allocation map
huggingface-cli download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --local-dir /data/src/dory2-bf16
huggingface-cli download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 quantization_allocation.json --local-dir /data/src/dory2-nvfp4

# 2. Convert to Braid Max-Speed (Near-Lossless NVFP4_G16 + Q6A16_G32)
python3 tools/convert_dory2.py \
  --src /data/src/dory2-bf16 \
  --dst /data/models/dory2-ms \
  --mode ms \
  --allocation /data/src/dory2-nvfp4/quantization_allocation.json

# 3. Optional: Legacy ms (U4A16+W8A16), Q6A16, High-Precision (W8A16), and BF16 parity reference
python3 tools/convert_dory2.py --src /data/src/dory2-bf16 --dst /data/models/dory2-ms-legacy --mode ms_legacy --allocation /data/src/dory2-nvfp4/quantization_allocation.json
python3 tools/convert_dory2.py --src /data/src/dory2-bf16 --dst /data/models/dory2-q6 --mode q6
python3 tools/convert_dory2.py --src /data/src/dory2-bf16 --dst /data/models/dory2-hp --mode hp
python3 tools/convert_dory2.py --src /data/src/dory2-bf16 --dst /data/models/dory2-bf16 --mode bf16
```

---

## Building & Testing on Strix Halo

```bash
# Build HIP static library and standalone test binary
make -C kernels/dory2 all

# Run standalone kernel test (1..4 loops)
./kernels/dory2/test_dory2 \
  --weights /data/models/dory2-ms/dory2_ms.safetensors \
  --embed /data/models/dory2-ms/dory2.embed.bf16 \
  --loops 2 --kv-mode last_loop --tokens "1,10,1234" --gen 32

# Build full braid-halo server / container
docker compose build
```

---

## OpenAI-Compatible API Usage & Runtime Features

- **Elastic Loop Depth (`loops`):** `1..4` per request (default `2`).
- **Tool calling:** `tools` work with and without `stream`. Streamed calls arrive whole in `delta.tool_calls` with `finish_reason: "tool_calls"`; string arguments are passed through exactly as the model wrote them.
- **Abliterated variant (`dory2-abliterated`):** the same engine with refusals removed, as a second model that is off by default. Enable it in the web page, then send `"model": "dory2-abliterated"`; any other `model` value uses standard `dory2`. Weights: `robrary/dory2-abliterated-nvfp4-q6-halo` (`ms`) and `robrary/dory2-abliterated-w8a16-halo` (`hp`), converted from `javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16-abliterated`. Keep it behind authentication.
- **Self-Speculative Hybrid Decoding (`speculative`):** Set `"speculative": true` (default when `temperature == 0.0`). On each step, **Prompt/N-gram Lookup Drafting (PLD)** scans the trailing context (`n = 4, 3, 2`) on CPU and verifies up to `K=3` matched tokens in one `verify_graphs[L][M]` pass (works at `L=1..4` with zero slowdown on misses). On PLD misses, `L >= 3` falls back to `loop_draft` (`L=1` draft → `L` verify) while `L <= 2` uses 4-byte-D2H `decode_greedy`.
- **Host LRU Hybrid Prefix Cache:** Automatically caches up to `4` full KV + GDP + Conv1D prefix states on host RAM across requests/turns and restores matching prefixes in `O(1)` GPU upload.
- **Persistent `hipBLASLt` Tune Cache:** Set `DORY2_TUNE_CACHE=/data/dory2_tune.bin` to persist top-8 prefill GEMM algorithm selections across restarts.
- **Telemetry in `usage`:** Responses include `cached_tokens`, `spec_drafted`, and `spec_accepted`.

```bash
# Chat Completions with elastic loop depth (1..4), speculative loop_draft, and streaming SSE
curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "dory2",
    "messages": [{"role": "user", "content": "Solve: 3x + 7 = 22"}],
    "loops": 4,
    "temperature": 0,
    "speculative": true,
    "enable_thinking": true,
    "stream": true
  }'

# Raw Completions
curl http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "dory2", "prompt": "The capital of France is", "loops": 1, "max_tokens": 32}'
```

---

## Benchmarks & Numerical Parity (`gfx1151` — AMD Strix Halo)

Measured on `AMD Ryzen AI MAX+ 395 / Radeon 8060S` (`gfx1151`, ROCm `10.2.0`), `FROM scratch` Docker image, `last_loop` KV cache.

### Multi-Prompt Quality Gate (`eval_dory2.py`: 12 sequences, 247 target tokens vs. `bf16`)

| Profile | Loops (`L`) | Mean KL | P95 KL | Max KL | Top-1 Match | Top-5 Overlap | BF16 PPL | Cand PPL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ms` (`nvfp4_q6`)** | `1 / 2 / 4` | **`0.01847 / 0.01685 / 0.01733`** | `0.096 / 0.080 / 0.100` | `0.480 / 0.279 / 0.249` | **`97.17% / 96.36% / 95.95%`** | `90.45% / 90.20% / 90.04%` | `7.15 / 7.14 / 7.23` | `7.05 / 7.04 / 7.07` |
| **`ms_legacy`** (`U4A16+W8A16`) | `1 / 2 / 4` | `0.03651 / 0.03457 / 0.03497` | `0.159 / 0.145 / 0.140` | `1.517 / 0.659 / 0.996` | `93.52% / 94.33% / 93.12%` | — | `7.14 / 7.13 / 7.25` | — |

### Footprint, Cold Load & Decode Throughput (vs. `llama.cpp` `gfx1151` ROCm Baseline)

| Engine / Profile | Disk (Weights + Embed) | Cold Load | `L=1` Decode | `L=2` Decode | `L=3` Decode | `L=4` Decode |
|---|---:|---:|---:|---:|---:|---:|
| **`braid-halo` `ms` (`nvfp4_q6`)** | **`2.2 GiB + 768 MiB`** | **`604 ms`** | **`81.9 tok/s`** | **`57.5–59.1 tok/s`** | **`44.3–45.4 tok/s`** | **`36.1–36.9 tok/s`** |
| **`braid-halo` `ms_legacy`** (`U4A16+W8A16`) | `2.6 GiB + 768 MiB` | `647 ms` | `67.13 tok/s` | `47.68 tok/s` | `36.66 tok/s` | `29.76 tok/s` |
| **`braid-halo` `hp`** (`W8A16`) | `3.4 GiB + 768 MiB` | `743 ms` | `50.31 tok/s` | `35.56 tok/s` | `27.33 tok/s` | `22.34 tok/s` |
| **`braid-halo` `bf16`** (Unquantized) | `6.8 GiB + 768 MiB` | `1169 ms` | `27.16 tok/s` | `19.24 tok/s` | `14.86 tok/s` | `12.10 tok/s` |
| `llama.cpp` `Q4_K_M` (`nemotron-academia`) | — | — | `49.6 tok/s` | `34.2 tok/s` | — | `20.8 tok/s` |

### Speculative PLD + `loop_draft`, Batched Prefill & Prefix Cache (`ms` = `nvfp4_q6`)

- **Prompt/N-gram Lookup Speculative Decoding (PLD, 4 real prompts):**
  - **`L=2`:** **`62.3–92.1 tok/s`** (**`1.06×–1.56×`**, `match=100%` greedy parity), `0%` miss overhead.
  - **`L=4`:** **`41.6–73.8 tok/s`** (**`1.13×–2.00×`**, `match=100%` greedy parity).
- **Self-Speculative `loop_draft` (`K=3` on 4 real prompts):**
  - **`L=3`:** **`45.7–60.7 tok/s`** (**`1.01×–1.34×`**).
  - **`L=4`:** **`48.8–55.1 tok/s`** (**`1.32×–1.49×`**, `match=64/64` on all 4 prompts).
- **Small-M Verify Passes (`M=1..4` with `v_dot2_f32_bf16` + fused GEMV):** `L=2` `17.28 / 18.53 / 19.59 / 22.28 ms/pass`; `L=4` `27.37 / 29.74 / 31.54 / 35.37 ms/pass`.
- **Batched Prefill (WMMA FA-2 + 4-way split-K GDP + `DORY2_TUNE_CACHE`):** `2048` tokens at `L=1` in **`668.65 ms`** (**`3,062.88 tok/s`** warmed; `793.67 ms` cold), `512` tokens at `L=1 / L=4` in **`387.28 / 690.25 ms`** (`1,322 / 742 tok/s`).
- **Host LRU Hybrid Prefix Cache (`1600` tok prefix + `64` tok suffix):** **`4.55×`** (`L=1`: `564.4 → 124.0 ms`) and **`4.67×`** (`L=4`: `1291.3 → 276.5 ms`) TTFT speedup with **`max_diff = 0.000e+00`** and exact argmax parity.

