# Stable Audio 3 Small-SFX

Braid runs text-to-sound-effects on the Strix Halo GPU using the native HIP T5Gemma encoder, diffusion transformer and SAME-S decoder. The kernels use the existing HIP and hipBLASLt runtime. No model weights are embedded in the Docker image.

## Local weights

Use locally provisioned weights in accordance with the Stability AI Community License and Gemma terms. Mount the model directory read-only into the container. The required files are `sfx_dit_f16.safetensors`, `sfx_te_f16.safetensors`, `sfx_te_f16.safetensors.embed.f16`, `sfx_same_dec_f16.safetensors`, `sfx_cond_f32.safetensors`, and `sfx_tok.bin`. The `tools/convert_sa3_*.py` scripts convert compatible GGUF files into this layout; the F16 embedding sidecar stays in host memory. No remote weights repository is required for a local deployment.

```toml
[models.sfx]
enabled = true
profile = "ms"
residency = "cold"
local_dir = "/pre/sfx"

[models.sfx.limits]
max_duration_sec = 20.0
max_chars = 2000
default_steps = 8
```

Both catalog profiles currently select the same F16 weight set. A writable data volume allows Braid to reuse the small matmul tuning cache after model eviction or a restart. Unseen shapes may still incur first-request tuning.

## API

Submit `POST /v1/audio/sound-effects` with `prompt`, `duration_seconds` (up to 20 by default), and optional unsigned 32-bit `seed`. Use the server's bearer token if configured. The `202` response contains `id`, `status`, `status_url`, and `audio_url`. Poll `status_url`; fetch `audio_url` after `succeeded` for 44.1 kHz stereo PCM16 WAV. Job status reports `stable-audio-3-small-sfx` as the model. Fetching audio before success or trying to cancel a running or finished job returns `409`. A full queue returns `429` with `Retry-After: 1`.

Download results promptly: finished SFX and music jobs share a one-hour retention window, a 200-job limit, and a 1 GiB audio budget. The oldest finished jobs are pruned first. Job records are in memory and do not survive restart. SFX queues ahead of music but cannot interrupt a render already running.
