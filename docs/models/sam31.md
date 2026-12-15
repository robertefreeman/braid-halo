# SAM 3.1 (`sam31`) — Custom Kernels & Runtime Optimizations

The `sam31` engine in `braid-halo` (`kernels/sam31/` → `libhalo_sam.a`, Rust integration in `src/engines/sam31/` and `src/routes/sam31.rs`) is a standalone **HIP + Rust** engine built specifically for Meta's **SAM 3.1** (`facebook/sam3.1`) on AMD **Strix Halo** (`gfx1151`, Radeon 8060S) with **zero Python, PyTorch, Triton, or MIOpen** at runtime.

---

## Architecture Overview

```text
  2K / 4K Image ──► GPU Antialiased Resize (1008×1008)
                         │
                         ▼
               ViT-H/14 Trunk (32 blocks, ConvRot W4A4, HIP Graph)
                         │
            ┌────────────┴────────────┐
            ▼                         ▼
     PVS FPN Neck (FP16)       PCS FPN Neck (FP16)
     [288, 144, 72] cached     [288, 144, 72] cached
            │                         │
            ▼                         ▼
     PVS Mask Decoder (FP16)   CLIP Text (HIP Graph, cached)
     Clicks / Boxes            + DETR Decoder + Pixel Decoder (FP16)
            │                         │
            └────────────┬────────────┘
                         ▼
      GPU BBox Crop + Cached 4K Guided Filter ──► Rust Crop RLE (u64) / PNG
```

The heavy 32-layer ViT-H/14 image encoder runs **once** per session in compressed **W4A4 ConvRot**, precision-sensitive FPN necks and task heads stay in **FP16 HIP**, and 4K mask cropping, edge-aware filtering, and RLE encoding run on the GPU/Rust hot path.

---

## Why Strix Halo (`gfx1151`) Needs Custom Kernels

- **INT4 WMMA peak is 2× FP16 peak:** RDNA 3.5 wave32 `v_wmma_i32_16x16x16_iu4` reaches **118.8 TOPS** vs. **59.4 TFLOPS** FP16 peak, while cutting LPDDR5X-8000 unified memory traffic in half.
- **Eliminating stock PyTorch / MIOpen bottlenecks:** Eager ROCm PyTorch (`2.15.0`) hits ~17 TFLOPS (~29% of peak) on the ViT trunk (`341–370 ms` with dual FPNs), requires `MIOPEN_DEBUG_CONV_WINOGRAD=0` to avoid MIOpen dispatch crashes on `288×288` FPN convs, and leaves 4K preprocessing/upsampling/RLE on Python + CPU.

---

## The 6 Optimization Pillars

### 1. Per-Group ConvRot W4A4 Quantization (`g=64`)
- Applies a normalized Sylvester Walsh-Hadamard Transform (`W_rot = W @ H_64`) across every `in_features` group of 64, followed by MSE-calibrated signed INT4 quantization (`[-8, 7]`, packed 2 nibbles/byte) with `float16` per-group scales across all 128 linear layers in the 32 ViT blocks.
- Aligning the Hadamard block and scale factor to `g=64` (2 elements per lane in a wave32 warp) prevents channel outliers from degrading masks (`0.989`–`0.993` Mask IoU vs. FP16 PyTorch; `g=128` regressed to `0.848`).
- **Precision boundaries:** PatchEmbed, both FPN necks, PVS prompt/mask decoder, and PCS CLIP + DETR + pixel decoder stay in `FP16`.
- **Footprint:** Weights drop from `3.50 GB` to **`1.01 GB`** (`272 MB` PVS-only), live GPU GTT **`2.06 GiB`**.

### 2. Custom `gfx1151` Wave32 `iu4` WMMA GEMM (`kernels/sam31/w4a4_iu4_gemm.hip`)
- Startup weight swizzling (`swizzle_w4_weights_kernel`) packs `[N, K/2]` into tile-friendly `[N/16, K/64, 16, 32]`.
- `w4a4_convrot_gemm_kernel` issues `__builtin_amdgcn_wmma_i32_16x16x16_iu4_w32` with double-buffered VGPR prefetching, padded LDS (`LDS_ROW_BYTES=40`, zero bank conflicts), `GROUP_M = 8` MALL/L2 swizzling, and per-shape tile dispatch (`128×128` for QKV/FC1, `64×64` for Proj/FC2), hitting **45–53 TOPS**.

### 3. Register-Level Fused Epilogues & Pre-RoPE FlashAttention (`rope_flash_attn.hip`)
- **Fused FC1:** `halo_w4a4_convrot_gemm_gelu_wht64_q4` keeps `[5184, 4736]` MLP intermediates in registers—computing `bias + GELU + 64-pt Walsh-Hadamard (__shfl_xor) + dynamic INT4` and writing packed INT4 directly for FC2, eliminating a ~`49 MB` FP16 round-trip per block (`1.428 ms`, `cos_sim = 0.99999997`).
- **Pre-RoPE FlashAttention + Fused WHT64:** `halo_apply_rope_qk_inplace_f16` rotates Q/K once up front so the WMMA attention loop loads K/V via `uint4` (`128-bit`) transactions and uses base-2 `exp2f()` (`v_exp_f32`), then fuses `WHT64 + INT4` straight from attention output registers (`7.093 ms` global attention).

### 4. MIOpen-Free FPN Necks & Separable Box-RPB (`vision_ops.hip`, `head_ops.hip`, `pcs_engine.hip`)
- Dual FPN uses `hipBLASLt` GEMMs and direct-write 3D `im2col` grids (~25.8 ms).
- Three-way `halo_mha_f16` dispatches WMMA FlashAttention-2 for long sequences, Split-K cooperative reduction for short queries (`Sq <= 32`), and scalar fallback otherwise.
- DETR cross-attention computes separable `rpb_y + rpb_x` relative positional biases on the fly (`halo_mha_f16_sep_rpb`), deleting a `33.3 MB` FP32 bias materialization (`47.30 ms` for 5-mask PCS decode).

### 5. HIP Graph Capture (`vit_engine.hip`, `pcs_engine.hip`)
- After 1 eager warmup pass, both the 32-layer ViT trunk (`198.28 ms`) and 24-layer CLIP text encoder (`11.03 ms`) execute via captured `hipGraphExec_t` on a private `hipStreamNonBlocking` stream.

### 6. 4K GPU Crop Post-Processing, Cached Guided Filter & Rust Lock-Splitting (`rle.rs`, `session.rs`)
- `find_bbox_288_kernel` computes each mask's bounding box on device so bilinear upsampling, guided filtering, thresholding, and D2H copy operate only on the padded object crop instead of full 4K arrays.
- `HaloGfCache` caches full-image luma (`I`), box-mean (`mI`), and variance (`varI`) once per session (`7.19 ms` full-4K guided filter).
- `encode_rle_crop` encodes 8 pixels (`u64`) at a time in Rust (`target-cpu=znver5`) **after** releasing the GPU mutex (3.93 ms for a 4K single-point multimask).

---

## Summary Results (`gfx1151`)

The baseline is stock ROCm PyTorch. Braid runs the Max-Speed (`ms`) profile.

| Workload | Original baseline | Current `braid-halo` |
|---|---:|---:|
| Image encode (1008 × 1008, dual FPN) | 341–370 ms | **224 ms** |
| Click decode (kernel only) | 5.9–6.3 ms | **2.19 ms** |
| Full-resolution click (HTTP mean) | Unmeasured | **3.9 ms** |
| 2K/4K region refinement (HTTP) | 427–434 ms | **278 ms** |
| Text segmentation (5 masks, cached text) | 50.4–53.2 ms | **47.3 ms** |

Against FP16 PyTorch, mask IoU was 0.989 for PVS, 0.993 for ROI refinement and 0.987 for PCS. See [benchmark conditions](../BENCHMARKS.md) for memory and API measurements.
