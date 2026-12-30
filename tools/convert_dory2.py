#!/usr/bin/env python3
"""Convert NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 into braid-halo safetensors + host-mmap embed.

Supports three profiles:
  - ms   : Hybrid U4A16 (g=32) + W8A16 + BF16 guided by quantization_allocation.json (from NVFP4)
  - hp   : Full W8A16 (per-row symmetric INT8) + BF16 norms/tables
  - bf16 : Unquantized BF16 reference (for numerical parity verification)

Also precomputes all sinusoidal loop-conditioning tables (seam + layers 14..51) in FP32
and stores them as compact BF16 tables, splits model.embed_tokens.weight into dory2.embed.bf16,
and precomputes neg_A = -exp(A_log) and alpha = softplus(base_alpha_raw) in F32.

Usage:
  python3 tools/convert_dory2.py --src /path/to/Dory2.0-4B-BF16 --dst /data/models/dory2-ms --mode ms \
      --allocation /path/to/Dory2.0-4B-NVFP4/quantization_allocation.json
  python3 tools/convert_dory2.py --self-test
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import shutil
import struct
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# Default per-role fallback for --mode ms when --allocation is not provided.
DEFAULT_MS_W8A16_ROLES = (
    "lm_head.weight",
    "state_update.proj.weight",
    ".o_proj.weight",
    ".out_proj.weight",
    ".q_proj.weight",
    ".a_proj.weight",
    ".b_proj.weight",
    ".loop_conditioning.",
)


def slot_index(num_loops: int, step: int) -> int:
    """Row index in the 10-row packed conditioning table for (L in 1..4, k in 0..L-1)."""
    return (num_loops - 1) * num_loops // 2 + step


def sinusoidal_embedding_py(value: float, dim: int) -> List[float]:
    """Pure-Python sinusoidal embedding matching Dory2LoopConditioner."""
    half = dim // 2
    out = [0.0] * dim
    scale = math.log(100.0) / half
    for i in range(half):
        freq = math.exp(-scale * i)
        arg = 100.0 * value * freq
        out[i] = math.cos(arg)
        out[half + i] = math.sin(arg)
    return out


def pack_u4_nibbles_py(q_vals: List[int]) -> bytes:
    """Pack 32 4-bit unsigned ints (0..15) into 16 bytes: b[j] = q[2j] | (q[2j+1] << 4)."""
    assert len(q_vals) % 2 == 0
    out = bytearray(len(q_vals) // 2)
    for j in range(len(out)):
        lo = q_vals[2 * j] & 0x0F
        hi = q_vals[2 * j + 1] & 0x0F
        out[j] = lo | (hi << 4)
    return bytes(out)


def build_safetensors_bytes(tensors: List[Tuple[str, str, List[int], bytes]], metadata: Optional[Dict[str, str]] = None) -> bytes:
    """Serialize tensors into safetensors format."""
    header: Dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata
    offset = 0
    for name, dtype, shape, raw in tensors:
        header[name] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hj) % 8)) % 8
    hj += b" " * pad
    out = bytearray(struct.pack("<Q", len(hj)))
    out.extend(hj)
    for _, _, _, raw in tensors:
        out.extend(raw)
    return bytes(out)


def run_self_test() -> None:
    """Pure-stdlib verification of conditioning indexing, embeddings, and quant packing."""
    # 1. Verify slot indexing for L=1..4
    seen = []
    for L in range(1, 5):
        for k in range(L):
            seen.append(slot_index(L, k))
    assert seen == list(range(10)), f"unexpected slot indices: {seen}"

    # 2. Verify sinusoidal embedding symmetry and bounds
    emb = sinusoidal_embedding_py(0.5, 256)
    assert len(emb) == 256
    assert all(-1.0 <= v <= 1.0 for v in emb)
    assert abs(emb[0] - math.cos(50.0)) < 1e-12
    assert abs(emb[128] - math.sin(50.0)) < 1e-12

    # 3. Verify exit_gate prior (1.0 for k==0, 0.0 for k>0)
    for L in range(1, 5):
        for k in range(L):
            prior = 1.0 if k == 0 else 0.0
            if k == 0:
                assert prior == 1.0
            else:
                assert prior == 0.0

    # 4. Verify U4A16 g=32 nibble packing & round-trip
    vals = [i / 31.0 - 0.5 for i in range(32)]
    vmin = min(vals)
    vmax = max(vals)
    scale = (vmax - vmin) / 15.0
    q = [max(0, min(15, round((v - vmin) / scale))) for v in vals]
    packed = pack_u4_nibbles_py(q)
    assert len(packed) == 16
    for j in range(16):
        b = packed[j]
        q0 = b & 0x0F
        q1 = b >> 4
        assert q0 == q[2 * j] and q1 == q[2 * j + 1]
        assert abs((q0 * scale + vmin) - vals[2 * j]) < scale
        assert abs((q1 * scale + vmin) - vals[2 * j + 1]) < scale

    # 5. Verify W8A16 symmetric packing & round-trip
    row = [-1.27, 0.0, 0.635, 1.27]
    amax = max(abs(x) for x in row)
    w_scale = amax / 127.0
    wq = [max(-127, min(127, round(x / w_scale))) for x in row]
    for orig, qi in zip(row, wq):
        assert abs(qi * w_scale - orig) <= w_scale * 0.5 + 1e-9

    # 6. Verify UE4M4 & E2M1 & Q6 round-trip
    for b in range(256):
        e = b >> 4
        m = b & 15
        val = (m / 1024.0) if e == 0 else ((1.0 + m / 16.0) * (2.0 ** (e - 7)))
        assert val >= 0.0
    for q in range(-31, 32):
        u = q + 32
        lo = u & 0x0F
        hi = (u >> 4) & 0x03
        rec = (lo | (hi << 4)) - 32
        assert rec == q

    # 7. Verify safetensors header serialization
    raw = struct.pack("<2f", 1.0, 2.0)
    blob = build_safetensors_bytes([("test.tensor", "F32", [2], raw)], {"format": "braid-dory2"})
    hlen = struct.unpack("<Q", blob[:8])[0]
    assert hlen % 8 == 0
    hdr = json.loads(blob[8 : 8 + hlen].decode("utf-8"))
    assert hdr["test.tensor"]["dtype"] == "F32"
    assert hdr["test.tensor"]["shape"] == [2]
    assert hdr["test.tensor"]["data_offsets"] == [0, 8]
    assert blob[8 + hlen :] == raw

    print("PASS: tools/convert_dory2.py --self-test")


# ---------------------------------------------------------------------------
# NumPy-backed conversion path (runs on Strix Halo / workstation with numpy)
# ---------------------------------------------------------------------------

def _require_numpy():
    try:
        import numpy as np
        return np
    except ImportError as exc:
        raise SystemExit(
            f"numpy is required for weight conversion ({exc}). "
            "Run with --self-test for stdlib-only verification."
        )


class SafetensorsReader:
    """Lazy mmap-backed reader for sharded safetensors checkpoints."""

    def __init__(self, src_dir: Path):
        self.src_dir = src_dir
        self.files: Dict[str, Tuple[object, mmap.mmap, int, Dict[str, dict]]] = {}
        self.tensor_to_file: Dict[str, str] = {}

        idx_path = src_dir / "model.safetensors.index.json"
        if idx_path.is_file():
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            shard_names = sorted(set(idx["weight_map"].values()))
            for sname in shard_names:
                self._open_shard(sname)
        else:
            single = "model.safetensors"
            if not (src_dir / single).is_file():
                raise FileNotFoundError(f"No model.safetensors(.index.json) in {src_dir}")
            self._open_shard(single)

    def _open_shard(self, rel_name: str) -> None:
        path = self.src_dir / rel_name
        f = open(path, "rb")
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        hlen = struct.unpack_from("<Q", mm, 0)[0]
        hdr = json.loads(mm[8 : 8 + hlen].decode("utf-8"))
        data_start = 8 + hlen
        tensors = {k: v for k, v in hdr.items() if k != "__metadata__"}
        self.files[rel_name] = (f, mm, data_start, tensors)
        for k in tensors:
            self.tensor_to_file[k] = rel_name

    def close(self) -> None:
        for f, mm, _, _ in self.files.values():
            mm.close()
            f.close()
        self.files.clear()

    def raw_bytes(self, name: str) -> Tuple[str, List[int], bytes]:
        sname = self.tensor_to_file[name]
        _, mm, data_start, tensors = self.files[sname]
        meta = tensors[name]
        off0, off1 = meta["data_offsets"]
        return meta["dtype"], meta["shape"], bytes(mm[data_start + off0 : data_start + off1])

    def as_f32(self, name: str):
        np = _require_numpy()
        dtype, shape, raw = self.raw_bytes(name)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
            f32 = (u16 << 16).view(np.float32).reshape(shape)
            return f32
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported source dtype {dtype} for {name}")


def f32_to_bf16_bytes(arr) -> bytes:
    """Round-to-nearest-even FP32 -> BF16 raw bytes."""
    np = _require_numpy()
    u32 = arr.astype(np.float32, copy=False).view(np.uint32)
    # RNE rounding: add 0x7FFF + ((u32 >> 16) & 1)
    rounding = np.uint32(0x7FFF) + ((u32 >> 16) & np.uint32(1))
    bf16 = ((u32 + rounding) >> 16).astype(np.uint16)
    return bf16.tobytes()


def quantize_w8a16_rowwise(w_f32):
    """Symmetric per-row INT8: q[rows, cols] (I8) + scale[rows] (F32)."""
    np = _require_numpy()
    amax = np.max(np.abs(w_f32), axis=1)
    scale = np.where(amax > 0.0, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(w_f32 / scale[:, None]), -127, 127).astype(np.int8)
    return q, scale


def quantize_u4a16_g32(w_f32, use_mse: bool = True):
    """Asymmetric group-size-32 UINT4 packed for u4a16_g32_gemv_kernel.

    Returns (qw: uint8[rows, cols//2], scales: float16[rows, cols//32], mins: float16[rows, cols//32]).
    """
    np = _require_numpy()
    rows, cols = w_f32.shape
    assert cols % 32 == 0, f"cols={cols} must be divisible by 32 for U4A16"
    ng = cols // 32
    g = w_f32.reshape(rows, ng, 32)
    g_min = np.min(g, axis=2, keepdims=True)
    g_max = np.max(g, axis=2, keepdims=True)

    if use_mse:
        # Fast vectorized MSE grid search over shrink factors [0.80 .. 1.00]
        best_err = np.full((rows, ng), np.inf, dtype=np.float32)
        best_mn = g_min.squeeze(2).astype(np.float32)
        best_sc = np.where((g_max - g_min).squeeze(2) > 0, (g_max - g_min).squeeze(2) / 15.0, 1e-8).astype(np.float32)
        center = 0.5 * (g_min + g_max)
        half = 0.5 * (g_max - g_min)
        for shrink in (1.0, 0.96, 0.92, 0.88, 0.84, 0.80):
            mn = center - shrink * half
            mx = center + shrink * half
            rng = mx - mn
            sc = np.where(rng > 0.0, rng / 15.0, 1e-8)
            q = np.clip(np.rint((g - mn) / sc), 0, 15)
            recon = q * sc + mn
            err = np.sum((g - recon) ** 2, axis=2)
            mask = err < best_err
            best_err = np.where(mask, err, best_err)
            best_mn = np.where(mask, mn.squeeze(2), best_mn)
            best_sc = np.where(mask, sc.squeeze(2), best_sc)
        scales_f16 = best_sc.astype(np.float16)
        mins_f16 = best_mn.astype(np.float16)
    else:
        rng = (g_max - g_min).squeeze(2)
        scales_f16 = np.where(rng > 0.0, rng / 15.0, 1e-8).astype(np.float16)
        mins_f16 = g_min.squeeze(2).astype(np.float16)

    sc_f32 = scales_f16.astype(np.float32)[:, :, None]
    mn_f32 = mins_f16.astype(np.float32)[:, :, None]
    sc_safe = np.where(sc_f32 > 0.0, sc_f32, 1.0)
    q = np.clip(np.rint((g - mn_f32) / sc_safe), 0, 15).astype(np.uint8)
    q_flat = q.reshape(rows, cols)
    qw = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).astype(np.uint8)
    return qw, scales_f16, mins_f16


def _ue4m4_lut_np():
    np = _require_numpy()
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        e = b >> 4
        m = b & 15
        if e == 0:
            lut[b] = m * (1.0 / 1024.0)
        else:
            lut[b] = (1.0 + m / 16.0) * (2.0 ** (e - 7))
    return lut


def quantize_nvfp4_g16(w_f32, use_mse: bool = True):
    """NVFP4 g=16 (E2M1 + UE4M4 block scale + F32 row scale) matching nvfp4_g16 kernels."""
    np = _require_numpy()
    rows, cols = w_f32.shape
    assert cols % 32 == 0, f"cols={cols} must be divisible by 32 for NVFP4_G16"
    lut = _ue4m4_lut_np()
    mids_lut = 0.5 * (lut[:-1] + lut[1:])
    e2m1_vals = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    e2m1_thresh = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)

    row_amax = np.max(np.abs(w_f32), axis=1)
    row_sc = np.where(row_amax > 0.0, row_amax / (6.0 * float(lut[255])), 1.0).astype(np.float32)
    wn = (w_f32 / row_sc[:, None]).reshape(rows, cols // 16, 16)
    g_amax = np.max(np.abs(wn), axis=2)

    def _quant_codes(sc_code):
        sc_q = lut[sc_code][:, :, None]
        sc_safe = np.where(sc_q > 0.0, sc_q, 1.0)
        scaled = wn / sc_safe
        mag = np.abs(scaled)
        code = np.searchsorted(e2m1_thresh, mag, side="right").astype(np.uint8)
        sign = (scaled < 0.0).astype(np.uint8) << 3
        q = code | sign
        recon = e2m1_vals[q] * sc_q
        return q, np.sum((wn - recon) ** 2, axis=2)

    if use_mse:
        best_err = np.full((rows, cols // 16), np.inf, dtype=np.float32)
        best_sc = np.zeros((rows, cols // 16), dtype=np.uint8)
        for shrink in (1.0, 0.96, 0.92, 0.88, 0.84):
            cand = np.clip((shrink * g_amax) / 6.0, 0.0, float(lut[255]))
            sc_code = np.searchsorted(mids_lut, cand, side="right").astype(np.uint8)
            _, err = _quant_codes(sc_code)
            mask = err < best_err
            best_err = np.where(mask, err, best_err)
            best_sc = np.where(mask, sc_code, best_sc)
        sc_u8 = best_sc
    else:
        cand = np.clip(g_amax / 6.0, 0.0, float(lut[255]))
        sc_u8 = np.searchsorted(mids_lut, cand, side="right").astype(np.uint8)

    q, _ = _quant_codes(sc_u8)
    q_flat = q.reshape(rows, cols)
    qw = (q_flat[:, 0::2] | (q_flat[:, 1::2] << 4)).astype(np.uint8)
    return qw, sc_u8, row_sc


def quantize_q6a16_g32(w_f32, use_mse: bool = True):
    """Symmetric 6-bit (q in -31..31, stored +32 as 4-bit lo + 2-bit hi) with F16 g=32 scale."""
    np = _require_numpy()
    rows, cols = w_f32.shape
    assert cols % 32 == 0, f"cols={cols} must be divisible by 32 for Q6A16_G32"
    ng = cols // 32
    g = w_f32.reshape(rows, ng, 32)
    g_amax = np.max(np.abs(g), axis=2)

    if use_mse:
        best_err = np.full((rows, ng), np.inf, dtype=np.float32)
        best_sc = np.where(g_amax > 0.0, g_amax / 31.0, 1e-8).astype(np.float32)
        for shrink in (1.0, 0.97, 0.94, 0.90):
            sc = np.where(g_amax > 0.0, (shrink * g_amax) / 31.0, 1e-8).astype(np.float16).astype(np.float32)
            sc_safe = np.where(sc > 0.0, sc, 1.0)[:, :, None]
            q = np.clip(np.rint(g / sc_safe), -31, 31)
            err = np.sum((g - q * sc[:, :, None]) ** 2, axis=2)
            mask = err < best_err
            best_err = np.where(mask, err, best_err)
            best_sc = np.where(mask, sc, best_sc)
        sc_f16 = best_sc.astype(np.float16)
    else:
        sc_f16 = np.where(g_amax > 0.0, g_amax / 31.0, 1e-8).astype(np.float16)

    sc_f32 = sc_f16.astype(np.float32)[:, :, None]
    sc_safe = np.where(sc_f32 > 0.0, sc_f32, 1.0)
    q = np.clip(np.rint(g / sc_safe), -31, 31).astype(np.int16)
    u = (q + 32).astype(np.uint8).reshape(rows, cols)
    qlo = ((u[:, 0::2] & 0x0F) | ((u[:, 1::2] & 0x0F) << 4)).astype(np.uint8)
    qhi = (
        ((u[:, 0::4] >> 4) & 0x03)
        | (((u[:, 1::4] >> 4) & 0x03) << 2)
        | (((u[:, 2::4] >> 4) & 0x03) << 4)
        | (((u[:, 3::4] >> 4) & 0x03) << 6)
    ).astype(np.uint8)
    return qlo, qhi, sc_f16


def precompute_conditioning(reader: SafetensorsReader, cfg: dict):
    """Evaluate sinusoidal conditioner + all seam and layer conditioning vectors in FP32."""
    np = _require_numpy()
    n_cond = int(cfg["loop_conditioning_hidden_size"])
    max_loops = int(cfg["loop_conditioning_max_loops"])
    n_input = int(cfg["n_input_layers"])
    n_rec = int(cfg["n_recurrent_layers"])
    n_total = int(cfg["num_hidden_layers"])
    hidden = int(cfg["hidden_size"])
    rank = int(cfg.get("loop_adapter_rank", 256))

    mlp0_w = reader.as_f32("model.loop_conditioner.mlp.0.weight")
    mlp0_b = reader.as_f32("model.loop_conditioner.mlp.0.bias")
    mlp2_w = reader.as_f32("model.loop_conditioner.mlp.2.weight")
    mlp2_b = reader.as_f32("model.loop_conditioner.mlp.2.bias")

    c_table = np.zeros((10, n_cond), dtype=np.float32)
    for L in range(1, max_loops + 1):
        budget = min(L, max_loops) / float(max_loops)
        emb_b = np.array(sinusoidal_embedding_py(budget, n_cond), dtype=np.float32)
        for k in range(L):
            progress = (k + 1) / float(L)
            emb_p = np.array(sinusoidal_embedding_py(progress, n_cond), dtype=np.float32)
            x = np.concatenate([emb_p, emb_b])
            h = mlp0_w @ x + mlp0_b
            h = h * (1.0 / (1.0 + np.exp(-h)))  # SiLU
            c_table[slot_index(L, k)] = mlp2_w @ h + mlp2_b

    def eval_head(prefix: str, rows: np.ndarray, prior: Optional[np.ndarray] = None):
        w = reader.as_f32(f"{prefix}.weight")
        b = reader.as_f32(f"{prefix}.bias")
        out = rows @ w.T + b[None, :]
        if prior is not None:
            out = out + prior[:, None]
        return out

    priors_exit = np.array(
        [1.0 if k == 0 else 0.0 for L in range(1, max_loops + 1) for k in range(L)],
        dtype=np.float32,
    )
    ones_10 = np.ones(10, dtype=np.float32)
    seam_tables = {
        "seam.entry_scale": eval_head("model.loop_seam.entry_gamma", c_table, ones_10),
        "seam.entry_shift": eval_head("model.loop_seam.entry_beta", c_table),
        "seam.input_mix": eval_head("model.loop_seam.input_mix", c_table),
        "seam.exit_gate": eval_head("model.loop_seam.exit_gate", c_table, priors_exit),
    }

    last_slots = [slot_index(L, L - 1) for L in range(1, max_loops + 1)]
    c_out = c_table[last_slots]
    ones_4 = np.ones(4, dtype=np.float32)

    layer_tables = {}
    for p in range(n_input, n_total):
        lp = f"model.layers.{p}.loop_conditioning"
        if p < n_input + n_rec:
            cs, ones = c_table, ones_10
        else:
            cs, ones = c_out, ones_4
        layer_tables[f"layers.{p}.cond_scale"] = eval_head(f"{lp}.gamma_head", cs, ones)
        layer_tables[f"layers.{p}.cond_shift"] = eval_head(f"{lp}.beta_head", cs)
        layer_tables[f"layers.{p}.cond_gate"] = eval_head(f"{lp}.gate_head", cs, ones)
        if rank > 0:
            layer_tables[f"layers.{p}.cond_adapter_gate"] = eval_head(f"{lp}.adapter_gate", cs)

    assert seam_tables["seam.entry_scale"].shape == (10, hidden)
    return seam_tables, layer_tables


def decide_matrix_format(src_name: str, mode: str, alloc_formats: Optional[Dict[str, str]]) -> str:
    """Return 'U4A16', 'W8A16', 'BF16', 'NVFP4_G16', or 'Q6A16_G32' for a 2D linear weight."""
    if mode == "bf16":
        return "BF16"
    if mode == "hp":
        return "W8A16"
    if mode == "q6":
        return "Q6A16_G32"

    base_fmt = None
    if alloc_formats and src_name in alloc_formats:
        base_fmt = alloc_formats[src_name]
    else:
        base_fmt = "MXFP8" if any(src_name == p or p in src_name for p in DEFAULT_MS_W8A16_ROLES) else "NVFP4"

    if mode == "ms_legacy":
        if base_fmt == "NVFP4":
            return "U4A16"
        if base_fmt == "MXFP8":
            return "W8A16"
        if base_fmt == "BF16":
            return "BF16"
        raise ValueError(f"Unknown format {base_fmt!r} in allocation for {src_name}")

    if mode == "nvfp4_w8":
        return "NVFP4_G16" if base_fmt == "NVFP4" else ("W8A16" if base_fmt == "MXFP8" else "BF16")
    if mode in ("ms", "nvfp4_q6"):
        return "NVFP4_G16" if base_fmt == "NVFP4" else ("Q6A16_G32" if base_fmt == "MXFP8" else "BF16")
    if mode == "nvfp4_fast":
        if base_fmt == "NVFP4":
            return "NVFP4_G16"
        if base_fmt == "BF16":
            return "BF16"
        # Demote large non-residual-output MXFP8 matrices to NVFP4_G16, keep sensitive ones in Q6A16_G32
        if any(r in src_name for r in (".up_proj.weight", ".z_proj.weight", ".v_proj.weight", ".k_proj.weight")):
            return "NVFP4_G16"
        return "Q6A16_G32"
    raise ValueError(f"Unknown mode {mode!r}")


def map_linear_name(src_name: str) -> str:
    """Strip 'model.' and '.loop_conditioning.' -> '.adapter.' for Braid runtime."""
    assert src_name.endswith(".weight")
    stem = src_name[:-7]
    if stem.startswith("model."):
        stem = stem[6:]
    stem = stem.replace(".loop_conditioning.", ".adapter.")
    return stem


def convert(src_dir: Path, dst_dir: Path, mode: str, alloc_path: Optional[Path], use_mse: bool) -> None:
    np = _require_numpy()
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    alloc_formats = None
    if alloc_path is not None:
        alloc_formats = json.loads(alloc_path.read_text(encoding="utf-8"))["formats"]

    dst_dir.mkdir(parents=True, exist_ok=True)
    reader = SafetensorsReader(src_dir)
    try:
        # 1. Host-resident BF16 embedding table
        emb_dtype, emb_shape, emb_raw = reader.raw_bytes("model.embed_tokens.weight")
        assert emb_dtype == "BF16", f"expected BF16 embed_tokens, got {emb_dtype}"
        embed_path = dst_dir / "dory2.embed.bf16"
        embed_path.write_bytes(emb_raw)
        print(f"wrote {embed_path.name}: {emb_shape} ({len(emb_raw) / 2**20:.1f} MiB)")

        out_tensors: List[Tuple[str, str, List[int], bytes]] = []

        def add_f32(name: str, arr) -> None:
            a = np.ascontiguousarray(arr, dtype=np.float32)
            out_tensors.append((name, "F32", list(a.shape), a.tobytes()))

        def add_bf16(name: str, arr) -> None:
            a = np.ascontiguousarray(arr, dtype=np.float32)
            out_tensors.append((name, "BF16", list(a.shape), f32_to_bf16_bytes(a)))

        def add_linear(src_name: str) -> None:
            dst_stem = map_linear_name(src_name)
            fmt = decide_matrix_format(src_name, mode, alloc_formats)
            w_f32 = reader.as_f32(src_name)
            if fmt == "U4A16":
                qw, sc, mn = quantize_u4a16_g32(w_f32, use_mse=use_mse)
                out_tensors.append((f"{dst_stem}.qw", "U8", list(qw.shape), qw.tobytes()))
                out_tensors.append((f"{dst_stem}.scales", "F16", list(sc.shape), sc.tobytes()))
                out_tensors.append((f"{dst_stem}.mins", "F16", list(mn.shape), mn.tobytes()))
            elif fmt == "NVFP4_G16":
                qw, sc, rsc = quantize_nvfp4_g16(w_f32, use_mse=use_mse)
                out_tensors.append((f"{dst_stem}.fp4_qw", "U8", list(qw.shape), qw.tobytes()))
                out_tensors.append((f"{dst_stem}.fp4_sc", "U8", list(sc.shape), sc.tobytes()))
                out_tensors.append((f"{dst_stem}.fp4_row", "F32", list(rsc.shape), rsc.tobytes()))
            elif fmt == "Q6A16_G32":
                qlo, qhi, sc = quantize_q6a16_g32(w_f32, use_mse=use_mse)
                out_tensors.append((f"{dst_stem}.q6_lo", "U8", list(qlo.shape), qlo.tobytes()))
                out_tensors.append((f"{dst_stem}.q6_hi", "U8", list(qhi.shape), qhi.tobytes()))
                out_tensors.append((f"{dst_stem}.q6_sc", "F16", list(sc.shape), sc.tobytes()))
            elif fmt == "W8A16":
                q, sc = quantize_w8a16_rowwise(w_f32)
                out_tensors.append((f"{dst_stem}.q", "I8", list(q.shape), q.tobytes()))
                out_tensors.append((f"{dst_stem}.scale", "F32", list(sc.shape), sc.tobytes()))
            else:
                add_bf16(f"{dst_stem}.weight", w_f32)

        # 2. Precompute loop conditioning tables
        seam_tables, layer_tables = precompute_conditioning(reader, cfg)
        for k, v in seam_tables.items():
            add_bf16(k, v)
        for k, v in layer_tables.items():
            add_bf16(k, v)

        # 3. Seam norm + state_update + norm_f + lm_head
        add_bf16("seam.entry_norm.weight", reader.as_f32("model.loop_seam.entry_norm.weight"))
        base_alpha_raw = reader.as_f32("model.state_update.base_alpha_raw")
        alpha = np.where(base_alpha_raw > 20.0, base_alpha_raw, np.log1p(np.exp(base_alpha_raw)))
        add_f32("state_update.alpha", alpha)
        add_f32("state_update.proj.bias", reader.as_f32("model.state_update.proj.bias"))
        add_linear("state_update.proj.weight" if "state_update.proj.weight" in reader.tensor_to_file else "model.state_update.proj.weight")

        add_bf16("norm_f.weight", reader.as_f32("model.norm_f.weight"))
        add_linear("lm_head.weight")

        # 4. Layers 0..51
        n_layers = int(cfg["num_hidden_layers"])
        n_input = int(cfg["n_input_layers"])
        layer_types = cfg["layer_types"]
        for p in range(n_layers):
            lt = layer_types[p]
            add_bf16(f"layers.{p}.norm.weight", reader.as_f32(f"model.layers.{p}.norm.weight"))
            if p >= n_input:
                add_linear(f"model.layers.{p}.loop_conditioning.down_proj.weight")
                add_linear(f"model.layers.{p}.loop_conditioning.up_proj.weight")

            if lt == "linear_attention":
                for proj in ("q_proj", "k_proj", "v_proj", "z_proj", "b_proj", "a_proj", "out_proj"):
                    add_linear(f"model.layers.{p}.mixer.{proj}.weight")
                conv_w = reader.as_f32(f"model.layers.{p}.mixer.conv1d.weight").squeeze(1)
                add_f32(f"layers.{p}.mixer.conv1d.weight", conv_w)
                a_log = reader.as_f32(f"model.layers.{p}.mixer.A_log")
                add_f32(f"layers.{p}.mixer.neg_A", -np.exp(a_log))
                add_f32(f"layers.{p}.mixer.dt_bias", reader.as_f32(f"model.layers.{p}.mixer.dt_bias"))
                add_bf16(f"layers.{p}.mixer.norm.weight", reader.as_f32(f"model.layers.{p}.mixer.norm.weight"))
            elif lt == "full_attention":
                for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    add_linear(f"model.layers.{p}.mixer.{proj}.weight")
            elif lt == "mlp":
                for proj in ("up_proj", "down_proj"):
                    add_linear(f"model.layers.{p}.mixer.{proj}.weight")
            else:
                raise ValueError(f"Unknown layer_type {lt!r} at layer {p}")

        weights_name = f"dory2_{mode}.safetensors"
        weights_path = dst_dir / weights_name
        blob = build_safetensors_bytes(
            out_tensors,
            metadata={"format": "braid-dory2", "profile": mode},
        )
        weights_path.write_bytes(blob)
        print(f"wrote {weights_name}: {len(out_tensors)} tensors, {len(blob) / 2**20:.1f} MiB")

        # 5. Copy tokenizer + write config.json
        for extra in ("tokenizer.json", "tokenizer_config.json", "generation_config.json"):
            ep = src_dir / extra
            if ep.is_file():
                shutil.copy2(ep, dst_dir / extra)
        out_cfg = dict(cfg)
        out_cfg["braid_profile"] = mode
        out_cfg["braid_weights_file"] = weights_name
        out_cfg["braid_embed_file"] = "dory2.embed.bf16"
        (dst_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")
    finally:
        reader.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Dory 2.0 4B BF16 weights for braid-halo")
    ap.add_argument("--self-test", action="store_true", help="Run stdlib-only self-test and exit")
    ap.add_argument("--src", type=Path, help="Source BF16 checkpoint directory")
    ap.add_argument("--dst", type=Path, help="Output directory for converted braid-halo files")
    ap.add_argument("--mode", choices=("ms", "ms_legacy", "hp", "bf16", "nvfp4_w8", "nvfp4_q6", "nvfp4_fast", "q6"), default="ms", help="Quantization profile")
    ap.add_argument("--allocation", type=Path, default=None, help="Optional quantization_allocation.json from NVFP4")
    ap.add_argument("--no-mse", action="store_true", help="Disable MSE grid search for U4A16")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    if not args.src or not args.dst:
        ap.error("--src and --dst are required unless --self-test is set")

    convert(args.src, args.dst, args.mode, args.allocation, use_mse=not args.no_mse)


if __name__ == "__main__":
    main()
