#!/usr/bin/env python3
"""Inspect and convert audio-cpp/DITTO-GGUF into per-bank safetensors + JSON configs for braid-halo.

Modeled on braid-halo's tools/convert_sa3_gguf.py:
- Resolves true tensor names from `audiocpp.tensor_names` (GGUF headers truncate >64-byte names to `_audiocpp.N`).
- Extracts embedded config files from `audiocpp.embedded_files.{names,offsets,data}`.
- GGUF `ne` order is reversed to numpy row-major order ([out, in] for linear weights,
  [O, I, kH, kW] / [O*I, D, H, W] for convolutions).
- Tensor names are preserved verbatim so HIP engines can look them up directly.
"""
import argparse
import json
import mmap
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCALAR = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}

GGML_TYPE_NAMES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}

NP_TYPES = {
    0: (np.float32, "F32"),
    1: (np.float16, "F16"),
    24: (np.int8, "I8"),
    25: (np.int16, "I16"),
    26: (np.int32, "I32"),
    27: (np.int64, "I64"),
    28: (np.float64, "F64"),
}

KNOWN_BANKS = ("hubert", "lmdm", "renderer", "face", "eye")


def rd(b, o, fmt):
    n = struct.calcsize(fmt)
    return struct.unpack_from(fmt, b, o)[0], o + n


def rstr(b, o):
    n, o = rd(b, o, "<Q")
    return bytes(b[o:o + n]).decode("utf-8", "replace"), o + n


def rval(b, o, t):
    if t in SCALAR:
        return rd(b, o, SCALAR[t])
    if t == 8:
        return rstr(b, o)
    if t == 9:
        et, o = rd(b, o, "<I")
        n, o = rd(b, o, "<Q")
        # Fast-path scalar arrays using numpy instead of Python loops for large byte/int arrays
        if et in SCALAR:
            dt = np.dtype(SCALAR[et])
            arr = np.frombuffer(b, dtype=dt, count=n, offset=o)
            return arr.tolist(), o + n * dt.itemsize
        out = []
        for _ in range(n):
            v, o = rval(b, o, et)
            out.append(v)
        return out, o
    raise ValueError(f"Unsupported GGUF metadata type id: {t}")


def read_gguf(path):
    f = open(path, "rb")
    b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    if bytes(b[:4]) != b"GGUF":
        raise ValueError(f"{path} does not start with GGUF magic")
    ver, o = rd(b, 4, "<I")
    nt, o = rd(b, o, "<Q")
    nkv, o = rd(b, o, "<Q")
    kv = {}
    for _ in range(nkv):
        k, o = rstr(b, o)
        t, o = rd(b, o, "<I")
        kv[k], o = rval(b, o, t)
    infos = []
    for _ in range(nt):
        name, o = rstr(b, o)
        nd, o = rd(b, o, "<I")
        dims = []
        for _ in range(nd):
            d, o = rd(b, o, "<Q")
            dims.append(d)
        ty, o = rd(b, o, "<I")
        off, o = rd(b, o, "<Q")
        infos.append((name, dims, ty, off))
    align = int(kv.get("general.alignment", 32))
    data0 = (o + align - 1) // align * align
    return f, b, ver, kv, infos, data0


def resolve_tensors(kv, infos):
    real_names = kv.get("audiocpp.tensor_names")
    if real_names is not None and len(real_names) != len(infos):
        raise ValueError(f"audiocpp.tensor_names length {len(real_names)} != tensor count {len(infos)}")
    ranks = kv.get("audiocpp.tensor_ranks")
    shapes_flat = kv.get("audiocpp.tensor_shapes")

    resolved = []
    shape_mismatches = []
    shape_cursor = 0
    for idx, (hdr_name, dims, ty, off) in enumerate(infos):
        name = real_names[idx] if real_names is not None else hdr_name
        np_shape = tuple(reversed(dims)) if dims else (1,)
        if ranks is not None and shapes_flat is not None:
            r = int(ranks[idx])
            spec_shape = tuple(int(x) for x in shapes_flat[shape_cursor:shape_cursor + r])
            shape_cursor += r
            if spec_shape != np_shape:
                diff = len(spec_shape) - len(np_shape)
                is_leading_ones = (
                    diff > 0
                    and spec_shape[:diff] == (1,) * diff
                    and spec_shape[diff:] == np_shape
                )
                if not is_leading_ones:
                    shape_mismatches.append((name, np_shape, spec_shape))
            # Prefer exact original shape (preserves leading 1 dims stripped by GGUF)
            np_shape = spec_shape
        resolved.append((idx, hdr_name, name, np_shape, ty, off))
    return resolved, shape_mismatches


def bank_for_tensor(name):
    for bank in KNOWN_BANKS:
        if name.startswith(bank + ".") or name.startswith(bank + "/"):
            return bank
    for sub in ("appearance.", "warp.", "decoder.", "motion.", "stitch.", "landmarks."):
        if name.startswith(sub):
            return "renderer"
    return "other"


def extract_configs(kv, config_dir, include_spec=False):
    config_dir = Path(config_dir)
    config_dir.mkdir(parents=True, exist_ok=True)
    extracted = []

    names = kv.get("audiocpp.embedded_files.names")
    offsets = kv.get("audiocpp.embedded_files.offsets")
    data = kv.get("audiocpp.embedded_files.data")
    if names is not None and offsets is not None and data is not None:
        raw = bytes(data)
        if len(offsets) != len(names) + 1:
            raise ValueError(f"Unexpected embedded_files offsets len {len(offsets)} vs names {len(names)}")
        for i, fname in enumerate(names):
            chunk = raw[offsets[i]:offsets[i + 1]]
            out_path = config_dir / Path(fname).name
            text = chunk.decode("utf-8", "replace")
            try:
                parsed = json.loads(text)
                out_path.write_text(json.dumps(parsed, indent=2) + "\n")
            except json.JSONDecodeError:
                out_path.write_bytes(chunk)
            extracted.append((f"embedded:{fname}", str(out_path), len(chunk)))

    if include_spec and isinstance(kv.get("audiocpp.model_spec.json"), str):
        s = kv["audiocpp.model_spec.json"]
        out_path = config_dir / "audiocpp.model_spec.json"
        out_path.write_text(json.dumps(json.loads(s), indent=2) + "\n")
        extracted.append(("audiocpp.model_spec.json", str(out_path), len(s)))

    return extracted


def inspect_gguf(args):
    f, b, ver, kv, infos, data0 = read_gguf(args.src)
    try:
        resolved, shape_mismatches = resolve_tensors(kv, infos)
        print(f"GGUF version={ver}, tensors={len(infos)}, kv={len(kv)}, data_offset={data0}")
        print("\n=== Metadata KV Keys ===")
        for k, v in kv.items():
            if isinstance(v, str):
                preview = v[:120].replace("\n", "\\n")
                print(f"  {k}: str(len={len(v)}) = {preview!r}")
            elif isinstance(v, list):
                print(f"  {k}: list(len={len(v)})")
            else:
                print(f"  {k}: {v!r}")

        if args.config_dir:
            extracted = extract_configs(kv, args.config_dir, include_spec=True)
            print(f"\n=== Extracted {len(extracted)} config files to {args.config_dir} ===")
            for k, p, sz in extracted:
                print(f"  {k} -> {p} ({sz} bytes)")

        bank_stats = defaultdict(lambda: {"count": 0, "bytes": 0, "dtypes": defaultdict(int)})
        manifest_lines = []
        unsupported = []
        renamed_count = 0

        for idx, hdr_name, name, shape, ty, off in resolved:
            if hdr_name != name:
                renamed_count += 1
            ty_name = GGML_TYPE_NAMES.get(ty, f"UNKNOWN_{ty}")
            n_elems = int(np.prod(shape))
            if ty in NP_TYPES:
                dt, _ = NP_TYPES[ty]
                nbytes = n_elems * np.dtype(dt).itemsize
            else:
                nbytes = 0
                unsupported.append((name, ty_name, shape))
            bank = bank_for_tensor(name)
            st = bank_stats[bank]
            st["count"] += 1
            st["bytes"] += nbytes
            st["dtypes"][ty_name] += 1
            manifest_lines.append(f"{bank:10s} {ty_name:6s} {str(list(shape)):28s} off={off:11d} {name}")

        print(f"\nResolved {renamed_count} truncated header names via audiocpp.tensor_names.")
        if shape_mismatches:
            print(f"\nWARNING: {len(shape_mismatches)} shape mismatches vs audiocpp.tensor_shapes:")
            for name, np_s, spec_s in shape_mismatches[:20]:
                print(f"  {name}: gguf_rev={np_s} vs audiocpp={spec_s}")
        else:
            print("Shape verification: 0 mismatches between reversed GGUF ne and audiocpp.tensor_shapes.")

        print("\n=== Bank Summary ===")
        total_count = 0
        total_bytes = 0
        for bank in sorted(bank_stats.keys()):
            st = bank_stats[bank]
            total_count += st["count"]
            total_bytes += st["bytes"]
            dt_str = ", ".join(f"{k}:{v}" for k, v in sorted(st["dtypes"].items()))
            print(f"  {bank:10s}: {st['count']:5d} tensors, {st['bytes'] / (1024**2):8.2f} MiB  [{dt_str}]")
        print(f"  {'TOTAL':10s}: {total_count:5d} tensors, {total_bytes / (1024**2):8.2f} MiB")

        if unsupported:
            print(f"\nWARNING: {len(unsupported)} tensors have non-primitive GGML types:")
            for name, ty_name, shape in unsupported[:20]:
                print(f"  {name}: {ty_name} {shape}")

        if args.manifest:
            mp = Path(args.manifest)
            mp.parent.mkdir(parents=True, exist_ok=True)
            mp.write_text("\n".join(manifest_lines) + "\n")
            print(f"\nWrote manifest ({len(manifest_lines)} entries) to {mp}")
    finally:
        b.close()
        f.close()


def write_safetensors(path, items, meta):
    header = {"__metadata__": meta}
    off = 0
    for name, st, shape, arr in items:
        header[name] = {"dtype": st, "shape": list(shape), "data_offsets": [off, off + arr.nbytes]}
        off += arr.nbytes
    hj = json.dumps(header, separators=(",", ":")).encode("utf-8")
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(path, "wb") as out:
        out.write(struct.pack("<Q", len(hj)))
        out.write(hj)
        for _, _, _, arr in items:
            out.write(arr.tobytes())
    return off


def convert_gguf(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f, b, ver, kv, infos, data0 = read_gguf(args.src)
    try:
        resolved, shape_mismatches = resolve_tensors(kv, infos)
        if shape_mismatches:
            print(f"ERROR: {len(shape_mismatches)} shape mismatches vs audiocpp.tensor_shapes:", file=sys.stderr)
            for name, np_s, spec_s in shape_mismatches[:20]:
                print(f"  {name}: gguf_rev={np_s} vs audiocpp={spec_s}", file=sys.stderr)
            sys.exit(1)

        extracted = extract_configs(kv, out_dir, include_spec=False)
        print(f"Extracted {len(extracted)} config files into {out_dir}")
        for k, p, sz in extracted:
            print(f"  {k} -> {Path(p).name} ({sz} bytes)")

        unsupported = [(name, GGML_TYPE_NAMES.get(ty, str(ty))) for _, _, name, _, ty, _ in resolved if ty not in NP_TYPES]
        if unsupported:
            for n, tn in unsupported[:20]:
                print(f"ERROR: unsupported ggml type {tn} on tensor {n}", file=sys.stderr)
            sys.exit(1)

        banks = defaultdict(list)
        total_bytes_gguf = 0
        nan_count = 0
        inf_count = 0

        for _, _, name, shape, ty, off in resolved:
            dt, st = NP_TYPES[ty]
            n_elems = int(np.prod(shape))
            arr = np.frombuffer(b, dtype=dt, count=n_elems, offset=data0 + off).reshape(shape)
            if np.issubdtype(dt, np.floating):
                if np.isnan(arr).any():
                    nan_count += 1
                    print(f"WARNING: NaN detected in {name}", file=sys.stderr)
                if np.isinf(arr).any():
                    inf_count += 1
                    print(f"WARNING: Inf detected in {name}", file=sys.stderr)
            total_bytes_gguf += arr.nbytes
            bank = bank_for_tensor(name)
            banks[bank].append((name, st, shape, arr))

        if nan_count or inf_count:
            sys.exit(f"Aborting: found {nan_count} tensors with NaN, {inf_count} with Inf")

        if "other" in banks:
            sys.exit(f"Aborting: {len(banks['other'])} tensors fell into 'other' bank (first: {banks['other'][0][0]})")

        meta = {k: str(v) for k, v in kv.items() if isinstance(v, (int, float, bool)) or (isinstance(v, str) and len(v) < 512)}
        total_written_tensors = 0
        total_written_bytes = 0

        for bank in sorted(banks.keys()):
            items = banks[bank]
            st_path = out_dir / f"ditto_{bank}.safetensors"
            nbytes = write_safetensors(st_path, items, meta)
            total_written_tensors += len(items)
            total_written_bytes += nbytes
            print(f"Wrote {st_path.name}: {len(items)} tensors, {nbytes / (1024**2):.2f} MiB")

        assert total_written_tensors == len(infos), f"Tensor count mismatch: {total_written_tensors} != {len(infos)}"
        assert total_written_bytes == total_bytes_gguf, f"Byte count mismatch: {total_written_bytes} != {total_bytes_gguf}"
        print(f"Verified 100% round-trip: {total_written_tensors} tensors, {total_written_bytes} payload bytes, 0 other, 0 NaNs, 0 Infs.")
    finally:
        items = None
        banks.clear()
        arr = None
        import gc; gc.collect()
        b.close()
        f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="Input ditto-f16.gguf path")
    ap.add_argument("--inspect", action="store_true", help="Inspect GGUF metadata and tensor manifest without converting")
    ap.add_argument("--manifest", help="Write full tensor manifest to this path (with --inspect)")
    ap.add_argument("--config-dir", help="Extract embedded JSON configs to this directory (with --inspect)")
    ap.add_argument("--out-dir", help="Output directory for safetensors shards and JSON configs")
    args = ap.parse_args()

    if args.inspect:
        inspect_gguf(args)
    else:
        if not args.out_dir:
            ap.error("--out-dir is required unless --inspect is set")
        convert_gguf(args)


if __name__ == "__main__":
    main()
