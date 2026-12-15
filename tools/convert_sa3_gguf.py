#!/usr/bin/env python3
"""Convert Stable Audio 3 GGUF weights (thepatch/sa3.cpp layout) into braid-halo safetensors.

Reads only F32/F16 tensors (the F16 build is the reference). Tensor names are kept as in the GGUF so the HIP engine
can look them up directly. GGUF `ne` order is reversed to numpy order: a ggml weight [in, out] is stored row-major
[out][in], i.e. the PyTorch Linear layout, which is what the engine's `nt` GEMM wants.

usage: convert_sa3_gguf.py <in.gguf> <out.safetensors> [--drop-prefix ae.enc.] [--split-embed <embed.f16>]
  --drop-prefix  omit tensors whose name starts with the prefix (SAME-S: ae.enc. is never used for text-to-audio)
  --split-embed  write the named tensor's raw bytes to a separate file instead (T5 embedding table stays host-resident)
"""
import argparse, json, mmap, struct, sys
import numpy as np

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
GGML_F32, GGML_F16 = 0, 1
NP = {GGML_F32: (np.float32, "F32"), GGML_F16: (np.float16, "F16")}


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
        out = []
        for _ in range(n):
            v, o = rval(b, o, et)
            out.append(v)
        return out, o
    raise ValueError(t)


def read_gguf(path, keep_str_arrays=False):
    f = open(path, "rb")
    b = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    assert bytes(b[:4]) == b"GGUF"
    ver, o = rd(b, 4, "<I")
    nt, o = rd(b, o, "<Q")
    nkv, o = rd(b, o, "<Q")
    kv = {}
    for _ in range(nkv):
        k, o = rstr(b, o)
        t, o = rd(b, o, "<I")
        if k in ("tok.tokens", "tok.merges") and not keep_str_arrays:   # big string arrays: not needed for weights
            et, o2 = rd(b, o, "<I")
            n, o2 = rd(b, o2, "<Q")
            for _ in range(n):
                _, o2 = rstr(b, o2)
            o = o2
            continue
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
    data = (o + align - 1) // align * align
    return b, kv, infos, data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst")
    ap.add_argument("--drop-prefix", action="append", default=[])
    ap.add_argument("--split-embed", default=None)
    a = ap.parse_args()
    b, kv, infos, data0 = read_gguf(a.src)
    tensors, order = {}, []
    for name, dims, ty, off in infos:
        if any(name.startswith(p) for p in a.drop_prefix):
            continue
        if ty not in NP:
            sys.exit(f"{name}: unsupported ggml type {ty} (F32/F16 only)")
        dt, st = NP[ty]
        shape = tuple(reversed(dims)) if dims else (1,)
        n = int(np.prod(shape))
        arr = np.frombuffer(b, dtype=dt, count=n, offset=data0 + off).reshape(shape)
        tensors[name] = (st, shape, arr)
        order.append(name)
    if a.split_embed:
        st, shape, arr = tensors.pop(a.split_embed)
        order.remove(a.split_embed)
        arr.tofile(a.dst + ".embed.f16")
        print(f"split {a.split_embed} {st} {shape} -> {a.dst}.embed.f16 ({arr.nbytes/2**20:.1f} MiB)")
    header, off = {}, 0
    meta = {k: str(v) for k, v in kv.items() if isinstance(v, (int, float, str))}
    header["__metadata__"] = meta
    for name in order:
        st, shape, arr = tensors[name]
        header[name] = {"dtype": st, "shape": list(shape), "data_offsets": [off, off + arr.nbytes]}
        off += arr.nbytes
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((8 - len(hj) % 8) % 8)
    with open(a.dst, "wb") as out:
        out.write(struct.pack("<Q", len(hj)))
        out.write(hj)
        for name in order:
            out.write(tensors[name][2].tobytes())
    print(f"wrote {a.dst}: {len(order)} tensors, {off/2**20:.1f} MiB data")


if __name__ == "__main__":
    main()
