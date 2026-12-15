#!/usr/bin/env python3
"""Reference Gemma byte-fallback BPE (same algorithm as sa3.cpp tokenizer.h) used to generate ids for golden tests.
usage: sa3_tokenizer_ref.py sfx_tok.bin "prompt text"   -> prints ids
"""
import struct, sys


def load(path):
    b = open(path, "rb").read()
    assert b[:4] == b"SA3T"
    o = 8
    bos, eos, pad, unk, add_bos = struct.unpack_from("<5I", b, o); o += 20
    arrs = []
    for _ in range(2):
        n, = struct.unpack_from("<I", b, o); o += 4
        a = []
        for _ in range(n):
            l, = struct.unpack_from("<I", b, o); o += 4
            a.append(b[o:o + l].decode("utf-8")); o += l
        arrs.append(a)
    vocab = {t: i for i, t in enumerate(arrs[0])}
    rank = {}
    for i, m in enumerate(arrs[1]):
        rank.setdefault(m, i)
    return dict(vocab=vocab, rank=rank, bos=bos, eos=eos, pad=pad, unk=unk, add_bos=bool(add_bos))


def encode(tk, text):
    norm = text.replace(" ", "\u2581")
    sym = list(norm)
    while len(sym) > 1:
        best, bi = 1 << 60, -1
        for i in range(len(sym) - 1):
            r = tk["rank"].get(sym[i] + " " + sym[i + 1])
            if r is not None and r < best:
                best, bi = r, i
        if bi < 0:
            break
        sym[bi:bi + 2] = [sym[bi] + sym[bi + 1]]
    ids = [tk["bos"]] if tk["add_bos"] else []
    for s in sym:
        if s in tk["vocab"]:
            ids.append(tk["vocab"][s])
        else:
            for byte in s.encode("utf-8"):
                ids.append(tk["vocab"].get("<0x%02X>" % byte, tk["unk"]))
    return ids


if __name__ == "__main__":
    print(encode(load(sys.argv[1]), sys.argv[2]))
