#!/usr/bin/env python3
"""Export the Gemma byte-fallback BPE vocab from the sa3.cpp tokenizer GGUF into a flat binary the Rust engine reads.

Format (little endian): "SA3T" u32 version=1 | u32 bos u32 eos u32 pad u32 unk u32 add_bos |
  u32 n_tokens, then n x (u32 len, bytes) | u32 n_merges, then n x (u32 len, bytes)   (a merge is the text "A B")
usage: convert_sa3_vocab.py t5gemma-b-b-ul2-v1.0-vocab.gguf sfx_tok.bin
"""
import struct, sys
sys.path.insert(0, __file__.rsplit("/", 1)[0])
from convert_sa3_gguf import read_gguf  # noqa: E402


def main():
    b, kv, infos, _ = read_gguf(sys.argv[1], keep_str_arrays=True)
    toks, merges = kv["tok.tokens"], kv["tok.merges"]
    out = bytearray(b"SA3T" + struct.pack("<I", 1))
    out += struct.pack("<5I", int(kv.get("tok.bos_id", 2)), int(kv.get("tok.eos_id", 1)), int(kv.get("tok.pad_id", 0)),
                       int(kv.get("tok.unk_id", 3)), 1 if kv.get("tok.add_bos") else 0)
    for arr in (toks, merges):
        out += struct.pack("<I", len(arr))
        for t in arr:
            e = t.encode("utf-8")
            out += struct.pack("<I", len(e)) + e
    open(sys.argv[2], "wb").write(bytes(out))
    print(f"wrote {sys.argv[2]}: {len(toks)} tokens, {len(merges)} merges, {len(out)/2**20:.1f} MiB")


if __name__ == "__main__":
    main()
