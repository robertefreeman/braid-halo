#!/usr/bin/env python3
"""
Multi-prompt KL-divergence, top-k agreement, and perplexity quality gate for Dory 2.0.
Uses pure Python + numpy (no transformers/tokenizers dependency).
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_GPT2_PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?[A-Za-zÀ-ÖØ-öø-ÿ]+| ?[0-9]+| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9]+|\s+(?!\S)|\s+"""
)


class SimpleBpeTokenizer:
    """Minimal pure-Python HuggingFace tokenizer.json (ByteLevel BPE) reader."""

    def __init__(self, tokenizer_json: Path):
        data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
        model = data["model"]
        self.vocab: Dict[str, int] = dict(model["vocab"])
        self.added: Dict[str, int] = {}
        for item in data.get("added_tokens", []):
            tok = item["content"]
            tid = int(item["id"])
            self.vocab[tok] = tid
            self.added[tok] = tid
        self.id_to_tok: Dict[int, str] = {v: k for k, v in self.vocab.items()}

        merges_raw = model.get("merges", [])
        self.bpe_ranks: Dict[Tuple[str, str], int] = {}
        for rank, m in enumerate(merges_raw):
            if isinstance(m, str):
                parts = m.split(" ")
            else:
                parts = list(m)
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank

        self.byte_encoder = _bytes_to_unicode()
        self.byte_decoder = {v: k for k, v in self.byte_encoder.items()}
        self.cache: Dict[str, List[str]] = {}

        if self.added:
            escaped = sorted((re.escape(k) for k in self.added), key=len, reverse=True)
            self.special_re: Optional[re.Pattern] = re.compile("(" + "|".join(escaped) + ")")
        else:
            self.special_re = None

    def _bpe(self, token: str) -> List[str]:
        if token in self.cache:
            return self.cache[token]
        word = list(token)
        if len(word) <= 1:
            self.cache[token] = word
            return word
        while True:
            best_pair = None
            best_rank = 10**18
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) == 1:
                break
        self.cache[token] = word
        return word

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        segments = self.special_re.split(text) if self.special_re else [text]
        for seg in segments:
            if not seg:
                continue
            if seg in self.added:
                ids.append(self.added[seg])
                continue
            for m in _GPT2_PAT.finditer(seg):
                piece = m.group(0)
                encoded = "".join(self.byte_encoder[b] for b in piece.encode("utf-8"))
                for bpe_tok in self._bpe(encoded):
                    tid = self.vocab.get(bpe_tok)
                    if tid is not None:
                        ids.append(tid)
        return ids

    def decode(self, ids: List[int]) -> str:
        text_parts: List[str] = []
        byte_buf = bytearray()
        for tid in ids:
            tok = self.id_to_tok.get(tid, "")
            if tok in self.added:
                if byte_buf:
                    text_parts.append(byte_buf.decode("utf-8", errors="replace"))
                    byte_buf.clear()
                text_parts.append(tok)
            else:
                for ch in tok:
                    b = self.byte_decoder.get(ch)
                    if b is not None:
                        byte_buf.append(b)
        if byte_buf:
            text_parts.append(byte_buf.decode("utf-8", errors="replace"))
        return "".join(text_parts)


def build_eval_corpus() -> List[Tuple[str, str, str, str]]:
    """Returns list of (category, name, prompt, continuation)."""
    long_context_body = (
        "In unified-memory APU architectures such as AMD Strix Halo (gfx1151), the integrated GPU "
        "shares a 256-bit LPDDR5X-8000 memory controller with the CPU cores, yielding approximately "
        "210 to 215 GB/s of sustained GPU read bandwidth alongside 59.4 TFLOPS of BF16 WMMA compute "
        "and a 32 MiB MALL last-level cache. For autoregressive single-token decoding, every linear "
        "projection is strictly memory-bandwidth-bound, meaning throughput scales inversely with "
        "effective bytes per parameter read per token. In contrast, batched prefill with sequence "
        "length T >= 64 transitions from memory-bound to compute-bound, where WMMA tensor utilization, "
        "avoiding intermediate GTT dequantization round-trips, and chunkwise parallelization of "
        "linear-recurrent state updates determine time-to-first-token.\n\n"
    ) * 10  # ~1,400+ tokens

    return [
        (
            "math",
            "arith_mul",
            "User: Compute 17 * 23 step by step.\nAssistant: <think>\n17 * 20 = 340, 17 * 3 = 51, 340 + 51 =",
            " 391.\n</think>\nThe answer is 391.",
        ),
        (
            "math",
            "algebra_linear",
            "User: Solve for x: 7x - 19 = 44.\nAssistant: <think>\nAdd 19 to both sides: 7x = 63. Divide by 7:",
            " x = 9.\n</think>\nx = 9.",
        ),
        (
            "math",
            "combinatorics",
            "User: How many subsets of a 6-element set have size 2?\nAssistant: <think>\nWe compute C(6, 2) = 6 * 5 / 2 =",
            " 15.\n</think>\nThere are 15 subsets.",
        ),
        (
            "code",
            "python_bsearch",
            "Write a Python binary search function returning the index or -1:\n```python\ndef binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n",
            "        if nums[mid] == target:\n            return mid\n        if nums[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        ),
        (
            "code",
            "rust_rmsnorm",
            "Implement RMSNorm in Rust over a slice:\n```rust\nfn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {\n    let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / (x.len() as f32);\n    let inv =",
            " 1.0 / (mean_sq + eps).sqrt();\n    x.iter().zip(w.iter()).map(|(a, b)| a * inv * b).collect()\n}\n```",
        ),
        (
            "code",
            "sql_agg",
            "Write a SQL query for the top 3 departments by average salary:\n```sql\nSELECT department_id, AVG(salary) AS avg_sal\nFROM employees\nGROUP BY department_id\n",
            "ORDER BY avg_sal DESC\nLIMIT 3;\n```",
        ),
        (
            "tool",
            "json_weather",
            'System: Call get_weather(city, unit).\nUser: What is the weather in Tokyo in Celsius?\nAssistant: <tool_call>\n{"name": "get_weather", "arguments": {"city":',
            ' "Tokyo", "unit": "celsius"}}\n</tool_call>',
        ),
        (
            "tool",
            "json_sql",
            'System: Output valid JSON with keys "table", "columns", "limit".\nUser: List id and email for 5 users.\nAssistant: {"table": "users",',
            ' "columns": ["id", "email"], "limit": 5}',
        ),
        (
            "tech",
            "householder",
            "A Householder reflection matrix H = I - beta * v * v^T is orthogonal when beta = 2 / (v^T v). Its determinant is",
            " -1 and all eigenvalues have magnitude 1.",
        ),
        (
            "tech",
            "gqa_ratio",
            "In Grouped Query Attention with 24 query heads and 8 key-value heads, each key-value head is shared across",
            " 3 query heads, reducing KV cache memory by a factor of 3.",
        ),
        (
            "tech",
            "looped_lm",
            "A looped language model applies a shared recurrent block k times per token, increasing effective depth without",
            " increasing parameter count or static weight memory footprint.",
        ),
        (
            "long",
            "strix_halo_long",
            long_context_body + "Question: What is the sustained GPU read bandwidth of Strix Halo in GB/s?\nAnswer:",
            " Approximately 210 to 215 GB/s on its 256-bit LPDDR5X-8000 controller.",
        ),
    ]


def log_softmax_f64(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64, copy=False)
    m = np.max(x64, axis=-1, keepdims=True)
    shifted = x64 - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def compare_logits(
    ref_logits: np.ndarray,
    cand_logits: np.ndarray,
    targets: np.ndarray,
    categories: List[str],
) -> dict:
    ref_lsm = log_softmax_f64(ref_logits)
    cand_lsm = log_softmax_f64(cand_logits)
    ref_p = np.exp(ref_lsm)

    # Forward KL(P_ref || P_cand) = sum P_ref * (log P_ref - log P_cand)
    kl_per_tok = np.sum(ref_p * (ref_lsm - cand_lsm), axis=-1)
    kl_per_tok = np.maximum(kl_per_tok, 0.0)

    ref_top1 = np.argmax(ref_logits, axis=-1)
    cand_top1 = np.argmax(cand_logits, axis=-1)
    top1_match = (ref_top1 == cand_top1).astype(np.float64)

    ref_top5 = np.argpartition(ref_logits, -5, axis=-1)[:, -5:]
    cand_top5 = np.argpartition(cand_logits, -5, axis=-1)[:, -5:]
    top5_overlap = np.array(
        [len(set(a.tolist()) & set(b.tolist())) / 5.0 for a, b in zip(ref_top5, cand_top5)],
        dtype=np.float64,
    )

    idx = np.arange(len(targets))
    ref_nll = -ref_lsm[idx, targets]
    cand_nll = -cand_lsm[idx, targets]

    short_mask = np.array([c != "long" for c in categories])
    long_mask = ~short_mask

    def _subset_stats(mask: np.ndarray) -> dict:
        if not np.any(mask):
            return {}
        return {
            "n_tokens": int(np.sum(mask)),
            "mean_kl": float(np.mean(kl_per_tok[mask])),
            "p95_kl": float(np.percentile(kl_per_tok[mask], 95)),
            "max_kl": float(np.max(kl_per_tok[mask])),
            "top1_match_pct": float(100.0 * np.mean(top1_match[mask])),
            "top5_overlap_pct": float(100.0 * np.mean(top5_overlap[mask])),
            "ref_ppl": float(np.exp(np.mean(ref_nll[mask]))),
            "cand_ppl": float(np.exp(np.mean(cand_nll[mask]))),
        }

    all_stats = _subset_stats(np.ones(len(targets), dtype=bool))
    all_stats["short"] = _subset_stats(short_mask)
    all_stats["long"] = _subset_stats(long_mask)
    return all_stats


def run_self_test(tok_path: Optional[Path]) -> int:
    # Synthetic logit comparison sanity check
    rng = np.random.default_rng(42)
    ref = rng.normal(size=(8, 128)).astype(np.float32)
    cand_same = ref.copy()
    cand_noisy = (ref + 0.05 * rng.normal(size=(8, 128))).astype(np.float32)
    targets = np.argmax(ref, axis=-1)
    cats = ["math"] * 6 + ["long"] * 2
    s_exact = compare_logits(ref, cand_same, targets, cats)
    s_noisy = compare_logits(ref, cand_noisy, targets, cats)
    assert s_exact["mean_kl"] < 1e-12, s_exact
    assert s_exact["top1_match_pct"] == 100.0, s_exact
    assert s_noisy["mean_kl"] > 0.0, s_noisy

    if tok_path and tok_path.exists():
        tok = SimpleBpeTokenizer(tok_path)
        sample = "Hello, world! Compute 17 * 23 = 391.\n<think>test</think>"
        ids = tok.encode(sample)
        dec = tok.decode(ids)
        assert dec == sample, f"roundtrip mismatch: {dec!r} != {sample!r}"
        print(f"self-test OK (tokenizer roundtrip {len(ids)} tokens)")
    else:
        print("self-test OK (synthetic logits)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--tokenizer", type=Path, help="Path to tokenizer.json")
    ap.add_argument("--test-bin", type=Path, help="Path to test_dory2 binary")
    ap.add_argument("--models-dir", type=Path, help="Dir containing dory2-{bf16,hp,ms}")
    ap.add_argument("--profiles", default="bf16,hp,ms")
    ap.add_argument("--loops", default="1,2,4")
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--out-dir", type=Path, default=Path("."))
    args = ap.parse_args()

    if args.self_test:
        return run_self_test(args.tokenizer)

    if not args.tokenizer or not args.test_bin or not args.models_dir:
        ap.error("--tokenizer, --test-bin, and --models-dir are required")

    tok = SimpleBpeTokenizer(args.tokenizer)
    corpus = build_eval_corpus()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    eval_txt = args.out_dir / "eval_prompts.txt"

    targets: List[int] = []
    categories: List[str] = []
    lines: List[str] = []
    for cat, name, prompt, cont in corpus:
        p_ids = tok.encode(prompt)
        c_ids = tok.encode(cont)
        assert len(p_ids) >= 1 and len(c_ids) >= 2, (name, len(p_ids), len(c_ids))
        full = p_ids + c_ids
        # Format: <prefill_len> <t0> <t1> ... <t_{N-1}>
        lines.append(" ".join(str(x) for x in ([len(p_ids)] + full)))
        # test_dory2 writes logits after prefill(p_ids) -> predicts c_ids[0],
        # then decode_step(c_ids[i]) for i=0..len(c_ids)-2 -> predicts c_ids[i+1]
        for t in c_ids:
            targets.append(t)
            categories.append(cat)

    eval_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    targets_arr = np.array(targets, dtype=np.int64)
    n_rows = len(targets)
    vocab_size = 131072
    print(f"Prepared {len(corpus)} sequences, {n_rows} target tokens -> {eval_txt}")

    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    loops_list = [int(x.strip()) for x in args.loops.split(",") if x.strip()]

    results: Dict[str, dict] = {}
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        for L in loops_list:
            ref_logits = None
            for prof in profiles:
                mdir = args.models_dir / f"dory2-{prof}"
                wpath = mdir / f"dory2_{prof}.safetensors"
                epath = mdir / "dory2.embed.bf16"
                out_bin = tmp / f"{prof}_L{L}.f32"
                cmd = [
                    str(args.test_bin),
                    "--weights", str(wpath),
                    "--embed", str(epath),
                    "--loops", str(L),
                    "--max-ctx", str(args.max_ctx),
                    "--eval-file", str(eval_txt),
                    "--eval-logits", str(out_bin),
                ]
                print(f"Running {prof} L={L} ...")
                proc = subprocess.run(cmd, check=True, capture_output=True, text=True)
                print(proc.stdout.strip())
                arr = np.fromfile(out_bin, dtype=np.float32)
                assert arr.size == n_rows * vocab_size, (arr.size, n_rows * vocab_size)
                mat = arr.reshape(n_rows, vocab_size)
                if prof == "bf16":
                    ref_logits = mat.copy()
                elif ref_logits is not None:
                    stats = compare_logits(ref_logits, mat, targets_arr, categories)
                    results[f"{prof}_L{L}"] = stats
                out_bin.unlink(missing_ok=True)

    json_path = args.out_dir / "phase0_quality.json"
    json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    md_lines = [
        "# Dory 2.0 Phase 0 Multi-Prompt Quality Gate",
        f"- Sequences: {len(corpus)}, Evaluated target tokens: {n_rows}",
        "",
        "| Profile | Loops | Mean KL | P95 KL | Max KL | Top-1 Match | Top-5 Overlap | BF16 PPL | Cand PPL | Short KL | Long (~1.5K) KL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for L in loops_list:
        for prof in profiles:
            if prof == "bf16":
                continue
            key = f"{prof}_L{L}"
            if key not in results:
                continue
            s = results[key]
            md_lines.append(
                f"| `{prof}` | {L} | {s['mean_kl']:.5f} | {s['p95_kl']:.5f} | {s['max_kl']:.5f} | "
                f"{s['top1_match_pct']:.2f}% | {s['top5_overlap_pct']:.2f}% | {s['ref_ppl']:.3f} | {s['cand_ppl']:.3f} | "
                f"{s['short']['mean_kl']:.5f} | {s['long']['mean_kl']:.5f} |"
            )
    md_path = args.out_dir / "phase0_quality.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
