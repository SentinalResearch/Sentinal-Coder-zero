"""Build calibration + eval token files from fetched raw shards (FIM-safe, decontaminated).

  /data/corpus_v1/mini/<source>/shard_*.parquet  ->  /data/calib_v1/{calib,eval}.bin (uint32) + meta.json
Steps per document: strip literal special-token strings, drop documents with secrets, drop documents
sharing a 13-word sequence with HumanEval+/MBPP+, split long code files at line boundaries into pieces
that fit one chunk, FIM-transform ~50% of code pieces, pack into 1024-token chunks so that no FIM piece
crosses a chunk boundary (plain text fills the gaps). Every piece ends with <|endoftext|>.
"""

import argparse
import glob
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from sentinal.data.calib import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX, fim_transform

CODE_SOURCES = ("stack_v3_python", "stack_edu_python", "opc_annealing", "tiny_code_textbooks")
SPECIAL = re.compile(r"<\|[A-Za-z0-9_]+\|>")
SECRETS = re.compile(
    r"AKIA[0-9A-Z]{16}|-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----|ghp_[A-Za-z0-9]{36}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{32,}"
)
WORD = re.compile(r"\w+")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/data/corpus_v1/mini")
    ap.add_argument("--out", default="/data/calib_v1")
    ap.add_argument(
        "--tokenizer", default="storage/transplant/Qwen2.5-Coder-1.5B-vocab49152/tokenizer.json"
    )
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--ngram", type=int, default=13)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def benchmark_ngrams(n):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    grams = set()
    for probs in (get_human_eval_plus(), get_mbpp_plus()):
        for p in probs.values():
            words = WORD.findall(p.get("prompt", "") + "\n" + p.get("canonical_solution", ""))
            grams.update(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return grams


def contaminated(text, grams, n):
    words = WORD.findall(text)
    return any(tuple(words[i : i + n]) in grams for i in range(len(words) - n + 1))


def fim(text, seed):
    try:
        return fim_transform(text, random.Random(seed), rate=1.0)
    except (TypeError, AttributeError):
        return fim_transform(text, np.random.default_rng(seed), rate=1.0)


def check_fim_lossless():
    text = "".join(f"value_{i} = compute({i}, x={i * 3})\n" for i in range(40))
    for seed in range(100):
        out = fim(text, seed)
        if FIM_PREFIX in out:
            body = out[len(FIM_PREFIX) :]
            pre, rest = body.split(FIM_SUFFIX, 1)
            suf, mid = rest.split(FIM_MIDDLE, 1)
            assert pre + mid.removesuffix("<|endoftext|>") + suf == text, (
                "fim_transform is not lossless: apply the calib.py fix first"
            )


def split_lines(text, tok, max_tokens):
    """Split a long file at line boundaries into pieces of at most max_tokens tokens."""
    pieces, cur, cur_len = [], [], 0
    for line in text.splitlines(keepends=True):
        n = len(tok.encode(line, add_special_tokens=False).ids)
        if cur and cur_len + n > max_tokens:
            pieces.append("".join(cur))
            cur, cur_len = [], 0
        cur.append(line)
        cur_len += n
    if cur:
        pieces.append("".join(cur))
    return [p for p in pieces if len(tok.encode(p, add_special_tokens=False).ids) <= max_tokens]


class Packer:
    """Packs pieces into fixed chunks; FIM pieces never cross a boundary, plain text fills gaps."""

    def __init__(self, T):
        self.T, self.chunks, self.cur, self.pending = T, [], [], []
        self.fim_total = self.fim_placed = 0

    def _emit_full(self):
        while len(self.cur) >= self.T:
            self.chunks.append(self.cur[: self.T])
            self.cur = self.cur[self.T :]
            self._place_pending()

    def _place_pending(self):
        keep = []
        for p in self.pending:
            if len(p) <= self.T - len(self.cur):
                self.cur.extend(p)
                self.fim_placed += 1
            else:
                keep.append(p)
        self.pending = keep

    def add(self, ids, is_fim):
        if is_fim:
            self.fim_total += 1
            if len(ids) <= self.T - len(self.cur):
                self.cur.extend(ids)
                self.fim_placed += 1
            else:
                self.pending.append(ids)
        else:
            self.cur.extend(ids)
        self._emit_full()

    def array(self):
        return (
            np.array(self.chunks, dtype=np.uint32).reshape(-1)
            if self.chunks
            else np.zeros(0, np.uint32)
        )


def main():
    args = parse()
    check_fim_lossless()
    rng = random.Random(args.seed)
    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    for m in (FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE):
        assert tok.token_to_id(m) is not None, f"{m} is not a single token in the tokenizer"
    grams = benchmark_ngrams(args.ngram)
    print(f"benchmark {args.ngram}-grams: {len(grams):,}")

    packers = {"train": Packer(args.seq_len), "eval": Packer(args.seq_len)}
    stats = Counter()
    budget = args.seq_len - 1  # room for <|endoftext|>
    files = sorted(glob.glob(f"{args.raw}/*/shard_*.parquet"))
    for f in files:
        source = Path(f).parent.name.split("__")[0]
        is_code = source in CODE_SOURCES
        for row in pq.read_table(f, columns=["text", "split"]).to_pylist():
            text = SPECIAL.sub("", row["text"])
            if SECRETS.search(text):
                stats["dropped_secrets"] += 1
                continue
            if contaminated(text, grams, args.ngram):
                stats["dropped_contaminated"] += 1
                continue
            stats[f"docs_{source}"] += 1
            pieces = split_lines(text, tok, budget - 8) if is_code else [text]
            for piece in pieces:
                use_fim = is_code and rng.random() < args.fim_rate
                s = fim(piece, rng.randrange(1 << 30)) if use_fim else piece
                ids = tok.encode(s, add_special_tokens=False).ids + [eot]
                if use_fim and len(ids) > args.seq_len:  # markers pushed it over: keep plain
                    use_fim, ids = False, tok.encode(piece, add_special_tokens=False).ids + [eot]
                packers[row["split"]].add(ids, use_fim)
                stats[f"tokens_{source}"] += len(ids)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"seq_len": args.seq_len, "dtype": "uint32", "stats": dict(stats)}
    for split, p in packers.items():
        arr = p.array()
        arr.tofile(out / f"{'calib' if split == 'train' else 'eval'}.bin")
        meta[split] = dict(
            chunks=len(p.chunks),
            tokens=int(arr.size),
            fim_pieces=p.fim_total,
            fim_intact=p.fim_placed,
            fim_intact_pct=round(100 * p.fim_placed / max(1, p.fim_total), 2),
        )
        print(
            f"{split}: {len(p.chunks):,} chunks ({arr.size / 1e6:.1f}M tokens); FIM pieces intact "
            f"{p.fim_placed:,}/{p.fim_total:,} ({meta[split]['fim_intact_pct']}%, the rest left out, never cut)"
        )
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main()
