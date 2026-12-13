"""Build the training corpus: tokenise, clean, FIM-transform and pack the fetched raw shards.

  /data/corpus_v1/raw/<source>/shard_*.parquet  ->  <out>/train_00000.bin ... + eval.bin + meta.json
  (uint16 token ids, rows of --seq-len tokens, ~--shard-tokens per train shard, chunks fully shuffled)

This is build_calib_large.py (same cleaning rules) scaled to the full corpus with multiprocessing.
Per document: strip literal special-token strings, drop documents with secrets, drop documents that
share a 13-word sequence with HumanEval+/MBPP+. Code files are cut at line boundaries into pieces of
at most seq_len/2 - 8 tokens; each piece becomes a FIM example with probability --fim-rate (kept only
if the FIM form, markers and <|endoftext|> included, is <= seq_len/2 tokens, so it always fits in a
fresh chunk). Consecutive plain pieces of one file stay contiguous. Packing: a FIM example never
crosses a chunk boundary; when it does not fit in what is left of the chunk, the following plain text
fills the gap and the example goes to the start of the next chunk. Each example/run ends with
<|endoftext|>. The eval shard comes from the held-out split (hash of repo/domain), capped at
--eval-cap tokens.

  python scripts/build_corpus.py                                   # everything (many minutes; ~2x corpus disk)
  python scripts/build_corpus.py --raw /data/corpus_v1/mini --out /tmp/x --shard-tokens 5e6   # smoke test
Restartable: finished input shards are kept in <out>/_tmp and skipped on a rerun.
"""

import argparse
import glob
import json
import multiprocessing as mp
import os
import random
import re
import shutil
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")  # one thread per worker process

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

from sentinal import paths  # noqa: E402
from sentinal.data.calib import FIM_MIDDLE, FIM_PREFIX, FIM_SUFFIX, fim_transform  # noqa: E402

# source folder names that are code (FIM-eligible); everything else is plain text
CODE_SOURCES = {
    "stack_v3_python",
    "stack_edu_python",
    "opc_annealing__algorithmic_corpus",
    "opc_annealing__synthetic_code_snippet",
    "tiny_code_textbooks",
}
SPECIAL = re.compile(r"<\|[A-Za-z0-9_]+\|>")
SECRETS = re.compile(
    r"AKIA[0-9A-Z]{16}|-----BEGIN (RSA |EC |DSA |OPENSSH )?PRIVATE KEY-----|ghp_[A-Za-z0-9]{36}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}|sk-[A-Za-z0-9]{32,}"
)
WORD = re.compile(r"\w+")

G: dict = {}  # per-process globals, set before the pool forks


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="/data/corpus_v1/raw")
    ap.add_argument("--out", default="/data/corpus_v1/packed")
    ap.add_argument(
        "--tokenizer",
        default=str(paths.TRANSPLANT / "Qwen2.5-Coder-1.5B-vocab49152" / "tokenizer.json"),
    )
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--fim-rate", type=float, default=0.5)
    ap.add_argument("--ngram", type=int, default=13)
    ap.add_argument("--shard-tokens", type=float, default=100e6, help="tokens per train shard")
    ap.add_argument("--eval-cap", type=float, default=5e6, help="max tokens in eval.bin")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-files", type=int, default=None, help="only the first N input shards")
    ap.add_argument("--keep-tmp", action="store_true")
    return ap.parse_args()


# ----------------------------------------------------------------------------- decontamination
def benchmark_ngrams(n):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    grams = set()
    for probs in (get_human_eval_plus(), get_mbpp_plus()):
        for p in probs.values():
            words = WORD.findall(p.get("prompt", "") + "\n" + p.get("canonical_solution", ""))
            grams.update(tuple(words[i : i + n]) for i in range(len(words) - n + 1))
    return grams


def contaminated(text, grams, vocab, n):
    """Any n-word window of `text` in `grams`? Only windows made of benchmark words are looked up."""
    words = WORD.findall(text)
    if len(words) < n:
        return False
    known = np.fromiter((w in vocab for w in words), dtype=np.int32, count=len(words))
    c = np.concatenate([[0], np.cumsum(known)])
    full = np.nonzero(c[n:] - c[:-n] == n)[0]  # windows where all n words occur in a benchmark
    return any(tuple(words[i : i + n]) in grams for i in full)


def check_fim_lossless():
    text = "".join(f"value_{i} = compute({i}, x={i * 3})\n" for i in range(40))
    for seed in range(100):
        out = fim_transform(text, random.Random(seed), rate=1.0)
        if out.startswith(FIM_PREFIX):
            body = out[len(FIM_PREFIX) :]
            pre, rest = body.split(FIM_SUFFIX, 1)
            suf, mid = rest.split(FIM_MIDDLE, 1)
            assert pre + mid + suf == text, "fim_transform is not lossless"


# ----------------------------------------------------------------------------- packing
class Packer:
    """Fixed chunks of T tokens. FIM examples never cross a boundary; plain text fills the gaps."""

    MAX_PENDING = 64

    def __init__(self, T):
        self.T, self.chunks = T, []
        self.cur = np.empty(T, np.uint16)
        self.n = 0
        self.pending = []  # FIM examples waiting for the next chunk
        self.fim_total = self.fim_placed = self.fim_dropped = 0

    def _emit(self):
        self.chunks.append(self.cur.copy())
        self.n = 0
        still = []
        for p in self.pending:  # earliest first, whatever fits
            if len(p) <= self.T - self.n:
                self.cur[self.n : self.n + len(p)] = p
                self.n += len(p)
                self.fim_placed += 1
            else:
                still.append(p)
        self.pending = still

    def add_plain(self, ids):
        while len(ids):
            take = min(self.T - self.n, len(ids))
            self.cur[self.n : self.n + take] = ids[:take]
            self.n += take
            ids = ids[take:]
            if self.n == self.T:
                self._emit()

    def add_fim(self, ids):
        self.fim_total += 1
        if len(ids) <= self.T - self.n:
            self.cur[self.n : self.n + len(ids)] = ids
            self.n += len(ids)
            self.fim_placed += 1
            if self.n == self.T:
                self._emit()
        elif len(self.pending) < self.MAX_PENDING:
            self.pending.append(ids)
        else:
            self.fim_dropped += 1

    def finish(self):
        """End of an input shard: the partial chunk and waiting examples are dropped."""
        self.fim_dropped += len(self.pending)
        tail = self.n
        self.pending, self.n = [], 0
        return tail

    def array(self):
        return np.stack(self.chunks) if self.chunks else np.zeros((0, self.T), np.uint16)


# ----------------------------------------------------------------------------- one input shard
def split_pieces(text, enc, max_tokens):
    """Cut a code file at line boundaries into texts of <= max_tokens tokens (a single longer line
    stays alone). Line token counts come from the whole-file offsets, so no second tokenisation."""
    lines = text.splitlines(keepends=True)
    char = np.cumsum([0] + [len(x) for x in lines[:-1]])
    starts = np.array([o[0] for o in enc.offsets])
    first_tok = np.append(np.searchsorted(starts, char), len(enc.ids))  # first token of each line
    pieces, i = [], 0
    while i < len(lines):
        j = int(np.searchsorted(first_tok, first_tok[i] + max_tokens, side="right")) - 1
        j = min(max(j, i + 1), len(lines))
        pieces.append("".join(lines[i:j]))
        i = j
    return pieces


def code_runs(text, enc, rng, stats):
    """A code file -> [(token ids, is_fim)] runs, each ending with <|endoftext|>."""
    tok, eot, T = G["tok"], G["eot"], G["T"]
    half, piece_max = T // 2, T // 2 - 8
    if len(enc.ids) <= piece_max:
        pieces = [(text, enc.ids)]
    else:
        texts = split_pieces(text, enc, piece_max)
        pieces = [(t, e.ids) for t, e in zip(texts, tok.encode_batch(texts, add_special_tokens=False))]
    runs, plain = [], []
    for ptxt, pids in pieces:
        if rng.random() < G["fim_rate"]:
            if len(pids) <= piece_max:
                s = fim_transform(ptxt, rng, rate=1.0)
                if s.startswith(FIM_PREFIX):
                    fids = tok.encode(s, add_special_tokens=False).ids + [eot]
                    if len(fids) <= half:
                        if plain:
                            runs.append((plain + [eot], False))
                            plain = []
                        runs.append((fids, True))
                        continue
            stats["fim_fell_back_to_plain"] += 1
        plain = plain + pids
    if plain:
        runs.append((plain + [eot], False))
    return runs


def process_task(task):
    idx, source, path = task
    tmp = Path(G["tmp"])
    base = tmp / f"{idx:05d}_{source}_{Path(path).stem}"
    done = base.with_suffix(".json")
    if done.exists():
        return json.loads(done.read_text())
    tok, eot, T = G["tok"], G["eot"], G["T"]
    rng = random.Random(f"{G['seed']}-{idx}")
    is_code = source in CODE_SOURCES
    packers = {"train": Packer(T), "eval": Packer(T)}
    stats = Counter()
    for batch in pq.ParquetFile(path).iter_batches(batch_size=500, columns=["text", "split"]):
        keep = []
        for text, split in zip(batch.column("text").to_pylist(), batch.column("split").to_pylist()):
            text = SPECIAL.sub("", text)
            if SECRETS.search(text):
                stats["dropped_secrets"] += 1
            elif contaminated(text, G["grams"], G["bench_vocab"], G["ngram"]):
                stats["dropped_contaminated"] += 1
            else:
                keep.append((text, split))
        encs = tok.encode_batch([t for t, _ in keep], add_special_tokens=False)
        for (text, split), enc in zip(keep, encs):
            pk = packers[split]
            stats[f"docs_{source}"] += 1
            if is_code:
                for ids, is_fim in code_runs(text, enc, rng, stats):
                    (pk.add_fim if is_fim else pk.add_plain)(np.asarray(ids, np.uint16))
                    stats[f"tokens_{source}"] += len(ids)
            else:
                pk.add_plain(np.asarray(enc.ids + [eot], np.uint16))
                stats[f"tokens_{source}"] += len(enc.ids) + 1
    out = dict(source=source, stats=dict(stats))
    for split, pk in packers.items():
        stats["tail_tokens_dropped"] += pk.finish()
        arr = pk.array()
        np.save(f"{base}.{split}.npy", arr)
        out[split] = dict(
            chunks=len(arr), fim_pieces=pk.fim_total, fim_intact=pk.fim_placed, fim_dropped=pk.fim_dropped
        )
    out["stats"] = dict(stats)
    out["base"] = str(base)
    done.write_text(json.dumps(out))
    return out


# ----------------------------------------------------------------------------- assembly
def gather(parts, order, out):
    """out[r] = chunk order[r], reading (task, row) pairs from the per-task .npy files."""
    sizes = np.array([p[1] for p in parts])
    offs = np.concatenate([[0], np.cumsum(sizes)])
    which = np.searchsorted(offs, order, side="right") - 1
    for t in np.unique(which):
        rows = np.nonzero(which == t)[0]
        mm = np.load(parts[t][0], mmap_mode="r")
        local = order[rows] - offs[t]
        srt = np.argsort(local)
        out[rows[srt]] = mm[local[srt]]


def main():
    args = parse()
    check_fim_lossless()
    tok = Tokenizer.from_file(args.tokenizer)
    for m in (FIM_PREFIX, FIM_SUFFIX, FIM_MIDDLE):
        assert tok.token_to_id(m) is not None, f"{m} is not a single token in the tokenizer"
    assert tok.get_vocab_size() <= 65536, "uint16 shards need a vocabulary of at most 65536"
    out = Path(args.out)
    tmp = out / "_tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    grams = benchmark_ngrams(args.ngram)
    G.update(
        tok=tok, eot=tok.token_to_id("<|endoftext|>"), T=args.seq_len, fim_rate=args.fim_rate,
        grams=grams, bench_vocab={w for g in grams for w in g}, ngram=args.ngram,
        seed=args.seed, tmp=str(tmp),
    )  # fmt: skip
    print(f"benchmark {args.ngram}-grams: {len(grams):,}")

    files = sorted(glob.glob(f"{args.raw}/*/shard_*.parquet"))[: args.limit_files]
    assert files, f"no shards under {args.raw}"
    tasks = [(i, Path(f).parent.name, f) for i, f in enumerate(files)]
    tasks.sort(key=lambda t: -os.path.getsize(t[2]))  # biggest first: better load balance
    print(f"{len(tasks)} input shards, {args.workers} workers")

    results = []
    with mp.get_context("fork").Pool(args.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(process_task, tasks), 1):
            results.append(r)
            if n % 5 == 0 or n == len(tasks):
                ch = sum(x["train"]["chunks"] for x in results)
                print(f"  [{n}/{len(tasks)}] {ch * args.seq_len / 1e9:.2f}B train tokens, {(time.time() - t0) / 60:.1f} min", flush=True)

    # ---- shuffle all chunks and write the shards
    T, rng = args.seq_len, np.random.default_rng(args.seed)
    train = [(f"{r['base']}.train.npy", r["train"]["chunks"]) for r in results if r["train"]["chunks"]]
    ev = [(f"{r['base']}.eval.npy", r["eval"]["chunks"]) for r in results if r["eval"]["chunks"]]
    n_train, n_eval = sum(p[1] for p in train), sum(p[1] for p in ev)
    per_shard = max(1, int(args.shard_tokens) // T)
    order = rng.permutation(n_train)
    shards = []
    for s, a in enumerate(range(0, n_train, per_shard)):
        sel = order[a : a + per_shard]
        arr = np.empty((len(sel), T), np.uint16)
        gather(train, sel, arr)
        name = f"train_{s:05d}.bin"
        arr.tofile(out / name)
        shards.append(dict(file=name, chunks=len(sel), tokens=len(sel) * T))
        print(f"  wrote {name}: {len(sel):,} chunks ({len(sel) * T / 1e6:.1f}M tokens)", flush=True)
    keep_eval = min(n_eval, int(args.eval_cap) // T)
    earr = np.empty((keep_eval, T), np.uint16)
    gather(ev, rng.permutation(n_eval)[:keep_eval], earr)
    earr.tofile(out / "eval.bin")

    # ---- meta
    stats, fim = Counter(), Counter()
    for r in results:
        stats.update(r["stats"])
        for split in ("train", "eval"):
            for k in ("fim_pieces", "fim_intact", "fim_dropped"):
                fim[f"{split}_{k}"] += r[split][k]
    meta = dict(
        seq_len=T, dtype="uint16", vocab_size=tok.get_vocab_size(), raw=args.raw,
        train=dict(shards=shards, chunks=n_train, tokens=n_train * T),
        eval=dict(file="eval.bin", chunks=keep_eval, tokens=keep_eval * T, heldout_tokens_available=n_eval * T),
        fim={**fim, "train_intact_pct": round(100 * fim["train_fim_intact"] / max(1, fim["train_fim_pieces"]), 2)},
        stats=dict(stats), settings=dict(fim_rate=args.fim_rate, ngram=args.ngram, seed=args.seed,
                                         fim_piece_max_tokens=T // 2, code_sources=sorted(CODE_SOURCES)),
        minutes=round((time.time() - t0) / 60, 1),
    )  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    if not args.keep_tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"train {n_train * T / 1e9:.3f}B tokens in {len(shards)} shards; eval {keep_eval * T / 1e6:.2f}M tokens; "
          f"FIM intact {meta['fim']['train_intact_pct']}%; {meta['minutes']} min -> {out}")


if __name__ == "__main__":
    main()
