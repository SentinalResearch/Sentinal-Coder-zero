"""Fetch the raw ingredients of corpus v1 from several open datasets into one shard format.

Each source becomes /data/corpus_v1/raw/<source>/shard_NNNNN.parquet with columns
    text, source, doc_id, path, split, license
split: ~1% of repositories/sites held out as eval (hash of the repo or web domain).
Budgets are in tokens, converted with a rough bytes-per-token estimate; the corpus builder
(next step) tokenises exactly, decontaminates, filters secrets and packs FIM-safe chunks.

  python scripts/fetch_corpus.py --inspect                                  # schema + a sample per source
  python scripts/fetch_corpus.py --source opc_fineweb_code --scale 0.001    # smoke test
  python scripts/fetch_corpus.py --source stack_v3_python                   # one source, full budget
Run sources in parallel terminals; each resumes from its own state.json.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq

SOURCES = {
    # name: dataset, config, kind, token budget, rough bytes per token
    "stack_v3_python":    dict(repo="HuggingFaceCode/stack-v3-train", config=None, kind="stack_v3", tokens=5.5e9, bpt=3.5),
    "stack_edu_python":   dict(repo="HuggingFaceTB/stack-edu", config="Python", kind="stack_edu", tokens=1.5e9, bpt=3.5),
    "opc_fineweb_code":   dict(repo="OpenCoder-LLM/opc-fineweb-code-corpus", config=None, kind="text", tokens=1.5e9, bpt=4.0),
    "fineweb_edu":        dict(repo="HuggingFaceTB/smollm-corpus", config="fineweb-edu-dedup", kind="text", tokens=1.0e9, bpt=4.5),
    # lang_field may be a dict per config: in synthetic_qa "lang" is the natural language
    "opc_annealing":      dict(repo="OpenCoder-LLM/opc-annealing-corpus", config="ALL", kind="text", tokens=0.35e9, bpt=3.8,
                               lang_field={"synthetic_qa": "program_lang", None: "lang"}, langs={"python"},
                               prefilter_files=True),
    "tiny_code_textbooks": dict(repo="nampdn-ai/tiny-code-textbooks", config=None, kind="text", tokens=0.15e9, bpt=4.0,
                               text_field="response", lang_field="language", langs={"python"}),
}
TEXT_FIELDS = ("text", "content", "textbook", "markdown", "code", "response")
ID_FIELDS = ("url", "id", "repo_name", "blob_id", "doc_id")
GENERATED = re.compile(r"(_pb2(_grpc)?\.py$|/migrations/\d+.*\.py$|/(vendor|site-packages|node_modules|third_party)/)")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=list(SOURCES) + ["all"], default=None)
    ap.add_argument("--inspect", action="store_true", help="print schema and one sample per source")
    ap.add_argument("--out", default="/data/corpus_v1/raw")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every budget (0.001 = smoke test)")
    ap.add_argument("--eval-pct", type=float, default=1.0)
    ap.add_argument("--shard-mb", type=float, default=200)
    ap.add_argument("--min-bytes", type=int, default=200)
    ap.add_argument("--max-file-bytes", type=int, default=100_000)
    ap.add_argument("--max-repo-bytes", type=int, default=20_000_000)
    ap.add_argument("--min-stars", type=int, default=0)
    ap.add_argument("--permissive-only", action="store_true",
                    help="stack_v3: keep only 'permissive' files (~5%% of Python; default keeps no_license too)")
    ap.add_argument("--edu-min-score", type=int, default=4)
    ap.add_argument("--workers", type=int, default=64, help="stack_edu: parallel S3 blob fetches")
    ap.add_argument("--dl-workers", type=int, default=8, help="stack_v3: parquet files downloaded in parallel")
    return ap.parse_args()


def split_of(group, pct):
    h = int(hashlib.sha1(group.encode()).hexdigest(), 16) % 10_000
    return "eval" if h < pct * 100 else "train"


def pick(row, names):
    for n in names:
        v = row.get(n)
        if isinstance(v, str) and v:
            return n, v
    return None, None


def configs_of(spec):
    if spec["config"] != "ALL":
        return [spec["config"]]
    from datasets import get_dataset_config_names
    return get_dataset_config_names(spec["repo"])


def stream(spec, config, skip=0, data_files=None):
    from datasets import load_dataset
    if data_files:
        ds = load_dataset(spec["repo"], data_files=data_files, split="train", streaming=True)
    else:
        ds = load_dataset(spec["repo"], config, split="train", streaming=True)
    return ds.skip(skip) if skip else ds


def files_with_langs(spec, config, lang_field, folder):
    """Data files of `config` that contain any wanted language, from samples at a few offsets.

    The opc-annealing configs group languages by file, so streaming every file in order spends
    hours decoding languages that are thrown away. The list is cached so a resume skips the same rows.
    """
    cache = Path(folder) / "files.json"
    if cache.exists():
        return json.loads(cache.read_text())
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    root = f"datasets/{spec['repo']}"
    files = sorted(f for f in fs.ls(f"{root}/{config}", detail=False) if f.endswith(".jsonl"))

    def wanted(path):
        size = fs.size(path)
        with fs.open(path, "rb", block_size=1 << 20) as fh:
            for frac in (0, 0.25, 0.5, 0.75, 0.95):
                fh.seek(int(size * frac))
                if frac:
                    fh.readline()  # skip the partial line
                for _ in range(200):
                    line = fh.readline()
                    if not line:
                        break
                    try:
                        if str(json.loads(line).get(lang_field, "")).lower() in spec["langs"]:
                            return True
                    except ValueError:
                        pass
        return False

    with ThreadPoolExecutor(16) as pool:
        keep = [f[len(root) + 1:] for f, ok in zip(files, pool.map(wanted, files)) if ok]
    print(f"[{spec['repo']}/{config}] {len(keep)}/{len(files)} files contain {sorted(spec['langs'])}")
    cache.write_text(json.dumps(keep))
    return keep


class Writer:
    """Buffers rows, writes zstd parquet shards, keeps a resumable state file."""

    def __init__(self, folder, shard_mb):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.dir / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else \
            dict(consumed=0, bytes=0, shards=0, done=False)
        self.rows, self.buf, self.limit = [], 0, shard_mb * 1e6

    def add(self, text, source, doc_id, path, split, license_):
        self.rows.append(dict(text=text, source=source, doc_id=doc_id, path=path, split=split, license=license_))
        self.buf += len(text.encode("utf-8", "ignore"))

    def total(self):
        return self.state["bytes"] + self.buf

    def maybe_flush(self, consumed, force=False):
        """Call between source rows only, so a resume never splits a row."""
        if self.rows and (force or self.buf >= self.limit):
            pq.write_table(pa.Table.from_pylist(self.rows), self.dir / f"shard_{self.state['shards']:05d}.parquet",
                           compression="zstd")
            self.state["shards"] += 1
            self.state["bytes"] += self.buf
            self.rows, self.buf = [], 0
        if force or not self.rows:
            self.state["consumed"] = consumed
            self.state_path.write_text(json.dumps(self.state))

    def finish(self, consumed):
        self.maybe_flush(consumed, force=True)
        self.state["done"] = True
        self.state_path.write_text(json.dumps(self.state))


def lang_field_of(spec, config):
    f = spec.get("lang_field")
    return f.get(config, f.get(None)) if isinstance(f, dict) else f


def run_text(name, spec, config, budget, args, w):
    i, t0, last = w.state["consumed"], time.time(), 0
    lang_field = lang_field_of(spec, config)
    data_files = files_with_langs(spec, config, lang_field, w.dir) if spec.get("prefilter_files") else None
    for row in stream(spec, config, skip=i, data_files=data_files):
        i += 1
        if lang_field and str(row.get(lang_field, "")).lower() not in spec["langs"]:
            w.maybe_flush(i)
            if time.time() - last > 30:
                last = time.time()
                print(f"[{name}{'/' + config if config else ''}] rows {i:,}  {w.total() / 1e9:.2f}/{budget / 1e9:.2f} GB  "
                      f"(skipping other languages)")
            continue
        if spec.get("text_field"):
            text = row.get(spec["text_field"]) or ""
        else:
            _, text = pick(row, TEXT_FIELDS)
        if text and len(text) >= args.min_bytes:
            _, doc = pick(row, ID_FIELDS)
            doc = doc or hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()[:16]
            group = urlparse(doc).netloc or doc if doc.startswith("http") else doc
            w.add(text, name if config in (None, "ALL") else f"{name}/{config}", doc, "",
                  split_of(group, args.eval_pct), str(row.get("license", "")))
        w.maybe_flush(i)
        if time.time() - last > 30:
            last = time.time()
            print(f"[{name}{'/' + config if config else ''}] rows {i:,}  {w.total() / 1e9:.2f}/{budget / 1e9:.2f} GB  "
                  f"{w.total() / max(1, time.time() - t0) / 1e6:.1f} MB/s")
        if w.total() >= budget:
            break
    w.finish(i)


def run_stack_v3(name, spec, budget, args, w):
    """Whole-file parquet downloads in parallel, filtered column-wise in Arrow.

    Streaming row by row through `datasets` decoded every file of every language in one thread
    (~0.15 MB/s of kept Python). Here each parquet is downloaded with several in flight, only the
    Python files are materialised, and the download is deleted once processed. Files are visited in
    a fixed shuffled order so the budget samples the whole dataset; state.json lists finished files.
    """
    import random
    import shutil
    import tempfile
    from concurrent.futures import as_completed

    import pyarrow.compute as pc
    from huggingface_hub import HfApi, hf_hub_download

    files = sorted(f for f in HfApi().list_repo_files(spec["repo"], repo_type="dataset") if f.endswith(".parquet"))
    random.Random(0).shuffle(files)
    done = set(w.state.get("files_done", []))
    todo = [f for f in files if f not in done]
    tmp = Path(tempfile.mkdtemp(prefix="stack_v3_", dir=args.out))
    pending, t0, last = [], time.time(), 0

    def fetch(f):
        return f, hf_hub_download(spec["repo"], f, repo_type="dataset", local_dir=tmp)

    def take(path):
        tbl = pq.read_table(path, columns=["repo_path", "repo_id", "github_metadata", "files"])
        if args.min_stars:
            stars = pc.struct_field(tbl["github_metadata"], "stars")
            tbl = tbl.filter(pc.fill_null(pc.greater_equal(stars, args.min_stars), True))
        flat = pc.list_flatten(tbl["files"])
        parent = pc.list_parent_indices(tbl["files"])
        size = pc.struct_field(flat, "size_bytes")
        keep = pc.and_(pc.equal(pc.struct_field(flat, "language"), "Python"),
                       pc.invert(pc.fill_null(pc.struct_field(flat, "is_vendor"), False)))
        keep = pc.and_(keep, pc.and_(pc.greater_equal(size, args.min_bytes), pc.less_equal(size, args.max_file_bytes)))
        if args.permissive_only:
            keep = pc.and_(keep, pc.equal(pc.struct_field(flat, "license_type"), "permissive"))
        keep = pc.fill_null(keep, False)
        repos = tbl["repo_path"].to_pylist()
        sel = pc.filter(flat, keep)
        rows = zip(pc.filter(parent, keep).to_pylist(), pc.struct_field(sel, "content").to_pylist(),
                   pc.struct_field(sel, "file_path").to_pylist(), pc.struct_field(sel, "license_type").to_pylist())
        per_repo = {}
        for r, text, fpath, lic in rows:
            repo = repos[r] or f"repo{r}"
            fpath = fpath or ""
            if not text or GENERATED.search("/" + fpath):
                continue
            n = len(text.encode("utf-8", "ignore"))
            if per_repo.get(repo, 0) + n > args.max_repo_bytes:
                continue
            per_repo[repo] = per_repo.get(repo, 0) + n
            w.add(text, name, repo, fpath, split_of(repo, args.eval_pct), lic or "")

    def flush(force=False):
        before = w.state["shards"]
        w.maybe_flush(0, force=force)
        if force or w.state["shards"] != before:  # rows of pending files are now on disk
            w.state["files_done"] = sorted(done.union(pending))
            done.update(pending)
            pending.clear()
            w.state_path.write_text(json.dumps(w.state))

    it = iter(todo)
    with ThreadPoolExecutor(args.dl_workers) as pool:
        inflight = {pool.submit(fetch, f) for f, _ in zip(it, range(args.dl_workers * 2))}
        while inflight and w.total() < budget:
            fut = next(as_completed(inflight))
            inflight.discard(fut)
            f, path = fut.result()
            take(path)
            os.remove(path)
            pending.append(f)
            flush()
            nxt = next(it, None)
            if nxt and w.total() < budget:
                inflight.add(pool.submit(fetch, nxt))
            if time.time() - last > 30:
                last = time.time()
                print(f"[{name}] files {len(done) + len(pending):,}/{len(files):,}  {w.total() / 1e9:.2f}/{budget / 1e9:.2f} GB  "
                      f"{w.total() / max(1, time.time() - t0) / 1e6:.1f} MB/s kept")
        for fut in inflight:
            fut.cancel()
    flush(force=True)
    w.finish(0)
    shutil.rmtree(tmp, ignore_errors=True)


def run_stack_edu(name, spec, budget, args, w):
    # File contents live in the public Software Heritage bucket: anonymous (unsigned) reads work.
    import gzip

    import boto3
    from botocore import UNSIGNED
    from botocore.config import Config
    s3 = boto3.client("s3", region_name="us-east-1",
                      config=Config(signature_version=UNSIGNED, max_pool_connections=args.workers,
                                    retries=dict(max_attempts=5, mode="adaptive")))

    def get(blob):
        try:
            obj = s3.get_object(Bucket="softwareheritage", Key=f"content/{blob}")
            with gzip.GzipFile(fileobj=obj["Body"]) as fin:
                return fin.read().decode("utf-8", errors="ignore")
        except Exception:
            return None

    i, batch, t0 = w.state["consumed"], [], time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        for row in stream(spec, spec["config"], skip=i):
            i += 1
            if (row.get("int_score") or 0) >= args.edu_min_score:
                batch.append(row)
            if len(batch) >= 2000:
                for r, text in zip(batch, pool.map(get, [r["blob_id"] for r in batch])):
                    if text and args.min_bytes <= len(text) <= args.max_file_bytes:
                        repo = r.get("repo_name") or r["blob_id"]
                        w.add(text, name, repo, r.get("path", ""), split_of(repo, args.eval_pct),
                              r.get("license_type", ""))
                batch = []
                w.maybe_flush(i)
                print(f"[{name}] rows {i:,}  {w.total() / 1e9:.2f}/{budget / 1e9:.2f} GB  "
                      f"{w.total() / max(1, time.time() - t0) / 1e6:.1f} MB/s")
                if w.total() >= budget:
                    break
    w.finish(i)


def inspect():
    for name, spec in SOURCES.items():
        print(f"\n===== {name}: {spec['repo']} (config {spec['config']})")
        try:
            cfgs = configs_of(spec)
            if len(cfgs) > 1:
                print(f"configs: {cfgs}")
            row = next(iter(stream(spec, cfgs[0])))
            print("columns:", {k: type(v).__name__ for k, v in row.items()})
            if spec["kind"] == "stack_v3" and row.get("files"):
                print("file columns:", {k: type(v).__name__ for k, v in row["files"][0].items()})
                print("sample:", (row["files"][0].get("content") or "")[:300])
            else:
                print("text field / sample:", pick(row, TEXT_FIELDS)[0], "|", (pick(row, TEXT_FIELDS)[1] or "")[:300])
        except Exception as e:
            print(f"ERROR: {type(e).__name__}: {e}")


def run(name, args):
    spec = SOURCES[name]
    cfgs = configs_of(spec)
    total = spec["tokens"] * spec["bpt"] * args.scale
    for cfg in cfgs:
        folder = Path(args.out) / (name if len(cfgs) == 1 else f"{name}__{cfg}")
        w = Writer(folder, args.shard_mb)
        if w.state["done"]:
            print(f"[{name}{'/' + str(cfg) if len(cfgs) > 1 else ''}] already done ({w.state['bytes'] / 1e9:.2f} GB)")
            continue
        budget = total / len(cfgs)
        print(f"[{name}{'/' + str(cfg) if len(cfgs) > 1 else ''}] budget {budget / 1e9:.2f} GB -> {folder}")
        if spec["kind"] == "stack_v3":
            run_stack_v3(name, spec, budget, args, w)
        elif spec["kind"] == "stack_edu":
            run_stack_edu(name, spec, budget, args, w)
        else:
            run_text(name, spec, cfg, budget, args, w)


if __name__ == "__main__":
    sys.stdout.reconfigure(line_buffering=True)  # progress shows up live through | tee
    a = parse()
    if a.inspect:
        inspect()
    elif a.source == "all":
        for n in SOURCES:
            run(n, a)
    elif a.source:
        run(a.source, a)
    else:
        print("use --inspect, --source <name> or --source all")
    # Everything is written by now. Exit hard: dataset streams abandoned at the budget still
    # have background threads, and a normal shutdown crashes on them (PyGILState_Release).
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
