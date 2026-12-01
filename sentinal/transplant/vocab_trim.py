"""Trim a byte-level BPE tokenizer (Qwen/GPT-2 style) to the tokens Python actually uses.

Guarantees:
- Lossless: all 256 byte tokens are kept, so any text still encodes.
- Merge-closed: a kept token keeps the tokens it is merged from, so its merge can still fire.
- Special tokens (FIM, end-of-text, ...) are kept with their exact strings.
Output: a new tokenizer.json and kept_old_ids (new id i = old id kept_old_ids[i]),
used to slice the donor's embedding rows.
"""

from __future__ import annotations

import copy
import json
from collections import Counter
from pathlib import Path

import torch
from tokenizers import Tokenizer


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte -> printable-character table used by byte-level BPE vocabularies."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def count_tokens(tokenizer: Tokenizer, texts: list[str], batch: int = 256) -> Counter:
    counts: Counter = Counter()
    for i in range(0, len(texts), batch):
        for enc in tokenizer.encode_batch(texts[i : i + batch], add_special_tokens=False):
            counts.update(enc.ids)
    return counts


def _parse_merges(merges: list) -> tuple[list[tuple[str, str]], bool]:
    as_strings = bool(merges) and isinstance(merges[0], str)
    pairs = [tuple(m.split(" ", 1)) if as_strings else tuple(m) for m in merges]
    return pairs, as_strings


def plan_trim(tok_json: dict, counts: Counter, target_size: int) -> tuple[dict, list[int]]:
    """Return (new tokenizer JSON, kept_old_ids) with len(kept_old_ids) <= target_size."""
    model = tok_json["model"]
    assert model["type"] == "BPE", "only BPE tokenizers are supported"
    vocab: dict[str, int] = model["vocab"]
    merges, as_strings = _parse_merges(model["merges"])
    added = sorted(tok_json.get("added_tokens", []), key=lambda a: a["id"])
    added_ids = {a["id"] for a in added}
    id2tok = {i: t for t, i in vocab.items()}

    parents: dict[str, tuple[str, str]] = {}
    for a, b in merges:
        parents.setdefault(a + b, (a, b))  # the merge that first creates each token

    byte_chars = set(bytes_to_unicode().values())
    kept: set[str] = {t for t in vocab if len(t) == 1 and t in byte_chars}
    assert len(kept) == 256, f"expected 256 byte tokens, found {len(kept)}"

    budget = target_size - len(added)
    ranked = sorted((i for i in id2tok if i not in added_ids), key=lambda i: -counts.get(i, 0))

    for i in ranked:
        if len(kept) >= budget:
            break
        new, stack = set(), [id2tok[i]]
        while stack:  # token + all its merge ancestors
            t = stack.pop()
            if t in kept or t in new:
                continue
            new.add(t)
            if t in parents:
                stack.extend(parents[t])
        if len(kept) + len(new) <= budget:
            kept |= new

    kept_ordered = sorted(kept, key=lambda t: vocab[t])  # keep the original order
    new_vocab = {t: n for n, t in enumerate(kept_ordered)}
    kept_old_ids = [vocab[t] for t in kept_ordered]
    new_merges = [(a, b) for a, b in merges if (a + b) in kept and parents[a + b] == (a, b)]

    old_to_new = {old: n for n, old in enumerate(kept_old_ids)}
    for a in added:
        old_to_new[a["id"]] = len(kept_old_ids)
        kept_old_ids.append(a["id"])

    new_json = copy.deepcopy(tok_json)
    new_json["model"]["vocab"] = new_vocab
    new_json["model"]["merges"] = (
        [f"{a} {b}" for a, b in new_merges] if as_strings else [[a, b] for a, b in new_merges]
    )
    for a in new_json.get("added_tokens", []):
        a["id"] = old_to_new[a["id"]]
    _remap_post_processor(new_json.get("post_processor"), old_to_new)
    return new_json, kept_old_ids


def _remap_post_processor(pp, old_to_new: dict[int, int]) -> None:
    """TemplateProcessing stores special-token ids; remap them if present."""
    if not pp:
        return
    for proc in pp.get("processors", [pp]):
        for spec in (proc.get("special_tokens") or {}).values():
            spec["ids"] = [old_to_new[i] for i in spec.get("ids", [])]


def trim_embeddings(weight: torch.Tensor, kept_old_ids: list[int]) -> torch.Tensor:
    """Rows of the donor embedding (and tied LM head) for the kept tokens, in new-id order."""
    return weight[torch.tensor(kept_old_ids, device=weight.device)].clone()


def save_trim(out_dir: Path, new_json: dict, kept_old_ids: list[int], report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tokenizer.json").write_text(json.dumps(new_json, ensure_ascii=False))
    torch.save(torch.tensor(kept_old_ids), out_dir / "kept_old_ids.pt")
    (out_dir / "trim_report.json").write_text(json.dumps(report, indent=2))
