"""Paired comparison of two EvalPlus runs: which problems each one fixed or broke.

Exact McNemar test on the problems where the two runs disagree: p = probability of a
split at least this lopsided if both methods were equally good.
"""
import argparse
import json
from math import comb


def statuses(path):
    """task_id -> (base_pass, plus_pass); handles old and new EvalPlus result formats."""
    ev = json.load(open(path))["eval"]
    out = {}
    for task, r in ev.items():
        r = r[0] if isinstance(r, list) else r
        if "base_status" in r:
            base = r["base_status"] == "pass"
            plus = base and r.get("plus_status") == "pass"
        else:  # older format: {"base": [[status, ...]], "plus": [[status, ...]]}
            base = r["base"][0][0] == "success"
            plus = base and r["plus"][0][0] == "success"
        out[task] = (base, plus)
    return out


def mcnemar(b, c):
    n, k = b + c, min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", help="baseline _eval_results.json (e.g. greedy)")
    ap.add_argument("b", help="new method _eval_results.json (e.g. lookahead)")
    args = ap.parse_args()
    A, B = statuses(args.a), statuses(args.b)
    tasks = sorted(set(A) & set(B))
    for i, name in enumerate(("base", "plus")):
        fixed = [t for t in tasks if not A[t][i] and B[t][i]]
        broke = [t for t in tasks if A[t][i] and not B[t][i]]
        pa = sum(A[t][i] for t in tasks) / len(tasks)
        pb = sum(B[t][i] for t in tasks) / len(tasks)
        print(f"\n{name}: {pa:.3f} -> {pb:.3f}   fixed {len(fixed)}, broke {len(broke)}   "
              f"exact McNemar p = {mcnemar(len(fixed), len(broke)):.4f}")
        print(f"  fixed: {' '.join(t.split('/')[-1] for t in fixed)}")
        print(f"  broke: {' '.join(t.split('/')[-1] for t in broke)}")


if __name__ == "__main__":
    main()
