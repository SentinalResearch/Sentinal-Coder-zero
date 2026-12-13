# Sentinal-Coder

A looped mixture-of-experts code model (1.46B parameters), built from **Qwen2.5-Coder-1.5B** by weight
transplant, then made to run with **3 or 4 of its 8 active experts** instead of all 8 — and recovered
with a short distillation run. Everything here (model, engine, Triton kernels, training and eval
scripts) is our own code on top of unmodified PyTorch / transformers / Triton / torchao / EvalPlus.
Hardware: 2 × RTX 5060 Ti 16 GB.

> **Status (2026-12-13):** a 20M-token recovery pilot roughly **doubled** HumanEval/MBPP at k=3 and k=4
> and *raised* FIM exact-match. The long 300M-token run has not started. Open issues are listed under
> [Caveats](#caveats-read-before-trusting-the-numbers).

## Architecture

`prelude (2 dense) → looped MoE core (12 layers × 2 loops) → coda (2 dense) → LM head`, plus an exit gate,
an MTP head and an (optional) planner/drafter. See `configs/` and `sentinal/model/`.

| | |
|---|---|
| width / heads | 1536, 12 heads, 2 KV heads, head dim 128 |
| core MoE | 16 experts × hidden 1120 per layer, **top-8 = full strength**, no shared expert |
| loops | 2, with their own attention per loop (`attn_per_loop`) |
| depth | 28 layer passes — the donor's depth; ~1.46B parameters, the donor's size |
| vocab | 49,152 (trimmed from the donor's) |

Top-8 of 16 experts × 1120 = 8960 = the donor's dense FFN width, so **at k=8 the model is the donor in a
different shape** and cannot beat it by construction. The point of the design is to run fewer experts
per token (k=4 is half the FFN compute, k=3 is 37.5%); attention cost is unchanged.

## The story

1. **Transplant (M0–M5).** Donor → our shape: vocabulary trim, width basis, per-loop attention, dense
   FFN split into 16 experts, one-to-one loops. Output: `c0w-day0` (dense behaviour preserved).
2. **Engine and kernels.** KV-cache reference decoder, CUDA-graph decode, Triton kernels for MoE decode,
   flash-decoding attention and fused norm+projection; later TEAL sparse-activation kernels.
3. **First distillation attempts** (`kdA/B/C`). Their FIM exact-match came out at 34–44% against 67% for the
   dense `c0w-day0` (stored samples from an earlier harness run; the k used is not recorded here, so treat the
   comparison as indicative).
4. **Rebuilt experts (`c0w-rebuilt`).** Experts re-grouped with a "helper" expert so that low k keeps the
   important computation. Full strength (k=8) is close to the donor (FIM 67.6% here vs 69.1% for Qwen2.5-Coder-1.5B in our earlier harness); k=3/4 is damaged.
5. **Training-free imitation (`scripts/imitate_topk.py`).** Ridge refit of expert `down` weights so top-k
   mimics all 8 experts. Large gain at the k it is fitted for, none at other k. A router refit (`--router`)
   was tried and **adds nothing measurable** (see below).
6. **Recovery training.** Fetched ~9.35B tokens of code/web text (`scripts/fetch_corpus.py`), built a
   decontaminated, FIM-packed corpus (`scripts/build_corpus.py`), cached the full-strength teacher's
   top-64 log-probs (`train_recover.py --build-cache`), and trained experts + router only against it.
   A 20M-token pilot per arm is done; this README reports it.

## Results

All scores are greedy pass@1 % from our engine (`GraphEngine`, `scripts/eval_rebuilt.sh`), EvalPlus
HumanEval (164) and MBPP (378), base / plus. FIM = HumanEval single-line infilling exact match
(1033 problems), same engine. Engine and legacy generators differ at bf16-noise level — **compare only
engine numbers with engine numbers.**

### Benchmarks

| Model | k | HumanEval | MBPP | FIM EM |
|---|---|---|---|---|
| `c0w-rebuilt` (ceiling, all experts) | 8 | 39.6 / 34.1 | 48.1 / 41.3 | 67.6 |
| `c0w-rebuilt` | 4 | 7.9 / 6.7 | 9.3 / 7.9 | 31.8 |
| imitation, no router | 4 | 10.4 / 9.1 | 18.5 / 14.3 | 51.3 |
| **pilot, 20M tokens** | 4 | **17.7 / 15.9** | **37.6 / 31.5** | **60.4** |
| `c0w-rebuilt` | 3 | 3.0 / 1.8 | 1.1 / 1.1 | 15.9 |
| imitation v1 | 3 | 7.3 / 7.3 | 9.5 / 7.7 | 42.0 |
| **pilot, 20M tokens** | 3 | **17.7 / 15.2** | **32.8 / 26.7** | **56.4** |

Recovery in-run eval on 128 held-out chunks (against the k=8 teacher):

| | start agreement / KL / CE | end agreement / KL / CE |
|---|---|---|
| k=4 | 0.740 / 0.571 / 2.044 | 0.799 / 0.347 / 1.769 |
| k=3 | 0.703 / 0.732 / 2.194 | 0.777 / 0.423 / 1.836 |

*Agreement* = same top-1 token as the teacher; *KL* = divergence from the teacher's top-64 distribution;
*CE* = cross-entropy on the true next token.

### Significance (exact McNemar, paired per problem)

| Comparison | Benchmark | fixed / broke | p |
|---|---|---|---|
| k=4 imitation → pilot | HE base / MBPP base / FIM | 14/2, 90/18, 129/35 | 0.004, <1e-4, 7e-14 |
| k=3 imitation → pilot | HE base / MBPP base / FIM | 18/1, 99/11, 194/45 | 1e-4, <1e-4, 3e-23 |
| k=4 `rebuilt` → imitation (router) | HE / MBPP base | 9/1, 39/12 | 0.022, 0.0002 |
| k=4 imitation: router vs none | HE / MBPP base | 6/2, 17/25 | 0.29, 0.28 (no difference) |

Share of the gap to the k=8 ceiling closed by the pilot (vs `c0w-rebuilt` at the same k):
k=4 — HE 31%, MBPP 73%, FIM 80%; k=3 — HE 40%, MBPP 67%, FIM 78%. HumanEval is the weakest part.

## What we learned

- **Imitation helps only at the k it was fitted for** and the router refit adds nothing (k=3 and k=4).
- **FIM did not collapse** in the pilot — it rose 9 points at k=4 and 14 at k=3 over the imitation starts.
- **TEAL activation sparsity at 30% costs accuracy** (k=3 imitation: HE 7.3 → 4.9–6.1, MBPP 9.5 → 6.1–6.9);
  the sparse kernels give 1.4–2.6× on large matrices at 40–70% sparsity but are not on by default.
- **Training speed.** The MoE backward was 88% of the backward pass: stacked expert weights read as
  `W[e]` make autograd build a full-stack zero tensor per expert call. Splitting with `unbind(0)` once per
  call and sorting tokens by expert cut the step from 1.60k → 2.92k tok/s (batch 1) and 3.3k → 4.0k (batch 4)
  with identical outputs and gradients. Raising the batch to 4–6 is the other lever; a grouped GEMM measured no faster than the fixed loop at these shapes, and fp8 / MPS were judged not worth it
  from the model's size and GPU utilisation (not benchmarked).
- **Teacher cache** (top-64 log-probs of the k=8 model on 300M tokens, 77 GB) runs at ~10.9k tok/s per GPU
  (3.8 h on two GPUs), so recovery runs need no live teacher.

## Caveats (read before trusting the numbers)

- **No vanilla baseline.** Nothing here shows the architecture beats a standard dense model at equal
  compute and tokens. The gains are *recovery* of damage caused by conversion and sparsification. The fair test is a
  dense Qwen with its FFN pruned/distilled to the same active width and given the same recovery training. Not built.
- **Corpus mix is skewed.** The pilot sampled every 16th raw shard with at least one per source, so the
  small synthetic sources are over-weighted 3.6–5.3× (`opc_annealing` ≈ 19% of tokens vs 4% in the full corpus; Stack
  Python 42% vs 53%). The synthetic QA/snippet data resembles MBPP-style tasks, so the MBPP gain may be partly
  a mix effect. **A proportional-mix control has not been run.**
- **Single seed, one pilot per arm, 20M tokens.** HumanEval has only 164 problems; the pilot gains are far
  beyond its noise, but small differences between arms are not meaningful.
- **Speculative decoding is not wired in.** There are trained drafter heads (`c0w-plan-day0`), an unused MTP head,
  and an offline acceptance/speedup estimator (`scripts/draft_accept.py`), but no draft-and-verify decode loop and no
  measured speedup.
- **Generators differ.** The legacy full-forward generator and the KV-cache engine disagree at bf16-noise
  level (top-1 agreement ~85–95% on a real checkpoint); the k=8 legacy numbers (36.0/32.3, 47.9/40.7) vs engine
  (39.6/34.1, 48.1/41.3) show this.
- Benchmarks are decontaminated by 13-gram overlap in the new corpus; earlier checkpoints were not trained on it.

## Reproduce

```bash
source scripts/env.sh
# 1. corpus (every 16th raw shard ≈ 0.9B tokens, ~6 min)
python scripts/build_corpus.py --raw /data/corpus_v1/raw_sub --out /data/corpus_v1/packed
# 2. teacher cache from the full-strength model, one process per GPU (~3.8 h for 300M tokens)
CUDA_VISIBLE_DEVICES=0 python scripts/train_recover.py --build-cache --teacher /data/checkpoints/c0w-rebuilt \
  --init /data/checkpoints/c0w-rebuilt --corpus /data/corpus_v1/packed --teacher-cache /data/kd/rebuilt_top64 \
  --cache-tokens 300e6 --eval-chunks 128 --part 0 --parts 2 --device cuda:0   # and --part 1 on the other GPU
# 3. recovery pilot (k=4; use c0w-imitate-k3-c05 with k=3 for the other arm)
python scripts/train_recover.py --init /data/checkpoints/c0w-imitate2-k4-norouter --teacher /data/checkpoints/c0w-rebuilt \
  --teacher-cache /data/kd/rebuilt_top64 --corpus /data/corpus_v1/packed --out /data/checkpoints/r1p-k4 \
  --sparsity '' --start-k 4 --final-k 4 --train moe --batch 4 --accum 1 --tokens 20e6 --eval-chunks 128 --eval-every 500
# 4. EvalPlus, both GPUs, then paired tests
CONFIGS=4 CK=/data/checkpoints/r1p-k4/final OUT=/data/evalplus/eng-r1p-k4 bash scripts/eval_rebuilt.sh
python scripts/compare_evalplus.py <baseline_eval_results.json> <new_eval_results.json>
```

`train_recover.py` has no resume support yet — a crash loses the run.

## Next

1. Proportional-mix control: rebuild the corpus in proportion to the full corpus, cache ~25M tokens (~5 GB, ~35 min),
   rerun the pilot (~80 min) and compare MBPP/HumanEval/FIM. Do this before any long run, because a different corpus
   invalidates the teacher cache.
2. Add resume to `train_recover.py`, then the 300M-token run with checkpoints and EvalPlus at 100M / 200M / 300M.
3. Equal-compute dense baseline (the missing control for the architecture claim).
4. Optional: speculative decoding with a sparse drafter (agreement 0.78–0.80 suggests it is worth measuring).
