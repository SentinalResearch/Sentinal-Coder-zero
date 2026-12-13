#!/usr/bin/env bash
# c0w-rebuilt at several expert counts (+ TEAL): greedy generation, EvalPlus scoring, summary.
#
# Fast by default:
#   * generation goes through the KV-cache CUDA-graph engine with the Triton kernels, and the
#     sparse TEAL kernels for ":teal" configs (gen_lookahead.py --engine graph)
#   * every (config, dataset) job is split across ALL GPUs (shard i of N on GPU i), so both GPUs
#     finish together; shards are merged before scoring
#   * Docker scoring runs SCORE_JOBS evaluations in parallel
#
#   bash scripts/eval_rebuilt.sh                 # full run: generate + score + summary
#   SMOKE=1 bash scripts/eval_rebuilt.sh         # 3 problems per config and shard, no scoring
#   ENGINE=legacy bash scripts/eval_rebuilt.sh   # old slow generator (model.forward, no cache)
#   GPUS="cuda:0" CONFIGS="3 8" bash scripts/eval_rebuilt.sh
#   SKIP_GEN=1 bash scripts/eval_rebuilt.sh      # re-merge and re-score existing samples
#
# Engine and legacy numbers differ by bf16 noise (a point or two): only compare engine results
# with engine results. Files from the engine are tagged _eng and summarised in summary_graph.txt.
set -u
cd "$(dirname "$0")/.."                                   # repo root

TOK=${TOK:-storage/transplant/Qwen2.5-Coder-1.5B-vocab49152/tokenizer.json}
CK=${CK:-/data/checkpoints/c0w-rebuilt}
OUT=${OUT:-/data/evalplus/rebuilt}
ENGINE=${ENGINE:-graph}                                    # graph | legacy
GPUS=(${GPUS:-cuda:0 cuda:1})
NS=${#GPUS[@]}
SCORE_JOBS=${SCORE_JOBS:-4}
LIMIT=""
if [ "${SMOKE:-0}" = "1" ]; then LIMIT="--limit 3"; OUT="${OUT}-smoke"; fi
CONFIGS=(${CONFIGS:-3 2 4 8 3:teal})   # experts per token (helper included); 3:teal = run 2's start
TEAL="qkv=0.3,gu=0.3,down=0.3"
DATASETS=(humaneval mbpp)

[ -f "$TOK" ] || { echo "tokenizer not found: $TOK"; exit 1; }
if [ ! -f "$CK/config.yaml" ]; then
  echo "checkpoint not found: $CK (no config.yaml). Folders in $(dirname "$CK"):"
  ls -d "$(dirname "$CK")/$(basename "$CK" | cut -c1-8)"* 2>/dev/null | sed 's/^/  /'
  exit 1
fi
mkdir -p "$OUT"

# files of this engine only (the engine tags its files _eng, so the two never mix)
mine() { if [ "$ENGINE" = graph ]; then [[ $1 == *_eng_s* ]]; else [[ $1 != *_eng_s* ]]; fi; }

# ---------------------------------------------------------------- 1. generate
run_shard() {                          # $1 = shard index, $2 = device: that shard of every job
  local i=$1 dev=$2 cfg ds
  for cfg in "${CONFIGS[@]}"; do
    local e=${cfg%%:*} teal=""
    [[ $cfg == *:teal ]] && teal="$TEAL"
    for ds in "${DATASETS[@]}"; do
      local log="$OUT/log_${ds}_e${e}${teal:+_teal}_s${i}of${NS}.txt"
      echo "[$ds shard $i/$NS on $dev] experts=$e teal=${teal:-off} engine=$ENGINE  (log: $log)"
      SENTINAL_SPARSITY="$teal" python scripts/gen_lookahead.py --ckpt "$CK" --tokenizer "$TOK" \
        --dataset "$ds" --mode greedy --top-k "$e" --device "$dev" --out-dir "$OUT" \
        --engine "$ENGINE" --shard "$i" --nshards "$NS" $LIMIT \
        > "$log" 2>&1 || echo "[$ds shard $i] FAILED experts=$e teal=${teal:-off}: see $log"
    done
  done
  echo "[shard $i on $dev] generation finished"
}

if [ "${SKIP_GEN:-0}" != "1" ]; then               # SKIP_GEN=1: only merge + score what exists
  for i in "${!GPUS[@]}"; do run_shard "$i" "${GPUS[$i]}" & done
  wait
  echo "generation done -> $OUT"
  if ! ls "$OUT"/*_s0of${NS}.jsonl >/dev/null 2>&1 && ! ls "$OUT"/*_s0of1.jsonl >/dev/null 2>&1; then
    echo "no samples were written: every job failed, see the logs in $OUT"; exit 1
  fi
fi

# ---------------------------------------------------------------- 2. merge shards
if [ "$NS" -gt 1 ]; then
  for f in "$OUT"/*_s0of${NS}.jsonl; do
    [ -f "$f" ] && mine "$f" || continue
    base=${f%_s0of${NS}.jsonl}; parts=(); ok=1
    for ((i = 0; i < NS; i++)); do
      p="${base}_s${i}of${NS}.jsonl"; if [ -f "$p" ]; then parts+=("$p"); else ok=0; fi
    done
    if [ $ok = 1 ]; then cat "${parts[@]}" > "${base}_s0of1.jsonl"; else echo "missing shard for $base"; fi
  done
fi

if [ "${SMOKE:-0}" = "1" ]; then
  echo; echo "smoke test: last lines of each first solution"
  python - "$OUT" <<'EOF'
import glob, json, sys
for f in sorted(glob.glob(f"{sys.argv[1]}/*_s0of1.jsonl")):
    r = json.loads(open(f).readline())
    print(f"===== {f.split('/')[-1]}\n{r['solution'][-300:]}\n")
EOF
  exit 0
fi

# ---------------------------------------------------------------- 3. score (in parallel) + summary
cd "$OUT"
SUMMARY="$OUT/summary_${ENGINE}.txt"
TMP=$(mktemp -d)
score_one() {                          # $1 = merged samples file -> one line in $TMP
  local f=$1 ds=${1%%_*} name=${1%_s0of1.jsonl}
  [ "$f" -nt "${f%.jsonl}_eval_results.json" ] && rm -f "${f%.jsonl}_eval_results.json"  # stale
  local res scores
  res=$(docker run --rm -u "$(id -u):$(id -g)" -e HOME=/app -v "$(pwd)":/app ganler/evalplus:latest \
        evalplus.evaluate --dataset "$ds" --samples "/app/$f" 2>&1)
  scores=($(echo "$res" | grep -oP 'pass@1:\s*\K[0-9.]+'))
  [ -z "${scores[0]:-}" ] && echo "$res" | tr '\r' '\n' | tail -40 > "$OUT/score_error_$name.txt"
  printf "%-60s %5s %8s %8s\n" "$name" "$(wc -l < "$f")" "${scores[0]:-ERR}" "${scores[1]:-ERR}" > "$TMP/$name"
}
declare -A warm
for f in *_s0of1.jsonl; do
  [ -f "$f" ] && mine "$f" || continue
  ds=${f%%_*}
  if [ -z "${warm[$ds]:-}" ]; then   # first file of a dataset may build its (huge) ground-truth
    warm[$ds]=1; wait; score_one "$f"; continue   # cache: never two of those at once
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$SCORE_JOBS" ]; do sleep 2; done
  score_one "$f" &
done
wait
for r in "$TMP"/*; do                # anything that still failed: once more, one at a time
  [ -f "$r" ] && grep -q ERR "$r" && { n=$(basename "$r"); echo "retrying $n"; score_one "${n}_s0of1.jsonl"; }
done
{ printf "%-60s %5s %8s %8s\n" "config" "n" "base" "plus"; cat "$TMP"/* 2>/dev/null | sort; } | tee "$SUMMARY"
rm -rf "$TMP"
echo; echo "summary saved to $SUMMARY"
