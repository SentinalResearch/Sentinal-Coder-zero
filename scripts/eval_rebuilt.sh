#!/usr/bin/env bash
# c0w-rebuilt at several expert counts (+ TEAL): greedy generation, EvalPlus scoring, summary.
# GPU 0 runs HumanEval, GPU 1 runs MBPP, in parallel.
#   bash scripts/eval_rebuilt.sh            # full run: generate + score + summary
#   SMOKE=1 bash scripts/eval_rebuilt.sh    # 3 problems per config, no scoring
set -u
cd "$(dirname "$0")/.."                                   # repo root

TOK=${TOK:-storage/transplant/Qwen2.5-Coder-1.5B-vocab49152/tokenizer.json}
CK=${CK:-/data/checkpoints/c0w-rebuilt}
OUT=${OUT:-/data/evalplus/rebuilt}
LIMIT=""
if [ "${SMOKE:-0}" = "1" ]; then LIMIT="--limit 3"; OUT="${OUT}-smoke"; fi
CONFIGS=("3" "2" "4" "8" "3:teal")    # experts per token (helper included); 3:teal = run 2's start
TEAL="qkv=0.3,gu=0.3,down=0.3"

[ -f "$TOK" ] || { echo "tokenizer not found: $TOK"; exit 1; }
mkdir -p "$OUT"

# ---------------------------------------------------------------- 1. generate
run_dataset() {                        # $1 = dataset, $2 = device
  local ds=$1 dev=$2
  for cfg in "${CONFIGS[@]}"; do
    local e=${cfg%%:*} teal=""
    [[ $cfg == *:teal ]] && teal="$TEAL"
    local log="$OUT/log_${ds}_e${e}${teal:+_teal}.txt"
    echo "[$ds on $dev] experts=$e teal=${teal:-off}  (log: $log)"
    SENTINAL_SPARSITY="$teal" python scripts/gen_lookahead.py --ckpt "$CK" --tokenizer "$TOK" \
      --dataset "$ds" --mode greedy --top-k "$e" --device "$dev" --out-dir "$OUT" $LIMIT \
      > "$log" 2>&1 || echo "[$ds] FAILED experts=$e teal=${teal:-off}: see $log"
  done
  echo "[$ds on $dev] generation finished"
}

run_dataset humaneval cuda:0 &
run_dataset mbpp cuda:1 &
wait
echo "generation done -> $OUT"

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

# ---------------------------------------------------------------- 2. score + summary
cd "$OUT"
SUMMARY="$OUT/summary.txt"
printf "%-60s %8s %8s\n" "config" "base" "plus" | tee "$SUMMARY"
for f in *_s0of1.jsonl; do
  ds=${f%%_*}
  name=${f%_s0of1.jsonl}
  res=$(docker run --rm -u "$(id -u):$(id -g)" -e HOME=/app -v "$(pwd)":/app ganler/evalplus:latest \
        evalplus.evaluate --dataset "$ds" --samples "/app/$f" 2>&1)
  scores=($(echo "$res" | grep -oP 'pass@1:\s*\K[0-9.]+'))
  printf "%-60s %8s %8s\n" "$name" "${scores[0]:-ERR}" "${scores[1]:-ERR}" | tee -a "$SUMMARY"
done
echo; echo "summary saved to $SUMMARY"
