#!/usr/bin/env bash
# Re-measure round 1 (Llamafile, CPU) against the Hugging Face Transformers baseline (CPU).
#
# Both pipelines use the same model (Qwen/Qwen3-4B), the same questions and CPU only.
# Round 1 runs as submitted (label routing, Python math tool, Q5_K_M, 2 llamafile servers),
# except that its thread counts are scaled to this machine. Both runs are then judged by
# the same LLM judge (on GPU if available), and a comparison table is printed.
#
# Usage:  scripts/measure_round1_cpu.sh            (all options are environment variables)
#   DATA=final/questions_1611.csv  LIMIT=100  THREADS=$(nproc)
#   JUDGE=hf:Qwen/Qwen2.5-7B-Instruct  JUDGE_GPU=0  OUT=results/round1-cpu-<timestamp>
#   SKIP_BASELINE=1 (skip the HF run)   HF_BATCH_SIZE=32  HF_MAX_NEW_TOKENS=100
#   REQUEST_TIMEOUT=1800 (round-1 per-request timeout; submitted 120)  WARMUP_SAMPLES=2
set -euo pipefail
cd "$(dirname "$0")/.."

DATA="${DATA:-final/questions_1611.csv}"
LIMIT="${LIMIT:-100}"
THREADS="${THREADS:-$(nproc)}"
JUDGE="${JUDGE:-hf:Qwen/Qwen2.5-7B-Instruct}"
JUDGE_GPU="${JUDGE_GPU:-0}"
OUT="${OUT:-results/round1-cpu-$(date +%Y%m%d-%H%M%S)}"
FASTLLM="${FASTLLM:-uv run --no-sync fastllm}"
mkdir -p "$OUT"

# Round 1 starts two llamafile servers (ports 1234, 1235): split the threads between them.
PER_INSTANCE=$(( THREADS / 2 > 0 ? THREADS / 2 : 1 ))
export FASTLLM_LLAMAFILE_FLAGS="--server --nobrowser --parallel 3 --threads-batch $PER_INSTANCE --threads $PER_INSTANCE --host localhost --temp 1.0 -to 1800 -cb -c 8096 -b 2048 --verbose --flash-attn --mlock --gpu disable"

echo "== Round 1 CPU measurement: $LIMIT questions from $DATA, $THREADS threads -> $OUT"

if [ "${SKIP_BASELINE:-0}" != "1" ]; then
  echo "== [1/4] HF Transformers baseline (CPU, Qwen3-4B)"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS="$THREADS" MODEL_NAME=Qwen/Qwen3-4B USE_GPU=0 \
  BATCH_SIZE="${HF_BATCH_SIZE:-32}" MAX_NEW_TOKENS="${HF_MAX_NEW_TOKENS:-100}" \
    $FASTLLM benchmark --pipeline hf-baseline --data "$DATA" --limit "$LIMIT" \
      --results-dir "$OUT" --name hf-baseline-cpu
fi

echo "== [2/4] Round 1: Llamafile (CPU, as submitted)"
# The submitted 120 s request timeout assumes the 16-core competition machine; on smaller
# machines math requests (code generation + answer) take longer and would fail.
CUDA_VISIBLE_DEVICES="" FASTLLM_LOG_DIR="$OUT/logs" \
FASTLLM_REQUEST_TIMEOUT="${REQUEST_TIMEOUT:-1800}" FASTLLM_WARMUP_SAMPLES="${WARMUP_SAMPLES:-2}" \
  $FASTLLM benchmark --pipeline round1-llamafile --allow-code-exec --data "$DATA" --limit "$LIMIT" \
    --results-dir "$OUT" --name round1-llamafile-cpu

echo "== [3/4] Judging both runs with $JUDGE"
for run in hf-baseline-cpu round1-llamafile-cpu; do
  [ -f "$OUT/$run/predictions.jsonl" ] || continue
  elapsed=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['execution_time'])" "$OUT/$run/metrics.json")
  CUDA_VISIBLE_DEVICES="$JUDGE_GPU" $FASTLLM evaluate --predictions "$OUT/$run/predictions.jsonl" \
    --data "$DATA" --limit "$LIMIT" --elapsed "$elapsed" --judge "$JUDGE" --judge-max-tokens 200 \
    --results-dir "$OUT" --name "$run-judged" >/dev/null
done

echo "== [4/4] Comparison"
python3 scripts/compare_runs.py "$OUT/hf-baseline-cpu" "$OUT/round1-llamafile-cpu" | tee "$OUT/comparison.md"
