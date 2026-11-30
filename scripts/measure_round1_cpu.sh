#!/usr/bin/env bash
# Re-measure round 1 (Llamafile, CPU) against the Hugging Face Transformers baseline (CPU).
#
# Both sides are experiment configs, so every setting is in a reviewable file:
#   configs/experiments/hf-baseline-cpu.yaml   (Qwen3-4B, transformers, batch 32)
#   configs/experiments/round1-cpu.yaml        (round 1 as submitted; thread counts scaled)
# Edit those files for your machine (threads, llamafile flags, judges), then run:
#
#   scripts/measure_round1_cpu.sh            # or: make measure-round1
#   TAG=mybox LIMIT=20 scripts/measure_round1_cpu.sh
#
# Results: results/hf-baseline-cpu-$TAG and results/round1-cpu-$TAG (+ -judged-* dirs),
# and the comparison table in results/round1-cpu-$TAG/comparison.md.
set -euo pipefail
cd "$(dirname "$0")/.."

TAG="${TAG:-$(date +%Y%m%d-%H%M%S)}"
FASTLLM="${FASTLLM:-uv run --no-sync fastllm}"
LIMIT_ARG=()
[ -n "${LIMIT:-}" ] && LIMIT_ARG=(--limit "$LIMIT")

$FASTLLM run configs/experiments/hf-baseline-cpu.yaml --name "hf-baseline-cpu-$TAG" "${LIMIT_ARG[@]}"
$FASTLLM run configs/experiments/round1-cpu.yaml --name "round1-cpu-$TAG" "${LIMIT_ARG[@]}"

python3 scripts/compare_runs.py "results/hf-baseline-cpu-$TAG" "results/round1-cpu-$TAG" \
  | tee "results/round1-cpu-$TAG/comparison.md"
