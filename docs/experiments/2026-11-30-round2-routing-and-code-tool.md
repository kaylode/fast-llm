# Round 2: model routing + Python math tool vs. the scored settings

**Question:** does routing with the model and adding the Python math tool improve
the round-2 (vLLM) pipeline over the settings that were scored in the competition?

**Answer on this run:** no clear accuracy effect, at 2.7× the inference time. The two
judges disagree on the direction (Qwen2.5-7B: 0.57 → 0.56; gemma-3-4b-it: 0.55 → 0.60),
which is within noise for 100 questions. The extra time comes from the classification
and code-generation passes.

## Setup

| | A: scored settings | B: new defaults |
|---|---|---|
| Routing | dataset label (`FASTLLM_ROUTING_MODE=label`) | model classifies each question (`llm`) |
| Python math tool | off (`FASTLLM_USE_PYTHON_CODE=0`) | on (`--allow-code-exec`) |

Shared settings:
- Model: Qwen3-4B → GGUF Q4_K_M (vendored `convert_hf_to_gguf` + `llamafile-quantize`).
- Engine: vLLM 0.8.5.post1, V0 engine (`VLLM_USE_V1=0`), `kv_cache_dtype=fp8_e5m2`.
- Data: `data/final/questions_1611.csv`, 100 questions (30 algebra, 30 geography,
  30 history, 5 general, 5 science).
- Hardware: one NVIDIA A100-SXM4-80GB, shared with other users' processes.
- Judge: `Qwen/Qwen2.5-7B-Instruct` through `fastllm evaluate --judge hf:...`.

## Results

| | A: scored | B: llm routing + code |
|---|---|---|
| **Judged accuracy (Qwen2.5-7B-Instruct)** | **0.57** | **0.56** |
| **Judged accuracy (gemma-3-4b-it, the team's judge model)** | **0.55** | **0.60** |
| algebra / geography / history | 0.80 / 0.53 / 0.33 | 0.77 / 0.53 / 0.33 |
| general / science | 1.00 / 0.40 | 1.00 / 0.40 |
| Rule-based accuracy (exact match + math-verify) | 0.20 | 0.07 |
| Routing accuracy | n/a (label) | 0.81 |
| Inference time (100 questions) | 47.2 s | 127.6 s |
| Output tokens (incl. routing + code) | 8,027 | 16,215 |
| Output tokens/s | 170 | 127 |

Where the differences come from:
- **Routing:** math 30/30 and history 29/30 routed correctly; geography only 18/30
  (9 went to history). The 12 misrouted geography questions scored the same in A
  and B (6/12), because the geography and history prompts differ only in the persona line.
- **Math tool:** solved 23–24 of the 34 math-routed questions. On those, the judge
  accepted 22 (A: 21 on the same questions). The rest fell back to the math prompt.
  Net algebra moved 0.80 → 0.77.
- **Rule-based scoring is not usable for this comparison.** The code tool prints
  values ("Jane's mean score is: 93.0") instead of the multiple-choice letter the
  gold answers use ("B. 93"), so strict matching marks correct answers wrong. Strict
  matching also undercounts A (history 0.03 vs 0.33 judged).

## Caveats

- 100 questions and one run each: differences of 1–3 points are noise.
- Two judges were used: Qwen2.5-7B-Instruct (same family as the answering model), and,
  after access was granted, gemma-3-4b-it (the team's judge model). Both run through the HF
  judge prompt, not the team's SGLang structured judge.
- **Not the competition environment:**
  - The A100 lacks fp8 E4M3, so the KV cache is `fp8_e5m2`, not the submitted `fp8`.
  - vLLM 0.8.5's V1 engine rejects fp8 KV caches, hence V0. The team used a newer vLLM.
  - That vLLM needs transformers 4.51, which cannot read Qwen3 configs from GGUF, so
    the config is read from the exported HF checkpoint (`hf_config_path`).

## Bugs found by this run (fixed)

- The vendored `gguf-py` is newer than PyPI `gguf==0.17.1`, despite claiming that
  version. Replacing it broke the GGUF export. Restored as `gguf_vendored`.
- `from_pretrained(dtype=...)` needs transformers ≥ 4.56. A shim picks `torch_dtype=` on older versions.
- llamafile tools are APE binaries; hosts with a WINE binfmt handler refuse to run
  them. They are now launched through `sh`.
- Qwen3 + constrained-choice routing collapsed to "chinese" for 99/100 questions,
  because the reply's empty `<think></think>` block is forbidden under constrained
  decoding. Fixed by `enable_thinking=False` in the routing/code prompts (routing
  accuracy 0.01 → 0.81).

## Possible next steps

- Make the code tool answer in the question's format: append the printed value to
  the math prompt, or ask the model to pick the option letter given the computed value.
- Route only between prompts that actually differ (math vs. everything else), or skip
  routing when the label is available. Classification costs a full extra pass.
- Re-run on Hopper/Ada hardware with the submitted `fp8` KV cache and a current vLLM.

## Reproduce

```bash
export CUDA_VISIBLE_DEVICES=0 VLLM_USE_V1=0 FASTLLM_KV_CACHE_DTYPE=fp8_e5m2
FASTLLM_ROUTING_MODE=label FASTLLM_USE_PYTHON_CODE=0 \
  fastllm benchmark --pipeline round2-vllm --data final/questions_1611.csv --name r2-A-scored
fastllm benchmark --pipeline round2-vllm --allow-code-exec --data final/questions_1611.csv --name r2-B
for r in r2-A-scored r2-B; do
  fastllm evaluate --predictions results/$r/predictions.jsonl --data final/questions_1611.csv \
    --judge hf:Qwen/Qwen2.5-7B-Instruct --judge-max-tokens 200 --evaluate-routing --name $r-judged
done
```

## Follow-up: multiple-choice matching for the math tool (run C)

The code tool printed values ("Jane's mean score is: 93.0") where gold answers name the
option ("B. 93"). `fastllm.tools.answer_format.match_choice` now maps the printed value to
the single option it equals; with zero or several matches, the question falls back to the
math prompt. Run C = B + matching, from `configs/experiments/round2-gpu-routing-code.yaml`
(`fastllm run`), same machine and data.

| | A: scored | B: routing + code | C: B + choice matching |
|---|---|---|---|
| Judged accuracy (gemma-3-4b-it) | 0.55 | 0.60 | 0.59 |
| Judged accuracy (Qwen2.5-7B) | 0.57 | 0.56 | 0.56 |
| Rule-based accuracy (algebra) | 0.20 (0.37) | 0.07 (0.03) | 0.12 (0.20) |
| Inference time | 47 s | 128 s | 94 s |

- **The mapping is accurate but rarely needed here:** 6 tool answers were mapped to an
  option, and all 6 letters equal the gold letter; 2 had no unique match and fell back.
  Most math questions in this dev set come from the open-ended algebra source, so few are
  multiple choice.
- **Rule-based scoring recovers:** algebra goes from 0.03 to 0.20, since answers now carry
  the option string. Judged accuracy is unchanged within noise: the judges already
  accepted correct values.
- **Conclusion unchanged:** on this set, routing plus the tool doesn't beat the scored
  settings and costs about 2× the time. The matching matters more for multiple-choice-heavy
  sets such as `final/samples/questions_500s_*` (134 of 155 math questions there are
  multiple choice).
