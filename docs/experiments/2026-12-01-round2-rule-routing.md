# Round 2: rule-based routing vs model routing vs the scored settings

**Question:** model routing put only 88% of questions on the right prompt and cost a full
generation pass. Does a rule-based router (no model call), with the Python math tool and
multiple-choice matching, do better?

**Answer:** the rules route far better (97–99% vs 88%) and save a third of the time of model
routing, but **accuracy does not improve**. Pooled over 1,000 questions, the rules
configuration scores the same as the scored settings (Gemma 0.497 vs 0.495; Qwen 0.473 vs
0.473), and no pair of configurations differs significantly. Routing was not the bottleneck.

## Router accuracy (offline, no model)

`scripts/eval_router.py`; share of questions sent to the right prompt (math / Chinese / everything else):

| Set | Rules | Notes |
|---|---|---|
| `final/questions_1611.csv` (used for tuning) | 0.990 | |
| 500-sample #42 (used for tuning) | 0.988 | model routing on the same set: **0.884** |
| 500-sample #123 (held out) | 0.978 | model routing on the same set: **0.888** |
| 500-sample #456 (held out) | 0.974 | |
| `all_questions.csv`, 68,238 questions (held out) | 0.979 | Chinese 839/839; math recall 95% |

## End-to-end runs (A100, same stack as the other round-2 experiments)

| | A: scored (label routing) | C: model routing + tool + matching | D: rules + tool + matching |
|---|---|---|---|
| **Sample #42**: judged accuracy (gemma / Qwen) | 0.528 / 0.498 | **0.546 / 0.518** | 0.538 / 0.496 |
| algebra (gemma / Qwen) | 0.76 / 0.72 | 0.78 / 0.77 | **0.82 / 0.79** |
| inference time | **128 s** | 395 s | 273 s |
| **Sample #123**: judged accuracy (gemma / Qwen) | 0.462 / **0.448** | **0.480** / 0.444 | 0.456 / 0.450 |
| algebra (gemma / Qwen) | 0.73 / 0.69 | 0.75 / 0.68 | **0.75 / 0.74** |
| inference time | **146 s** | 433 s | 280 s |
| Route accuracy (#123) | – (labels) | 0.888 | **0.978** |

Pooled, paired (1,000 questions, McNemar):

| Judge | A → D | C → D | A → C |
|---|---|---|---|
| gemma-3-4b-it | 0.495 → 0.497, net +2 (p = 0.93) | 0.513 → 0.497, net −16 (p = 0.14) | 0.495 → 0.513, net +18 (p = 0.12) |
| Qwen2.5-7B | 0.473 → 0.473, net 0 (p = 1.00) | 0.481 → 0.473, net −8 (p = 0.45) | 0.473 → 0.481, net +8 (p = 0.42) |

## What it shows

- **Better routing helps only math.** With the rules, every math question reaches the math
  prompt and the Python tool, and algebra is the best of the three configurations on both
  samples (up to +7 points over the scored run). Elsewhere the rules give no gain.
- **The history and geography persona prompts may matter a little.** The rules send history and
  geography to the general prompt ("You are ChatGPT…") instead of "You are History/Geography
  Expert…". History drops on sample #123 (85 → 78 of 125, gemma) but not on #42 (94 → 93).
  That's inconclusive; a 4-way rule router would test it.
- **The Chinese questions are close to unanswerable as stored.** They come from CMRC, a
  reading-comprehension set, with the passages removed. For example "张孝骞在业内被冠以什么样的美誉？"
  expects a span from a text the model never sees. Every configuration scores 0.10–0.21 there.
  This is a data problem, not a routing one.
- **Cost:** rules remove the routing pass, so D takes about 2× the scored run's time, against
  about 3× for model routing. The remaining overhead is the math tool's code-generation pass.

## Conclusion

On this model and these questions, **the submitted configuration (A) remains the best
accuracy-per-second choice**. If the math tool is used, use **rules** routing rather than model
routing: same accuracy, a third less time, and no misrouted Chinese or geography questions.
Defaults stay as submitted.

## Reproduce

```bash
for S in 42 123; do D=final/samples/questions_500s_2211_$S.csv
  fastllm run configs/experiments/round2-gpu.yaml              --data $D --name s$S-A
  fastllm run configs/experiments/round2-gpu-routing-code.yaml --data $D --name s$S-C
  fastllm run configs/experiments/round2-gpu-rules-code.yaml   --data $D --name s$S-D
done
python scripts/eval_router.py final/samples/questions_500s_2211_{42,123,456}.csv data/all_questions.csv
```
