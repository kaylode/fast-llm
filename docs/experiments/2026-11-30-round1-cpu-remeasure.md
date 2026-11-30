# Round 1 on CPU: Llamafile pipeline vs. Hugging Face baseline (re-measured)

The competition-era claims (4.2× throughput, 71% less execution time) were measured
with a logger that counted words instead of tokens, against a baseline that was never
recorded. Those numbers are replaced here by a measurement anyone can re-run:

```bash
make measure-round1            # = scripts/measure_round1_cpu.sh; options in the script header
```

## Result (2026-11-30)

| | HF Transformers baseline | Round 1: Llamafile pipeline |
|---|---|---|
| **Judged accuracy (Qwen2.5-7B-Instruct)** | 0.42 | **0.61** |
| **Judged accuracy (gemma-3-4b-it)** | 0.41 | **0.59** |
| algebra / geography / history | 0.40 / 0.53 / 0.23 | 0.87 / 0.53 / 0.37 |
| **Inference time, 100 questions** | 3,421 s | **2,100 s** |
| **Output tokens/s** | 0.63 | **8.6** |
| Output tokens (mean per answer) | 2,167 (21.7) | 17,990 (179.9) |
| Rule-based accuracy | 0.22 | 0.18 |
| Failed / missing answers | 0 | 0 |

- **Execution time: −39%** (1.63× faster end to end), while writing **8.3× more output**
  (step-by-step math, Python code for math) and scoring **+19 points** of judged accuracy.
- **Output-token throughput: 13.5×.** This figure depends on answer length: the
  baseline's answers are short, so the time-per-question figure is the fairer headline.
- Most of the accuracy gain is algebra (0.40 → 0.87): round 1 reasons step by step
  with up to 384 tokens and solves 13 of 21 code-tool attempts by running Python.
  The baseline is capped at 100 tokens with a "just the answer" prompt.
- Rule-based scoring again under-rates step-by-step answers, which don't
  exact-match the gold option string. Use the judged accuracy.

These are **new figures, not a reproduction** of 4.2× / 71%. The setup differs (below),
and the original baseline is unknown.

## Setup

| | HF baseline | Round 1 |
|---|---|---|
| Model | Qwen/Qwen3-4B, fp32 weights | Qwen/Qwen3-4B → GGUF **Q5_K_M** (as submitted) |
| Engine | `transformers.generate`, batch 32, greedy, ≤ 100 new tokens | 2 llamafile 0.9.3 servers × 3 slots, continuous batching, flash-attn |
| Prompting | one concise system prompt | label-based topic prompts; math: Python tool, then step-by-step fallback |
| Threads | 8 (torch) | 2 × 4 (`--threads 4 --threads-batch 4`, scaled from the submitted 2 × 16) |

Shared settings:
- Data: `data/final/questions_1611.csv`, 100 questions (30 algebra, 30 geography,
  30 history, 5 general, 5 science).
- Hardware: Intel Xeon Silver 4309Y, **8 usable logical CPUs** (4 cores with HT) on a
  shared 32-CPU host, load average 32–51 throughout. GPU hidden (`CUDA_VISIBLE_DEVICES=""`,
  `--gpu disable`).
- Judges: `Qwen/Qwen2.5-7B-Instruct` and `google/gemma-3-4b-it` (the team's judge model),
  both through the HF judge prompt on GPU, after inference. The two agree within 2 points.

Round-1 deviations from the submission, all because this machine is far smaller than
the 16-core competition host:
- thread counts scaled to 4 per server;
- per-request timeout 1,800 s instead of 120 s. At ~7 tokens/s per request, math
  questions need over 100 s, and with 120 s every math question timed out in a probe run;
- 2 warm-up questions instead of 10 (start-up only; not timed).

## Caveats

- The host was shared and heavily loaded, so absolute times are noisy. Re-runs will
  differ; the ratios are more stable than the seconds.
- One run per pipeline; 100 questions.
- The Qwen judge is from the same model family as the answering model; Gemma is not, and agrees.
- Expect much better absolute numbers on a dedicated 16-core machine (the competition
  setting). Set `THREADS=16` (or leave the default `$(nproc)`).

## Bugs found by this run (fixed)

- `llamafile-convert` (a shell script) execs `zipalign` directly, which fails on hosts
  that cannot run APE binaries. Conversion is now done in Python with `zipalign` run through `sh`.
- Code tool: a CPU-time-limit kill returned an empty error message. Signal kills are now
  reported, and the CPU limit has slack so the wall-clock timeout fires first.
- Run metadata recorded the host's 32 CPUs instead of the 8 the run could use. It now
  records usable CPUs, CPU model and load average.
- An existing f32 GGUF is now reused instead of re-exporting the HF checkpoint for
  every new quantisation.
