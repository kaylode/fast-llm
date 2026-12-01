# FastLLM

Hardware-aware LLM inference and evaluation, built from the code our team wrote for
the Huawei Fast-LLM Hackathon 2025. The task was to answer single-turn questions
on algebra, geography, history and Chinese as quickly as possible, without
losing accuracy.

It contains:

- **The two scored submissions**, as runnable pipelines:
  - `round1-llamafile`: a quantised GGUF model served by Llamafile on a 16-core CPU,
    with topic-specific prompts and a Python tool for math.
  - `round2-vllm`: the same approach on vLLM (GPU), using Qwen3-4B Q4_K_M with an
    fp8 KV cache and prefix caching.

  Both run **as submitted by default**. Post-competition options: **rule-based** or
  **model-based routing** (`FASTLLM_ROUTING_MODE=rules|llm`), and for round 2 the
  **Python math tool** with multiple-choice matching (`FASTLLM_USE_PYTHON_CODE=1`). None
  beat the submitted settings significantly; see [PROVENANCE.md](PROVENANCE.md) and
  [docs/experiments](docs/experiments).
- **A Hugging Face Transformers baseline** (`hf-baseline`), with options for
  quantisation, attention type, static KV cache, speculative decoding,
  `torch.compile` and retrieval.
- **An evaluation framework** that can score any pipeline's predictions, including
  ones made outside this repo. It offers exact match, math-verify grading and a
  structured **SGLang LLM-as-a-judge**, plus throughput measured in real tokens/s.
- **The question sets** used during the competition (`data/`, see
  [`data/SOURCES.md`](data/SOURCES.md) for licensing status).

## Results (re-measured 2026-11-30; competition-era figures are superseded)

**Round 1 vs. HF Transformers baseline, CPU, Qwen3-4B, 100 dev questions**
(8 usable CPUs on a shared Xeon host; [details](docs/experiments/2026-11-30-round1-cpu-remeasure.md)):

| | HF baseline | Round 1 (Llamafile) |
|---|---|---|
| Inference time | 3,421 s | **2,100 s (−39%)** |
| Output tokens/s | 0.63 | **8.6 (13.5×)** |
| Judged accuracy (Qwen2.5-7B / gemma-3-4b judges) | 0.42 / 0.41 | **0.61 / 0.59** |

**Round 2 (vLLM, A100):** 100 questions in 47 s at 170 output tokens/s, judged accuracy
0.57 / 0.55. Model routing + the Python math tool gave 0.56 / 0.60 in 128 s. The judges
disagree on the direction, the time cost is clear, so both stay opt-in
([details](docs/experiments/2026-11-30-round2-routing-and-code-tool.md)).
On a multiple-choice-heavy 500-question set, adding choice matching to the tool gave
0.546 / 0.518 vs 0.528 / 0.498 for the scored settings, but at 3.1× the time and not
statistically significant ([details](docs/experiments/2026-11-30-round2-mc500.md)).
A rule-based router (no model call; 97–99% of questions get the right prompt, vs 88% for model
routing) cuts that overhead by a third, but pooled over 1,000 questions accuracy is unchanged
(0.497 vs 0.495), so the submitted settings remain the default
([details](docs/experiments/2026-12-01-round2-rule-routing.md)).

Re-run with `make measure-round1`. Numbers vary with hardware and load.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev                 # core: evaluation, data, CLI, tests
uv sync --extra dev --extra hf      # + HF baseline
uv sync --extra dev --extra llamafile && make llamafile   # + round 1 (CPU)
uv sync --extra dev --extra vllm    && make llamafile     # + round 2 (GPU; llamafile-quantize builds the GGUF)
uv sync --extra dev --extra judge   # + SGLang judge client
```

The `vllm` extra is pinned to the stack tested end to end (vLLM 0.8.5.post1, torch 2.6,
transformers 4.51.3; NVIDIA driver ≥ 550). It installs on its own: it cannot be combined
with `hf`, `llamafile` or `judge`. Use a separate environment, e.g.
`UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync --extra vllm`.

PyTorch's default wheel targets the newest CUDA. If `torch.cuda.is_available()` is
false on an older driver, install a matching build (for example from
`https://download.pytorch.org/whl/cu124`).

## Run

Experiments are YAML files in [`configs/experiments/`](configs/experiments), validated on load
(unknown keys are errors). Each one names the pipeline, data, settings that differ from the
defaults, and judges:

```bash
uv run fastllm run configs/experiments/round2-gpu-routing-code.yaml            # benchmark, then each judge
uv run fastllm run configs/experiments/round2-gpu.yaml --dry-run               # show the steps
uv run fastllm run configs/experiments/round1-cpu.yaml --limit 10 --name smoke # quick check
uv run fastllm run configs/experiments/round2-gpu.yaml --only judge            # (re)judge saved predictions
```

The underlying commands are also available directly:

```bash
uv run fastllm pipelines

# Round 1 as submitted, on the default dev set; rule-based scoring (exact match + math grading)
uv run fastllm benchmark --pipeline round1-llamafile --allow-code-exec

# Round 2 as submitted, judged by the SGLang server (start it first: make judge-server)
uv run fastllm benchmark --pipeline round2-vllm --judge sglang

# Round 2 with model routing and the Python math tool
FASTLLM_ROUTING_MODE=llm FASTLLM_USE_PYTHON_CODE=1 \
    uv run fastllm benchmark --pipeline round2-vllm --allow-code-exec

# Re-measure round 1 against the HF baseline on CPU (see the script header for options)
make measure-round1

# HF baseline on 50 questions from another set
MODEL_NAME=Qwen/Qwen3-0.6B USE_GPU=1 uv run fastllm benchmark --pipeline hf-baseline \
    --data final/samples/questions_100s_2211_42.csv --limit 50

# Score predictions produced elsewhere (JSONL with questionID + answer)
uv run fastllm evaluate --predictions preds.jsonl --data final/questions_1611.csv --elapsed 42.0
```

`questionID`s are renumbered 0..N-1 when the question files are loaded (the original
ID is kept as `source_questionID`), so external predictions must use the same files
and `--limit`.

Every run writes a self-contained directory:

```
results/<run>/
  config.json        pipeline settings, data files, judge, flags
  environment.json   git commit, package versions, hardware, allowlisted env vars (never secrets)
  predictions.jsonl  raw pipeline output (answer, num_output_tokens, topic, errors)
  judgments.jsonl    one scored record per question
  metrics.json       accuracy, per-dataset/topic/type breakdowns, alignment report, tokens/s
```

Add `--wandb` to mirror the metrics to Weights & Biases.

## Docker

One image per round. Both download the model on first run into the `/cache` volume and
write results to `/work/results`:

```bash
make docker-round1        # CPU image: python:3.12-slim + CPU torch + llamafile 0.9.3
docker run --rm -v fastllm-cache:/cache -v "$PWD/results:/work/results" fastllm-round1

make docker-round2        # GPU image: vllm/vllm-openai:v0.8.5.post1 (needs NVIDIA driver >= 550)
docker run --rm --gpus all -v fastllm-cache:/cache -v "$PWD/results:/work/results" \
    -e FASTLLM_KV_CACHE_DTYPE=fp8_e5m2 fastllm-round2     # fp8_e5m2 only on Ampere (A100 etc.)
```

Any `fastllm` arguments replace the default command, e.g.
`docker run ... fastllm-round1 benchmark --pipeline round1-llamafile --limit 20 --allow-code-exec`.
Pass `-e FASTLLM_LLAMAFILE_FLAGS=...` to match round 1's thread counts to your CPU.
With rootless Podman and no subordinate UIDs, build with `--build-arg APP_UID=0`.

## Layout

```
src/fastllm/
  cli.py, benchmark.py          `fastllm` command and run loop
  experiment.py                 experiment configs (YAML + Pydantic) -> `fastllm run`
  paths.py                      every filesystem location (env-overridable)
  pipelines/
    round1_llamafile/           scored round-1 pipeline (config.py holds the submitted settings)
    round2_vllm/                scored round-2 pipeline
    hf_baseline/                Transformers baseline (+ retrieval/)
    common/                     HF -> GGUF export, llamafile tools, llama.cpp client
  evaluation/
    alignment.py                match predictions to questions by ID
    tokens.py                   token / word throughput
    routing_metrics.py          routing accuracy against gold topics
    tracking.py                 run directories, safe metadata, optional W&B
    metrics/                    exact match, math grader, SGLang judge, HF judge
  tools/python_exec.py          math Python tool (opt-in; resource-limited, not a sandbox)
  tools/answer_format.py        map a computed value to its multiple-choice option
  data/load_data.py             question-set loaders
configs/experiments/           one YAML file per experiment
deploy/sglang-judge/            serve the judge model with SGLang (docker or udocker)
scripts/download_llamafile.sh   llamafile 0.9.3 tools
data/                           question sets
```

## Safety notes

- The math Python tool executes model-written code. It is **off unless**
  `FASTLLM_ALLOW_CODE_EXECUTION=1` or `--allow-code-exec` is set. Even then it is a
  resource-limited subprocess, not a sandbox. Only enable it in a disposable
  container or VM.
- Run metadata records only allowlisted environment variables. API keys and tokens
  are never written to disk or to W&B.

## Development

```bash
make test    # pytest
make lint    # ruff
```

See [docs/architecture.md](docs/architecture.md) for how the pieces fit together,
[TASK.md](TASK.md) for the task and
[PROVENANCE.md](PROVENANCE.md) for where every file came from and what was fixed.
