# FastLLM

**Fast, measurable LLM question answering on small models: a CPU pipeline built on
Llamafile, a GPU pipeline built on vLLM, and an evaluation framework that tells you
whether an optimisation actually helped.**

FastLLM began as our team's entry to an LLM-inference hackathon (Ireland, November 2025)
and was then rebuilt into a reproducible framework. Each experiment is a config file, and
each speed or accuracy claim comes from a run you can repeat.

## The task

Answer single-turn questions on **algebra, geography, history and Chinese** as fast as
possible without losing accuracy. The score was 60% LLM-as-a-judge accuracy and 40%
end-to-end latency. Only small open models (Qwen3 ≤ 4B, Gemma 3 ≤ 4B) were allowed, with
no internet at evaluation time. Round 1 ran on a 16-core CPU, round 2 on a GPU.
More in [docs/task.md](docs/task.md).

## Skills demonstrated

- **LLM inference optimisation.** Quantisation (HF → GGUF → Q4/Q5_K_M), multi-instance
  serving with continuous batching on CPU (Llamafile / llama.cpp), and a GPU engine on vLLM
  with an fp8 KV cache, prefix caching and chunked prefill. The Transformers baseline adds
  options for static KV cache, speculative decoding, `torch.compile` and bitsandbytes.
- **LLM orchestration.** Topic routing in three modes (dataset labels, model classification,
  zero-cost text rules), topic-specific prompting, and a tool-augmented math path: the model
  writes Python, which runs, and the result is mapped back to the multiple-choice option.
- **Evaluation design.** A structured, constrained-decoding LLM judge on SGLang, an HF judge,
  math-verify grading, throughput from real token counts, ID-based answer alignment, and
  paired significance tests between configurations.
- **Software engineering.** A typed `src/` package with a single CLI, Pydantic-validated
  experiment configs, 88 tests, CI, locked dependencies (uv) with conflicting backend
  stacks resolved separately, and one Docker image per round.
- **Safety and reproducibility.** Model-written code runs only on explicit opt-in, in an
  isolated, resource-limited subprocess. Run metadata never records secrets. Every run saves
  its config, environment (git commit, packages, hardware, load) and raw predictions.

## Architecture

```mermaid
flowchart LR
    cfg["configs/experiments/*.yaml<br/>(validated with Pydantic)"] -->|fastllm run| bench
    subgraph bench["benchmark process"]
        data["question files<br/>→ unique IDs"] --> pipe["pipeline<br/>loadPipeline()(questions)"]
        pipe --> preds[(predictions.jsonl)]
        preds --> eval["evaluation"]
    end
    eval --> art[("results/&lt;run&gt;/<br/>config · environment · predictions<br/>judgments · metrics")]
    art -->|one process per judge| judged[("results/&lt;run&gt;-judged-&lt;judge&gt;/")]
```

```mermaid
flowchart TB
    q[questions] --> route{"routing<br/>label · rules · llm"}
    route -->|math| tool{"Python math tool?<br/>(opt-in)"}
    route -->|chinese / general| prompt[topic prompt]
    tool -->|code runs| choice["map value → option<br/>'93.0' → 'B. 93'"]
    tool -->|fails / no unique option| prompt
    choice --> ans[answers + token counts]
    prompt --> gen
    subgraph gen[generation backend]
        r1["round1-llamafile · CPU<br/>2 servers × 3 slots, Qwen3-4B Q5_K_M"]
        r2["round2-vllm · GPU<br/>Qwen3-4B Q4_K_M, fp8 KV, prefix cache"]
        hf["hf-baseline<br/>transformers.generate, batched"]
    end
    gen --> ans
```

### Design choices

| Choice | Why |
|---|---|
| **One pipeline interface:** a list of `{questionID, question}` in, a list of `{questionID, answer, num_output_tokens, …}` out | It keeps the competition's `loadPipeline()` contract, so the CPU, GPU and baseline pipelines are interchangeable and any external predictions can be scored the same way. |
| **Backends behind optional extras;** vLLM resolved separately from the rest | vLLM pins old torch/transformers; isolating it lets the CPU and HF stacks stay current. The `vllm` extra is pinned to the exact stack that ran end to end. |
| **Experiments as YAML + Pydantic,** unknown keys rejected | Each experiment is a reviewable file and typos fail loudly. Typed overrides replace scattered environment variables, and the effective config is saved with each run. |
| **Benchmark and each judge in separate processes** | Judges start with a free GPU and can run in a different Python environment from inference. |
| **Answers matched to questions by ID,** never by position | The original evaluator `zip`-ed sorted lists: one missing answer shifted every later answer. Missing, duplicate and failed predictions are now counted and score 0. |
| **Tokens/s only from backend token counts** | The original logger counted words (`str.split()`), which is meaningless for Chinese. Word counts are kept under their own name. |
| **Rule-based routing** next to model routing | Only three prompts really differ (math, Chinese, other), so text rules get 97–99% of questions to the right prompt with no extra generation pass (model routing: 88%). |
| **Deterministic multiple-choice mapping** for the math tool | The tool prints values but gold answers name options. Mapping only on a *unique* numeric match keeps it precise (42/43 correct) and falls back otherwise. |
| **Defaults = the submitted settings;** post-competition features opt-in | Historical results stay reproducible, and new ideas must beat them in a measured comparison before becoming defaults. |

**Engineering highlights.** Auditing and re-running the competition code turned up real
defects, each now fixed and covered by a regression test:
- throughput computed from words instead of tokens;
- API keys copied into experiment logs;
- a routing metric that counted most questions as correctly routed regardless of the prediction;
- answers silently misaligned with questions when one was missing;
- model-written code executed without any isolation;
- a baseline that could not even be imported.

Running the pipelines for real surfaced the rest: library-version incompatibilities, hardware
limits (no fp8 E4M3 on Ampere), and Qwen3's thinking tokens breaking constrained-choice routing.

## Results

Re-measured on shared hardware; numbers vary with machine and load. Full write-ups are in
[docs/experiments/](docs/experiments).

| Round 1: CPU, Qwen3-4B, 100 questions | HF Transformers baseline | Llamafile pipeline |
|---|---|---|
| Inference time | 3,421 s | **2,100 s (−39%)** |
| Output tokens/s | 0.63 | **8.6 (13.5×)** |
| Judged accuracy (gemma-3-4b / Qwen2.5-7B judges) | 0.41 / 0.42 | **0.59 / 0.61** |

- **Round 2** (vLLM, one A100) answers 100 questions in **47 s at 170 output tokens/s**.
- **Post-competition variants:** routing plus the math tool, choice mapping, and rule-based
  routing were compared on 1,000 questions with two judges. None beat the submitted settings
  significantly (best: +1.8 points, p = 0.12), and all cost 2–3× the time. So the defaults stay
  as submitted, with the evidence recorded.

## Reproduce

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/kaylode/fast-llm && cd fast-llm
uv sync --extra dev --extra hf          # core + Transformers baseline
make test                               # 88 tests, no GPU needed

# 1-minute GPU smoke test: Qwen3-0.6B on 20 questions, scored and saved under results/
uv run fastllm run configs/experiments/hf-baseline-gpu-smoke.yaml
```

Running a full experiment, e.g. round 2 as scored, then with rule routing + the math tool:

```bash
UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync --extra vllm && make llamafile   # vLLM stack + GGUF tools
.venv-vllm/bin/fastllm run configs/experiments/round2-gpu.yaml --only benchmark
.venv-vllm/bin/fastllm run configs/experiments/round2-gpu-rules-code.yaml --only benchmark
uv run fastllm run configs/experiments/round2-gpu.yaml --only judge            # judges in the main env
uv run fastllm run configs/experiments/round2-gpu-rules-code.yaml --only judge
python scripts/compare_runs.py results/round2-gpu results/round2-gpu-rules-code
```

- **Configs:** every experiment is a file in [configs/experiments/](configs/experiments).
  `--dry-run` shows the steps, and `--data`, `--limit` and `--name` override them per run.
- **Round 1 against the baseline:** `make measure-round1`.
- **Docker:** `make docker-round1` builds the CPU image and `make docker-round2` the GPU image
  (see the headers in [docker/](docker)).
- **Hardware notes:**
  - the vLLM stack needs an NVIDIA driver ≥ 550;
  - on Ampere GPUs (e.g. A100), set `kv_cache_dtype: fp8_e5m2` (already in the shipped configs);
  - the math tool runs model-written code, so enable it only in a disposable container or VM.

## Repository

```
src/fastllm/
  cli.py · benchmark.py · experiment.py   `fastllm` command, run loop, experiment configs
  pipelines/round1_llamafile/             CPU pipeline (submitted settings in config.py)
  pipelines/round2_vllm/                  GPU pipeline
  pipelines/hf_baseline/                  Transformers baseline (+ retrieval)
  pipelines/common/                       GGUF export, llamafile tools, rule-based router
  evaluation/                             alignment, judges, token accounting, tracking
  tools/                                  resource-limited Python execution, option matching
configs/experiments/                      one YAML file per experiment
docs/                                     task, experiment write-ups, release audit
deploy/sglang-judge/                      SGLang judge server
docker/                                   one image per round
```

The original competition code is preserved in the git tags `round1-final`, `round2-final` and
`archive/*`. Third-party code is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md), and
dataset origins and licences in [data/SOURCES.md](data/SOURCES.md).
