# FastLLM

**Fast, measurable LLM question answering on small models: a CPU pipeline built on
Llamafile, a GPU pipeline built on vLLM, and an evaluation framework that tells you
whether an optimisation actually helped.**

FastLLM began as the entry of team **Attention, please** to an LLM-inference hackathon
(Ireland, November 2025):

- **Minh-Khoi Pham** ([@kaylode](https://github.com/kaylode))
- **Thang-Long Nguyen-Ho** ([@nhtlongcs](https://github.com/nhtlongcs))
- **Thao-Nhu Nguyen**

It was then rebuilt into a reproducible framework: each experiment is a config file, and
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

*Figure 1. How a run flows.*
- **Experiments are YAML files validated with Pydantic**, so a typo is an error, not a
  silently ignored setting. The effective config is saved with every run.
- **Every pipeline has the same interface:** `{questionID, question}` in,
  `{questionID, answer, num_output_tokens, …}` out. This is the competition's
  `loadPipeline()` contract, so the pipelines are interchangeable, and predictions made
  elsewhere can be scored the same way.
- **The benchmark and each judge run in separate processes**, so a judge starts with a free
  GPU and can use a different Python environment.
- **Answers are matched to questions by ID**, and missing or failed answers are counted.
- **Throughput comes only from real backend token counts.**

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

*Figure 2. Inside a pipeline.*
- **Routing has three modes:**
  - `label`, as submitted;
  - `llm`, where the model classifies the topic;
  - `rules`: only three prompts really differ (math, Chinese, other), so text rules send
    97–99% of questions to the right prompt with no extra generation pass. Model routing
    manages 88%.
- **The math tool's result is mapped to an option only on a unique numeric match**, which
  keeps it precise (42 of 43 correct); otherwise the question falls back to the math prompt.
- **Each backend is an optional dependency extra.** vLLM pins older torch/transformers, so it
  is resolved separately and pinned to the stack that ran end to end.
- **Defaults are the submitted settings.** New features stay opt-in until a measured
  comparison shows they help.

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

The same 100 dev questions, Qwen3-4B, as submitted. Re-measured on shared machines, so
absolute numbers vary with hardware and load. Full write-ups are in
[docs/experiments/](docs/experiments).

| | HF Transformers baseline | Round 1: Llamafile | Round 2: vLLM |
|---|---|---|---|
| Hardware | CPU, 8 threads (Xeon Silver 4309Y) | CPU, 8 threads (same) | 1 × A100 80 GB |
| Weights | fp32 HF checkpoint | GGUF Q5_K_M | GGUF Q4_K_M, fp8 KV cache |
| Serving | `generate`, static batches of 32 | 2 servers × 3 slots, continuous batching | vLLM, continuous batching, prefix caching |
| **Inference time, 100 questions** | 3,421 s | 2,100 s | **47 s** |
| Speed-up vs baseline | 1× | 1.6× | **72×** |
| Mean time per question | 34.2 s | 21.0 s | **0.47 s** |
| Throughput (questions/s) | 0.03 | 0.05 | **2.12** |
| **Output tokens/s** | 0.6 | 8.6 | **170** |
| Output tokens, mean (median) per answer | 21.7 (9) | 179.9 (34) | 80.3 (34) |
| **Judged accuracy**, gemma-3-4b / Qwen2.5-7B judges | 0.41 / 0.42 | **0.59 / 0.61** | 0.55 / 0.57 |
| Algebra (gemma / Qwen) | 0.40 / 0.40 | **0.73 / 0.87** | 0.70 / 0.80 |
| Geography (gemma / Qwen) | 0.57 / 0.53 | **0.60** / 0.53 | 0.53 / 0.53 |
| History (gemma / Qwen) | 0.23 / 0.23 | **0.43 / 0.37** | 0.40 / 0.33 |
| Exact-match + math-grader accuracy | **0.22** | 0.18 | 0.20 |
| Failed or missing answers | 0 | 0 | 0 |

- **Round 1 beats the baseline on both axes.** It is 1.6× faster end to end while writing
  8× more (step-by-step math plus Python), and gains about 18 points of judged accuracy.
- **Round 2 is 45× faster than round 1** at similar accuracy. It answers more concisely and
  has no Python tool (as submitted).
- **Strict-match scoring under-rates step-by-step answers**, so the judged accuracy is the
  meaningful one.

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
