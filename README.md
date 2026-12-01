# FastLLM: LLM Efficiency Benchmark

**How fast can a 4B-parameter model answer questions on a plain CPU, and how much faster on a
GPU, without getting dumber?** That was the question we spent a hackathon on, and this
repository is where we answer it properly.

We are team **Attention, please**:

- **Thang-Long Nguyen-Ho** ([@nhtlongcs](https://github.com/nhtlongcs))
- **Minh-Khoi Pham** ([@kaylode](https://github.com/kaylode))
- **Thao-Nhu Nguyen**

We built FastLLM for an LLM-inference hackathon in Ireland (November 2025). Like most hackathon
code, ours worked on the night and was hard to trust afterwards. So we went back and rebuilt it.
Every experiment is now a config file, every number in this README comes from a run you can
repeat, and we fixed the measurement bugs that had been flattering our old results.

## The task

We had to answer single-turn questions on **algebra, geography, history and Chinese** as fast
as possible, without giving up accuracy. Submissions were scored 60% on LLM-as-a-judge accuracy
and 40% on end-to-end latency. Only small open models were allowed (Qwen3 and Gemma 3, up to
4B), and there was no internet at evaluation time. Round 1 ran on a 16-core CPU, round 2 on a GPU.
The longer version is in [docs/task.md](docs/task.md).

## What we worked on

- **Making small models fast.**
  - On CPU, we quantised Qwen3-4B to GGUF (Q5_K_M) and served it with two Llamafile servers
    using continuous batching.
  - On GPU, we moved to vLLM with a Q4_K_M model, an fp8 KV cache, prefix caching and chunked
    prefill.
  - Our Hugging Face baseline lets us switch on static KV caching, speculative decoding,
    `torch.compile` and bitsandbytes, so we could see what each one bought us.
- **Orchestrating the model, not just calling it.**
  - We route each question to a topic-specific prompt, in one of three ways: by its dataset
    label, by asking the model, or with cheap text rules.
  - For math, the model can write Python. We run that code and map the printed result back
    to the right multiple-choice option.
- **Measuring honestly.**
  - We built a structured LLM judge on SGLang using constrained decoding, alongside an HF
    judge and math-verify grading.
  - We count real tokens (not words), match answers to questions by ID, and compare
    configurations with paired significance tests instead of eyeballing one number.
- **Engineering it properly.**
  - A typed `src/` package with one CLI, with experiments as Pydantic-validated YAML.
  - 88 tests and CI.
  - Locked dependencies (uv), with the conflicting GPU and CPU stacks resolved separately.
  - One Docker image per round.
- **Keeping it safe and reproducible.**
  - Model-written code only runs when we explicitly allow it, in an isolated,
    resource-limited subprocess.
  - Run logs never record secrets.
  - Every run saves its config, its environment (git commit, packages, hardware, machine
    load) and the raw predictions.

## Tech stack

**Inference**<br/>
![Python 3.12](https://img.shields.io/badge/Python%203.12-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face%20Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black) ![vLLM](https://img.shields.io/badge/vLLM-30A2FF?style=flat-square) ![llama.cpp](https://img.shields.io/badge/llama.cpp-555555?style=flat-square) ![Llamafile](https://img.shields.io/badge/Llamafile-555555?style=flat-square) ![GGUF](https://img.shields.io/badge/GGUF-555555?style=flat-square) ![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)

**Evaluation**<br/>
![SGLang](https://img.shields.io/badge/SGLang-6C47FF?style=flat-square) ![math-verify](https://img.shields.io/badge/math--verify-555555?style=flat-square) ![SymPy](https://img.shields.io/badge/SymPy-3B5526?style=flat-square&logo=sympy&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Weights & Biases](https://img.shields.io/badge/Weights%20&%20Biases-FFBE00?style=flat-square&logo=weightsandbiases&logoColor=black)

**Engineering**<br/>
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white) ![YAML](https://img.shields.io/badge/YAML-CB171E?style=flat-square&logo=yaml&logoColor=white) ![uv](https://img.shields.io/badge/uv-DE5FE9?style=flat-square&logo=uv&logoColor=white) ![Ruff](https://img.shields.io/badge/Ruff-D7FF64?style=flat-square&logo=ruff&logoColor=black) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)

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

*Figure 1. What happens when we run an experiment.*
- **An experiment is a YAML file, and we validate it before anything runs.** A typo fails
  immediately instead of being quietly ignored, and the config actually used is saved next
  to the results.
- **Every pipeline speaks the same language:** `{questionID, question}` in,
  `{questionID, answer, num_output_tokens, …}` out. That's the `loadPipeline()` contract
  from the competition. We kept it, so the CPU, GPU and baseline pipelines can be swapped
  freely, and we can score predictions that came from anywhere.
- **Judges run in their own processes.** Each judge starts with the GPU to itself, and can
  even live in a different Python environment from the model it's judging.
- **We match answers to questions by ID and count every gap.** Our old evaluator zipped two
  sorted lists, so one missing answer quietly shifted all the others.
- **We only report tokens per second from real token counts** reported by the backend.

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

*Figure 2. Inside one pipeline.*
- **Routing comes in three flavours:**
  - `label` is what we submitted;
  - `llm` asks the model to classify the topic;
  - `rules` uses text patterns alone. Only three of our prompts genuinely differ (math,
    Chinese, everything else), and simple rules send 97–99% of questions to the right one
    without spending a generation pass. Asking the model managed 88%.
- **We only turn the math tool's output into an option letter when exactly one option
  matches.** That kept it honest: 42 of 43 mapped answers were right, and everything else
  falls back to the normal math prompt.
- **Each backend is an optional extra.** vLLM pins older versions of torch and transformers,
  so we resolve it on its own and pin it to the exact stack we ran end to end.


## Data

We built our own question pool from public datasets to tune and test against during the competition:

| | Size |
|---|---|
| **Question pool** | **68,244 questions** from 13 public sources (MMLU, SQuAD, PopQA, SimpleQA, CMRC, SAT history, GeoRAG-QA, Kaggle sets, …), 3,200 of them multiple-choice |
| By topic | general 62,512 · history 2,359 · geography 1,324 · algebra 844 · Chinese 839 · science 360 |
| Raw geography source | 100,000 question–answer pairs, sampled into the pool |
| Qualification-round dev sets | 6 sets, 22,980 questions |
| Seeded evaluation samples | 20 samples of 100 or 500 questions (6,000 questions), balanced across topics |
| **Experiments in this README** | 12 benchmark runs (**4,000 generated answers**), 24 judge runs (**8,000 LLM-judge verdicts**), and the router checked offline on all 68,244 pool questions |

Not all of those sources can be redistributed (some are non-commercial, no-derivatives, or
competition-only), so the public repository ships
**[fastllm-bench-100](data/public/README.md)**: 100 questions from MIT- and Apache-licensed
sources (MMLU, SimpleQA-Verified, tiny_qa). It's the default for every config and test, and
`scripts/build_public_benchmark.py` regenerates it. Where each source comes from, and its
licence, is in [data/SOURCES.md](data/SOURCES.md).

## Results

We ran all three pipelines on the same 100 questions of our competition dev set with
Qwen3-4B, as submitted. These were shared machines, so treat the absolute numbers as
indicative. The configs now default to the public `fastllm-bench-100`, so a rerun gives
different numbers. The full write-ups are in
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

- **Our CPU pipeline beats the baseline on both counts.** It finishes 1.6× sooner while
  writing 8× more text (it works through the math step by step and runs Python), and it is
  about 18 points more accurate.
- **Moving to the GPU made us 45× faster than our CPU pipeline**, at similar accuracy. The
  answers are more concise, and the Python tool is off, as submitted.
- **Strict string matching punishes step-by-step answers**, so we trust the judged accuracy
  more.

## Reproduce

You'll need Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/kaylode/fast-llm && cd fast-llm
uv sync --extra dev --extra hf          # core + Transformers baseline
make test                               # 88 tests, no GPU needed

# 1-minute GPU smoke test: Qwen3-0.6B on 20 questions, scored and saved under results/
uv run fastllm run configs/experiments/hf-baseline-gpu-smoke.yaml
```

To reproduce a real comparison, e.g. round 2 as we scored it, then with rule-based routing
and the math tool:

```bash
UV_PROJECT_ENVIRONMENT=.venv-vllm uv sync --extra vllm && make llamafile   # vLLM stack + GGUF tools
.venv-vllm/bin/fastllm run configs/experiments/round2-gpu.yaml --only benchmark
.venv-vllm/bin/fastllm run configs/experiments/round2-gpu-rules-code.yaml --only benchmark
uv run fastllm run configs/experiments/round2-gpu.yaml --only judge            # judges in the main env
uv run fastllm run configs/experiments/round2-gpu-rules-code.yaml --only judge
python scripts/compare_runs.py results/round2-gpu results/round2-gpu-rules-code
```

- **Configs:** every experiment we ran is a file in [configs/experiments/](configs/experiments).
  `--dry-run` shows what would happen, and `--data`, `--limit` and `--name` let you change a
  run without editing the file.
- **Round 1 against the baseline:** `make measure-round1`.
- **Docker:** `make docker-round1` builds the CPU image and `make docker-round2` the GPU one
  (see the notes at the top of each file in [docker/](docker)).
- **Hardware notes:**
  - the vLLM stack needs an NVIDIA driver ≥ 550;
  - on Ampere GPUs such as the A100, use `kv_cache_dtype: fp8_e5m2` (our configs already do);
  - the math tool runs code the model wrote, so only enable it in a container or VM you don't
    mind throwing away.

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
data/public/                              fastllm-bench-100, the default benchmark
docs/                                     task description, experiment write-ups
deploy/sglang-judge/                      SGLang judge server
docker/                                   one image per round
```

Our original competition code is still in the git tags `round1-final`, `round2-final` and
`archive/*`. Third-party code we include is listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md),
and where our datasets come from in [data/SOURCES.md](data/SOURCES.md).
