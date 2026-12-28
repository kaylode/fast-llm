# FastLLM: Small Language Model Efficiency Benchmark

**How fast can a small language model answer questions on different compute constraints ?** That was the question we were addressing at the hackathon, and this
repository contains what we found.

We are team **Attention, please**:

- **Thang-Long Nguyen-Ho** ([@nhtlongcs](https://github.com/nhtlongcs))
- **Minh-Khoi Pham** ([@kaylode](https://github.com/kaylode))
- **Thao-Nhu Nguyen**

## The task

We had to answer single-turn questions on **algebra, geography, history and Chinese** as fast as possible, without giving up accuracy. Submissions were scored 60% on LLM-as-a-judge accuracy and 40% on end-to-end latency. Only small open models were allowed (Qwen3 and Gemma 3, up to 4B), and there was no internet at evaluation time. Round 1 ran on a 16-core AMD CPU, round 2 on a Nvidia GPU. The longer version is in [docs/task.md](docs/task.md).

## The soluion

- **Making small models fast.**
  - On CPU, we quantised Qwen3-4B to GGUF (Q5_K_M) and served it with two Llamafile servers using continuous batching.
  - On GPU, we moved to vLLM with a Q4_K_M model, an fp8 KV cache, prefix caching and chunked prefill.
  - Our Hugging Face baseline sets a very simple but competitive anchor result to compare against (with torch-native static KV caching, speculative decoding, `torch.compile` and bitsandbytes)
- **Orchestrating the model.**
  - We route each question to a topic-specific prompt, in one of two ways: by asking the model, or with pre-defined heuristic rules.
  - For math, the model can invoke a tool to write Python script. We run that code and map the printed result back to the right multiple-choice option.
- **Evaluate the model.**
  - We built a structured LLM judge on SGLang using constrained decoding and math-verify grading.
  - We also measured efficiency and reported paired significance tests on our static curated dataset.

## Architecture

```mermaid
flowchart LR
    cfg["Experiment config<br/>(YAML)"]

    subgraph swap["Switchable"]
        data["Question files"]
        pipe["loadPipeline()<br/>CPU · GPU · baseline"]
    end

    preds[("Predictions")]

    subgraph fixed["Fixed scoring"]
        eval["1. Evaluation<br/>rule-based"]
        judge["2. Judgement<br/>one run per LLM judge"]
    end

    cfg -->|selects| data
    cfg -->|selects + settings| pipe
    cfg -.->|selects judges| judge
    data -->|questions| pipe
    pipe --> preds
    preds --> eval
    preds --> judge
    data -->|reference answers| fixed
    eval --> res[("Results")]
    judge --> res

    style swap stroke-dasharray: 6 4
```

*Figure 1. Overall pipeline.*
- **Experiment config**: one YAML file selects the questions, the pipeline, and the judges.
- **Switchable components**: quesitons get processed by the loadPipeline().
- **Fixed scoring**: predictions are matched to reference answers by question ID. They are scored with rules (e.g, multiple-choice questions), or by LLM judge (e.g, open-ended questions).

```mermaid
flowchart LR
    q["Questions"] --> route{"Topic routing<br/>label · rules · llm"}

    route -->|math| tool["Python math tool (optional)<br/>model writes code, we run it"]
    route -->|Chinese / other| prompt["Topic prompt"]

    tool -->|usable result| ans["Answers<br/>+ token counts"]
    tool -->|"off, failed or no clear match"| prompt
    prompt --> gen["Model generation<br/>Llamafile (CPU) · vLLM (GPU)"]
    gen --> ans

    q -.->|"baseline: one fixed prompt"| hf["HF Transformers"]
    hf -.-> ans
```

*Figure 2. Inside the inference pipeline.*
- **Routing comes in two options:**
  - `llm` asks the model to classify the topic;
  - `rules` uses text patterns alone. It only separates math, Chinese and everything else, and sends 97–99% of questions to the right prompt, compared with 88% for llm.
- The math tool runs Python code written by the model. A multiple-choice result is accepted only if it matches exactly one option. Otherwise, the question falls back to the normal math prompt.

```mermaid
flowchart LR
    preds[("Predictions")] --> align["Match by question ID"]
    gold["Questions +<br/>reference answers"] --> align

    align --> rules["Rule-based scoring<br/>exact match · math grader"]
    align --> judge["LLM judge<br/>HF model or SGLang server"]
    align --> eff["Efficiency<br/>latency · tokens/s"]

    rules --> score["Score per question<br/>0 or 1"]
    judge --> score
    score --> metrics[("Metrics<br/>overall · by topic, dataset, type")]
    eff --> metrics
```

*Figure 3. Inside the evaluation pipeline.*

- **Matching**: each prediction is paired with its reference answer by question ID. Missing or failed answers are counted and score 0.
- **Rule-based scoring**: a fast check that needs no model. It uses exact match, plus a math grader that recognises equivalent answers.
- **LLM-as-a-judge**: a separate model marks each answer correct or incorrect against the reference, so differently worded answers can still earn credit. Each judge runs separately and gets its own results.
- **Efficiency**: we report total inference time and throughput.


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


## Results

We ran all three pipelines on the same 100 questions of our competition dev set with Qwen3-4B. The full write-ups are in [docs/experiments/](docs/experiments).

- **Our CPU pipeline beats the baseline on both counts.** It finishes 1.6× sooner while
  writing 8× more text (it works through the math step by step and runs Python), and it is
  about 18 points more accurate.
- **Moving to the GPU made us 45× faster than our CPU pipeline**, at similar accuracy. The
  answers are more concise, and the Python tool is off, as submitted.
- **Strict string matching punishes step-by-step answers**, so we trust the judged accuracy
  more.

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


## Tech stack

- **Inference**:
![Python 3.12](https://img.shields.io/badge/Python%203.12-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Hugging Face Transformers](https://img.shields.io/badge/Hugging%20Face%20Transformers-FFD21E?style=flat-square&logo=huggingface&logoColor=black) ![vLLM](https://img.shields.io/badge/vLLM-30A2FF?style=flat-square) ![llama.cpp](https://img.shields.io/badge/llama.cpp-555555?style=flat-square) ![Llamafile](https://img.shields.io/badge/Llamafile-555555?style=flat-square) ![GGUF](https://img.shields.io/badge/GGUF-555555?style=flat-square) ![NVIDIA CUDA](https://img.shields.io/badge/NVIDIA%20CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)

- **Evaluation**:
![SGLang](https://img.shields.io/badge/SGLang-6C47FF?style=flat-square) ![math-verify](https://img.shields.io/badge/math--verify-555555?style=flat-square) ![SymPy](https://img.shields.io/badge/SymPy-3B5526?style=flat-square&logo=sympy&logoColor=white) ![pandas](https://img.shields.io/badge/pandas-150458?style=flat-square&logo=pandas&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white) ![Weights & Biases](https://img.shields.io/badge/Weights%20&%20Biases-FFBE00?style=flat-square&logo=weightsandbiases&logoColor=black)

- **Engineering**:
![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=flat-square&logo=pydantic&logoColor=white) ![YAML](https://img.shields.io/badge/YAML-CB171E?style=flat-square&logo=yaml&logoColor=white) ![uv](https://img.shields.io/badge/uv-DE5FE9?style=flat-square&logo=uv&logoColor=white) ![Ruff](https://img.shields.io/badge/Ruff-D7FF64?style=flat-square&logo=ruff&logoColor=black) ![pytest](https://img.shields.io/badge/pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white) ![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat-square&logo=docker&logoColor=white) ![GitHub Actions](https://img.shields.io/badge/GitHub%20Actions-2088FF?style=flat-square&logo=githubactions&logoColor=white)
