# Provenance

This branch (`refactor/v2`) starts as an **unchanged snapshot** of the parts of the
Huawei Fast-LLM Hackathon 2025 project worth keeping. It is an orphan branch: it
shares no history with the old branches, so the old history (and anything sensitive
in it) does not come along. Later refactoring commits build on top of this snapshot.

The original repository and all of its branches are kept as they are.

## What came from where

| Path here | Source branch | Source path | Source commit |
|---|---|---|---|
| `round1-cpu-llamafile/` | `submission` | `inferencePipeline/` | `924e1825` (2025-11-23 04:12 UTC, "submission 4am 23 nov") |
| `round1-cpu-llamafile/_harness/` | `submission` | repo root (benchmark.py, Dockerfile, Makefile, …) | `924e1825` |
| `round2-gpu-vllm/` | `vllm-khoi` | `inferenceFinal/` | `813017d5` (2025-11-23 15:06 UTC) |
| `round2-gpu-vllm/_harness/` | `vllm-khoi` | repo root | `813017d5` |
| `baseline-hf/` | `vllm-code` | `inferencePipelineHF/` | `ff3f31b9` (2025-11-23 20:02 UTC) |
| `evaluation/fastllm_evaluation/` | `vllm-code` | `fastllm_evaluation/` | `ff3f31b9` |
| `evaluation/sglang-judge-server/` | `vllm-code` | `llm-deploy/` | `ff3f31b9` |
| `data/` | `vllm-code` | `data/` | `ff3f31b9` |
| `COMPETITION.md` | `submission` | `COMPETITION.md` | `924e1825` |

Full SHAs:
- `submission` = `924e1825c346fec111616fe5f77d449c20bcf802`
- `vllm-khoi`  = `813017d5f0c2d4b35dc4378c233800a4c047fc7c`
- `vllm-code`  = `ff3f31b99d939a67393c3ce5a23d76aaef187213`

## Components

- **Round 1 (CPU, scored)**: Llamafile server(s) on a 16-core AMD CPU, GGUF-quantised
  model, topic routing (`routing.py`), Python tool for math (`coding.py`), and
  topic/language-specific prompts (`config.py`).
- **Round 2 (GPU, scored)**: the round-1 pipeline moved onto vLLM. It uses Qwen3-4B,
  keeps routing and the Python math tool, and adds `vllm_setup.py`.
  `llamafile_setup.py` and `load2.py` are leftovers kept in the snapshot.
- **HF baseline**: plain Hugging Face Transformers inference (single, batched and
  multiprocess), with optional BM25 and embedding retrieval. On `submission` it is
  the same apart from `requirements.txt`.
- **SGLang LLM-as-a-judge**: `evaluation/fastllm_evaluation/metrics/llm_judge_localhost.py`
  scores answers with a structured, constrained-decoding SGLang program (a
  correct/incorrect/incomplete choice, then analysis, then a JSON verdict). The
  server it connects to (`LLM_HOST`/`LLM_PORT`, default `localhost:30000`) is started
  with the scripts in `evaluation/sglang-judge-server/` (docker-compose or udocker).

## Deliberately left out

| Excluded | Why | How to restore |
|---|---|---|
| `cosmos/wget`, `cosmos/unzip` in both rounds (about 7 MB executables each) | Third-party Cosmopolitan binaries. `llamafile_setup.py` copies them onto `PATH` because the offline competition machine had no wget/unzip. | `git show 924e1825:inferencePipeline/cosmos/wget > round1-cpu-llamafile/cosmos/wget` (same for `unzip`, then `chmod +x`), or download them from cosmo.zip |
| `llm-deploy/udocker/.env` | A local env file (paths and ports only, no secrets) that should never have been committed | Copy `udocker/.env.example` |
| `inferencePipelinePace/` (AMD-PACE) | Abandoned experiment (`pace2`: "2.6tok/s") with a vendored C++ library | Old branches |
| `inferencePipelineLlamafile/`, `submissions/qualification/*` | Earlier versions of the round-1 pipeline, replaced by `submission` | Old branches |
| `vllm-code:inferencePipeline/` | A later vLLM variant (Qwen3-0.6B GGUF, no routing) that was not the round-2 submission | `git show ff3f31b9:inferencePipeline/...` |
| `llm-sft/`, `resources/` | Fine-tuning experiments and third-party PDFs | Old branches |
| `main:llm-deploy/udocker/serve.sh` variant | Cluster-specific (hard-coded user paths) | `git show origin/main:llm-deploy/udocker/serve.sh` |

## Known issues (not fixed in the snapshot)

These are recorded here so the refactor can fix them with tests:

1. `utilities/logger.py` counts output "tokens" with `str.split()`, so throughput is
   really words/s. This is wrong for Chinese text.
2. `utilities/logger.py` copies **all** of `os.environ` into the run config and W&B,
   which leaks credentials such as `WANDB_API_KEY`.
3. `metrics/__init__.py` scores routing as correct for every history, geography or
   Chinese question, whatever topic was predicted.
4. `metrics/__init__.py` lines answers up with questions using `sort` + `zip`. A
   missing answer drops rows and can pair answers with the wrong questions; an
   unknown ID crashes it.
5. `coding.py` (both rounds) applies the competition-specific `% 1000` answer
   normalisation and runs generated code in an unsandboxed subprocess.
6. `llm_judge_localhost.py` writes the Context, Analysis and Justification steps all
   to the same `sgl.gen("analysis")` variable, so only the last one is kept.
7. `round2-gpu-vllm/_harness/benchmark.py` imports `inferencePipeline` (the old
   vLLM-only pipeline), not this round-2 pipeline.
8. Every `_harness/Dockerfile` runs `run.sh`, which does not exist on any of the
   source branches.
9. `round2-gpu-vllm/load.py` hard-codes `CUDA_VISIBLE_DEVICES=0` and
   `NCCL_SOCKET_IFNAME=eth0` at import time.
10. Hard-coded personal and cluster paths, including teammates' usernames, appear in
    `baseline-hf/retrieval/embedding_retrieval.py`, `baseline-hf/load_batch.py`,
    `evaluation/sglang-judge-server/{docker,udocker}/.env.example`,
    `evaluation/sglang-judge-server/udocker/serve.sh` and
    `round2-gpu-vllm/convert_hf_to_gguf.py`. Replace them with config or env vars
    before any public release.
