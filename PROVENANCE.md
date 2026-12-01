# Provenance

`main` was rebuilt on 2026-11-30 from a fresh, orphan history: it shares no commits
with the competition branches, so the old history (and anything sensitive in it)
is not part of it. Its first commit, `b9ec002`, is an **unchanged snapshot** of the
parts worth keeping. Later commits refactor that snapshot into the `src/fastllm` package.

Every competition branch was archived as a tag before it was deleted. Check one out
with `git checkout archive/<name>`:

| Tag | Branch head | Notes |
|---|---|---|
| `archive/main` | `43c43ae3` | old `main` (pre-refactor; its `run.py` was broken) |
| `archive/submission` | `924e1825` | = `round1-final` |
| `archive/vllm-khoi` | `813017d5` | = `round2-final` |
| `archive/vllm-code` | `ff3f31b9` | last commit of the competition (later vLLM variant) |
| `archive/refactor`, `archive/refactor_nhu`, `archive/nhu`, `archive/khoi` | | already merged into `vllm-code` |
| `archive/fix-llamafile`, `archive/pace2` | | unmerged experiments |

The scored submissions are tagged too:

| Tag | Commit | What |
|---|---|---|
| `round1-final` | `924e1825c346fec111616fe5f77d449c20bcf802` | Round 1, CPU / Llamafile (`submission` branch, 2025-11-23 04:12 UTC) |
| `round2-final` | `813017d5f0c2d4b35dc4378c233800a4c047fc7c` | Round 2, GPU / vLLM (`vllm-khoi:inferenceFinal/`, 2025-11-23 15:06 UTC) |

## What came from where

| Now | Snapshot path (`b9ec002`) | Original source |
|---|---|---|
| `src/fastllm/pipelines/round1_llamafile/` | `round1-cpu-llamafile/` | `submission:inferencePipeline/` |
| `src/fastllm/pipelines/round2_vllm/` | `round2-gpu-vllm/` | `vllm-khoi:inferenceFinal/` |
| `src/fastllm/pipelines/hf_baseline/` | `baseline-hf/` (`load_batch.py`, `retrieval/`) | `vllm-code:inferencePipelineHF/` |
| `src/fastllm/pipelines/common/` | GGUF export and llamafile set-up duplicated in both rounds; vendored `convert_hf_to_gguf.py` | both rounds |
| `src/fastllm/tools/python_exec.py` | `round1-cpu-llamafile/coding.py` | `submission:inferencePipeline/coding.py` |
| `src/fastllm/evaluation/` | `evaluation/fastllm_evaluation/{metrics,utilities}` | `vllm-code:fastllm_evaluation/` |
| `src/fastllm/evaluation/metrics/judge_sglang.py` | `…/metrics/llm_judge_localhost.py` | same |
| `src/fastllm/data/load_data.py` | `…/dataloader/load_data.py` | same |
| `deploy/sglang-judge/` | `evaluation/sglang-judge-server/` | `vllm-code:llm-deploy/` |
| `data/` | `data/` | `vllm-code:data/` |
| `src/fastllm/cli.py`, `benchmark.py` | replace `*/_harness/benchmark.py` | — |

Removed after the snapshot (still available in `b9ec002`, the tags and the old branches):
- `_harness/` folders: the competition Dockerfiles, Makefiles, `run.py` and
  `benchmark.py`. They are replaced by the `fastllm` CLI, the root `Makefile` and
  `.env.example`. Docker images are not provided yet.
- The HF baseline's `load_single.py` and `load_multiproc.py` variants.
  `load_batch.py` is the baseline that was used.
- Round 2's unused copies of `routing.py`, `coding.py`, `llamafile_setup.py`, the
  `load2.py` variant, and per-pipeline copies of `questions_1611.csv`/`sample_data.csv`.
- The vendored `gguf-py/` (replaced by the pinned PyPI package `gguf==0.17.1`).

## Not carried over at all

| Excluded | Why | How to restore |
|---|---|---|
| `cosmos/wget`, `cosmos/unzip` (about 7 MB executables each) | Cosmopolitan binaries the offline competition machine needed. Use `COSMOS_HOME` if your host lacks wget/unzip | `git show round1-final:inferencePipeline/cosmos/wget` |
| `llamafile-0.9.3/` release | Downloaded by `scripts/download_llamafile.sh` | — |
| `llm-deploy/udocker/.env` | Local env file (paths and ports only, no secrets) | Copy `.env.example` |
| `inferencePipelinePace/` (AMD-PACE) | Abandoned experiment (`pace2`: "2.6tok/s") with a vendored C++ library | Old branches |
| `inferencePipelineLlamafile/`, `submissions/qualification/*` | Earlier versions of the round-1 pipeline | Old branches |
| `vllm-code:inferencePipeline/` | Later vLLM variant (Qwen3-0.6B GGUF, no routing), not the round-2 submission | `git show ff3f31b9:inferencePipeline/...` |
| `llm-sft/`, `resources/` | Fine-tuning experiments and third-party PDFs | Old branches |

## Corrections to the snapshot description

- Round 2 does **not** use the Python math tool. Its config had
  `USE_PYTHON_CODE = False`, and its vLLM path never calls the tool.
- Neither scored pipeline predicted topics with a model. Round 1 copied each
  question's `subject` label into `topic` (`classify_question_topic_new`), and
  round 2 grouped questions by that label. The LLM classifier
  (`classify_question_topic`) existed but was not used for the submissions.
- The `% 1000` normalisation in `coding.py` sat in `extract_boxed_text`, which the
  pipelines never called. It did not affect submitted answers.

## Issues found and how they were fixed

| # | Issue (competition code) | Effect | Fix | Test |
|---|---|---|---|---|
| 1 | Output "tokens" counted with `str.split()` | Throughput was words/s; Chinese answers counted as about 1 token | Pipelines report `num_output_tokens` from the backend; tokens/s is only reported when every answer has a real count; words/s kept under its own name | `test_tokens.py` |
| 2 | Logger copied all of `os.environ` into `config.json` and W&B | Leaked `WANDB_API_KEY`, `HF_TOKEN`, … into run configs | Explicit allowlist, with secret-looking names always dropped | `test_tracking.py` |
| 3 | Routing scored 1 for every history/geography/Chinese question | Inflated routing accuracy | Prediction compared with the gold label; label-routed answers are not scored | `test_routing_metrics.py` |
| 4 | Answers matched to questions by `sort` + `zip` | Unknown ID crashed; a missing answer shifted later answers onto the wrong questions | Matched by ID; missing, duplicate, unknown and failed predictions are reported and score 0 | `test_alignment.py` |
| 5 | Generated code run with a plain `subprocess`; `% 1000` always applied | Model-written code ran with full user environment and credentials | Off by default (`FASTLLM_ALLOW_CODE_EXECUTION=1`); isolated interpreter, stripped env, CPU/memory/file limits, process-group kill; modulo optional. Still not a sandbox (see module docstring) | `test_python_exec.py` |
| 6 | SGLang judge wrote context/analysis/justification to one variable; connected to the server at import | Intermediate fields overwritten (scores unaffected: only the final JSON was used); importing needed a live server; `parse_json=False` path referenced an undefined `e` | Distinct variables, lazy connection, injectable batch function | `test_judge_sglang.py` |
| 7 | Round-2 `benchmark.py` imported the old vLLM-only `inferencePipeline` | Benchmarks skipped the round-2 pipeline | One CLI selects pipelines by name | `fastllm pipelines` |
| 8 | Dockerfiles ran a `run.sh` that did not exist | Images could not start | Dockerfiles removed; not replaced yet | — |
| 9 | Round 2 forced `CUDA_VISIBLE_DEVICES=0`, NCCL/Ray settings at import | Overrode the user's environment | Removed (only `VLLM_USE_V1` is defaulted) | — |
| 10 | Hard-coded personal and cluster paths and hostnames | Did not run elsewhere; exposed usernames | `fastllm.paths` + env vars; placeholders in deploy files | — |
| 11 | Round 1: a failed request returned no `answer` key | Evaluator raised `KeyError` | Always returns `answer` plus `error` | `test_round1_requests.py` |
| 12 | `questions_1611.csv` has duplicate `questionID`s | Unsafe for ID-based matching | Loader renumbers IDs and keeps `source_questionID` | `test_evaluation.py` |
| 13 | HF baseline imported a module missing from its folder; walked `/app`, printed all env vars, `pip install`-ed at runtime; right-padded batches | Could not import; leaked env; wrong batched outputs | Rewritten loader: no side effects, left padding, EOS-aware token counts | HF smoke run |
| 14 | `load_science_questions` defined twice; the first read a non-existent column | Dead code | First copy removed | lint |
| 15 | Fixed 25 s sleeps waiting for llamafile servers | Slow, and no failure detection | Polls `/health`, fails fast if a server exits | — |

## Post-competition features (opt-in; defaults are the submitted settings)

| Feature | Round 1 | Round 2 | Enable |
|---|---|---|---|
| Model-based topic routing: the model classifies each question from its text; gold labels are ignored, and routing accuracy is reported | `ROUTING_MODE="llm"` (Llamafile, one request per question) | `ROUTING_MODE="llm"` (one batched vLLM call, constrained to the topic names where vLLM supports it) | `FASTLLM_ROUTING_MODE=llm` |
| Rule-based routing: math / Chinese / everything else decided from the text, no model call (`pipelines/common/rule_routing.py`) | `ROUTING_MODE="rules"` | `ROUTING_MODE="rules"` | `FASTLLM_ROUTING_MODE=rules` |
| Python math tool | on, as submitted | batched code generation, run, fall back to the math prompt on failure. Prompt asks for `print()` (the submitted wording said "returning"); `MAX_NEW_TOKENS_PYTHON=384` | `FASTLLM_USE_PYTHON_CODE=1` |
| Multiple-choice matching for the math tool: the printed value is mapped to the single option it equals ("B. 93"); no unique match → normal math prompt | `FASTLLM_MATCH_CHOICES=1` (off as submitted) | on whenever the tool is on (`MATCH_CHOICES`) | `FASTLLM_MATCH_CHOICES=1` / `0` |

Measured effect on round 2: no accuracy gain and 2.7× the inference time
(`docs/experiments/2026-11-30-round2-routing-and-code-tool.md`).

Machine-dependent settings can be overridden without editing code (values are recorded
in each run's `config.json`): `FASTLLM_LLAMAFILE_FLAGS` (round-1 server flags, e.g. thread
counts), `FASTLLM_REQUEST_TIMEOUT` (submitted 120 s), `FASTLLM_WARMUP_SAMPLES`,
`FASTLLM_KV_CACHE_DTYPE` (round 2; `fp8_e5m2` on Ampere).

Tokens generated for routing and code count towards each answer's
`num_output_tokens`. Code still only runs with `--allow-code-exec` /
`FASTLLM_ALLOW_CODE_EXECUTION=1`; without it, math uses direct generation.
For routing accuracy, `algebra` counts as `math`, and `science`/`other` as `general`
(they share a prompt).

## Behaviour intentionally kept

Apart from the changes above: prompts, model choices, quantisation types, llamafile flags, vLLM engine settings,
ports, worker counts, sorting and truncation (`MAX_QUESTION_TOKENS` counts
whitespace-separated words) are as submitted. That way the historical results can
be reproduced before anything is tuned.
