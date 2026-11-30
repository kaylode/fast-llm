# FastLLM (refactor/v2)

Hardware-aware LLM inference and evaluation, built from the code our team wrote for
the Huawei Fast-LLM Hackathon 2025.

> **Status: snapshot.** This branch currently holds the original competition code,
> unchanged, laid out by component. It is not runnable as one package yet. The
> refactor into `src/fastllm/` with a single CLI comes in later commits.
> See [PROVENANCE.md](PROVENANCE.md) for exactly where each file came from and the
> list of known issues.

| Directory | What it is |
|---|---|
| `round1-cpu-llamafile/` | Round-1 submission: Llamafile on CPU, GGUF quantisation, topic routing, Python tool for math |
| `round2-gpu-vllm/` | Round-2 submission: the same pipeline on vLLM (GPU), Qwen3-4B |
| `baseline-hf/` | Plain Hugging Face Transformers baseline (single, batched and multiprocess; optional retrieval) |
| `evaluation/fastllm_evaluation/` | Data loaders, exact-match scoring, math grader, SGLang LLM-as-a-judge, logging |
| `evaluation/sglang-judge-server/` | Scripts to start the SGLang judge server (docker-compose or udocker) |
| `data/` | Dev and benchmark question sets. See [data/SOURCES.md](data/SOURCES.md) for licensing status |
| `*/_harness/` | Each round's original entry points (benchmark.py, Dockerfile, Makefile, …), for reference |

The competition brief is in [COMPETITION.md](COMPETITION.md).

Historical results (such as the CPU throughput gain and the leaderboard score) are
competition-era numbers. They will be re-measured with corrected token accounting
before being reported as benchmarks.
