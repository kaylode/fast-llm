.PHONY: help install test lint llamafile round1 round2 hf-baseline judge-server measure-round1 docker-round1 docker-round2

DATA ?= public/fastllm-bench-100.csv
ENGINE ?= docker   # or podman
JUDGE ?= none

help:
	@echo "make install       core + dev dependencies (uv)"
	@echo "make test          run the test suite"
	@echo "make lint          ruff"
	@echo "make llamafile     download the llamafile 0.9.3 tools (needed by round1 and round2)"
	@echo "make round1        benchmark the round-1 Llamafile CPU pipeline   (DATA=..., JUDGE=none|sglang)"
	@echo "make round2        benchmark the round-2 vLLM GPU pipeline"
	@echo "make hf-baseline   benchmark the HF Transformers baseline"
	@echo "make judge-server  start the SGLang judge server (see deploy/sglang-judge)"
	@echo "make measure-round1  round 1 vs HF baseline on CPU, judged (see scripts/measure_round1_cpu.sh)"
	@echo "make docker-round1 / docker-round2   build the CPU / GPU images (ENGINE=docker|podman)"

install:
	uv sync --extra dev

test:
	uv run pytest

lint:
	uv run ruff check src tests

llamafile:
	bash scripts/download_llamafile.sh

round1:
	uv run --extra llamafile fastllm benchmark --pipeline round1-llamafile --data $(DATA) --judge $(JUDGE) --allow-code-exec

round2:
	uv run --extra vllm fastllm benchmark --pipeline round2-vllm --data $(DATA) --judge $(JUDGE)

hf-baseline:
	uv run --extra hf fastllm benchmark --pipeline hf-baseline --data $(DATA) --judge $(JUDGE)

judge-server:
	$(MAKE) -C deploy/sglang-judge serve

measure-round1:
	bash scripts/measure_round1_cpu.sh

docker-round1:
	$(ENGINE) build -f docker/round1-cpu.Dockerfile -t fastllm-round1 .

docker-round2:
	$(ENGINE) build -f docker/round2-gpu.Dockerfile -t fastllm-round2 .
