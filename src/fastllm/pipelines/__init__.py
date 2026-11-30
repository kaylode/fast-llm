"""Pipeline registry. Each pipeline maps a list of questions to a list of answers."""

from __future__ import annotations

from importlib import import_module

PIPELINES = {
    "round1-llamafile": ("fastllm.pipelines.round1_llamafile", "Round 1 submission: Llamafile on CPU (scored)"),
    "round2-vllm": ("fastllm.pipelines.round2_vllm", "Round 2 submission: vLLM on GPU (scored)"),
    "hf-baseline": ("fastllm.pipelines.hf_baseline", "Hugging Face Transformers reference baseline"),
}


def load_pipeline(name: str):
    if name not in PIPELINES:
        raise KeyError(f"Unknown pipeline {name!r}; choose from {sorted(PIPELINES)}")
    return import_module(PIPELINES[name][0]).loadPipeline()


def pipeline_config(name: str) -> dict:
    """JSON-serialisable snapshot of a pipeline's settings, for run metadata."""
    module = PIPELINES[name][0]
    try:
        cfg = import_module(module + ".config")
    except ModuleNotFoundError:
        return {}
    return cfg.dump_config_instance(cfg.loadConfig()) if hasattr(cfg, "dump_config_instance") else {}
