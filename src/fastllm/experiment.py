"""Experiments as config files.

An experiment is one YAML file: which pipeline, which data, the pipeline settings
that differ from the defaults, and which judges score it::

    fastllm run configs/experiments/round2-gpu-routing-code.yaml

The file is validated (unknown keys are errors), copied into the run directory as
``experiment.yaml``, and executed as separate processes: one ``fastllm benchmark``,
then one ``fastllm evaluate`` per judge. Each judge therefore starts with a free GPU.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from fastllm.pipelines import PIPELINES


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Overrides(_Strict):
    """Pipeline settings that differ from the defaults (the submitted settings).

    Each field maps onto the setting the pipeline reads, so it is recorded in the run's
    ``config.json`` like any other value. ``None`` keeps the default.
    """

    # round1-llamafile / round2-vllm
    routing_mode: Optional[Literal["label", "llm", "rules"]] = None
    use_python_code: Optional[bool] = None
    match_choices: Optional[bool] = None
    warmup_samples: Optional[int] = Field(None, ge=0)
    # round1-llamafile
    llamafile_flags: Optional[str] = None
    request_timeout: Optional[int] = Field(None, gt=0)
    # round2-vllm
    kv_cache_dtype: Optional[str] = None
    # hf-baseline
    model_name: Optional[str] = None
    use_gpu: Optional[bool] = None
    batch_size: Optional[int] = Field(None, gt=0)
    max_new_tokens: Optional[int] = Field(None, gt=0)
    quantization: Optional[Literal[0, 4, 8]] = None
    attention_type: Optional[Literal["default", "sdpa", "eager", "flash_attention_2"]] = None
    use_kv_cache: Optional[Literal["0", "dynamic", "static", "sliding_window"]] = None
    torch_compile: Optional[bool] = None
    speculative_decoding: Optional[bool] = None

    _ENV = {
        "routing_mode": "FASTLLM_ROUTING_MODE", "use_python_code": "FASTLLM_USE_PYTHON_CODE",
        "match_choices": "FASTLLM_MATCH_CHOICES", "warmup_samples": "FASTLLM_WARMUP_SAMPLES",
        "llamafile_flags": "FASTLLM_LLAMAFILE_FLAGS", "request_timeout": "FASTLLM_REQUEST_TIMEOUT",
        "kv_cache_dtype": "FASTLLM_KV_CACHE_DTYPE", "model_name": "MODEL_NAME", "use_gpu": "USE_GPU",
        "batch_size": "BATCH_SIZE", "max_new_tokens": "MAX_NEW_TOKENS", "quantization": "QUANTIZATION",
        "attention_type": "ATTENTION_TYPE", "use_kv_cache": "USE_KV_CACHE", "torch_compile": "TORCH_COMPILE",
        "speculative_decoding": "SPECULATIVE_DECODING",
    }

    def to_env(self) -> dict[str, str]:
        env = {}
        for field, value in self.model_dump(exclude_none=True).items():
            env[self._ENV[field]] = ("1" if value else "0") if isinstance(value, bool) else str(value)
        return env


class Judge(_Strict):
    model: str = Field(..., description="'sglang' or 'hf:<model id>'")
    max_tokens: Optional[int] = 200
    batch_size: int = 32
    temperature: Optional[float] = None
    devices: Optional[str] = Field(None, description="CUDA_VISIBLE_DEVICES for the judge process")

    @field_validator("model")
    @classmethod
    def _known(cls, v: str) -> str:
        if v not in ("sglang", "localhost") and not v.startswith("hf:"):
            raise ValueError("judge model must be 'sglang' or 'hf:<model id>'")
        return v

    @property
    def slug(self) -> str:
        name = self.model.split(":", 1)[-1].split("/")[-1]
        return re.sub(r"[^A-Za-z0-9.-]+", "-", name).lower()


class Experiment(_Strict):
    name: str
    description: str = ""
    pipeline: str
    data: list[str] = Field(default_factory=list, description="question files, relative to FASTLLM_DATA_DIR")
    limit: Optional[int] = Field(None, gt=0)
    seed: int = 42
    allow_code_exec: bool = False
    evaluate_routing: Optional[bool] = None
    strict_alignment: bool = False
    results_dir: str = "results"
    wandb: bool = False
    devices: Optional[str] = Field(None, description="CUDA_VISIBLE_DEVICES for inference ('' = CPU only)")
    threads: Optional[int] = Field(None, gt=0, description="OMP_NUM_THREADS for inference")
    overrides: Overrides = Field(default_factory=Overrides)
    env: dict[str, str] = Field(default_factory=dict, description="extra environment variables (escape hatch)")
    judges: list[Judge] = Field(default_factory=list)

    @field_validator("pipeline")
    @classmethod
    def _pipeline_exists(cls, v: str) -> str:
        if v not in PIPELINES:
            raise ValueError(f"unknown pipeline {v!r}; choose from {sorted(PIPELINES)}")
        return v

    @field_validator("name")
    @classmethod
    def _safe_name(cls, v: str) -> str:
        if not re.fullmatch(r"[A-Za-z0-9._-]+", v):
            raise ValueError("name may only contain letters, digits, '.', '_' and '-'")
        return v


def load_experiment(path: str | os.PathLike) -> Experiment:
    import yaml

    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    return Experiment.model_validate(raw)


def _cli() -> list[str]:
    return [sys.executable, "-m", "fastllm.cli"]


def benchmark_step(exp: Experiment, limit: Optional[int] = None) -> tuple[list[str], dict[str, str]]:
    cmd = _cli() + ["benchmark", "--pipeline", exp.pipeline, "--results-dir", exp.results_dir,
                    "--name", exp.name, "--seed", str(exp.seed)]
    if exp.data:
        cmd += ["--data", *exp.data]
    if limit or exp.limit:
        cmd += ["--limit", str(limit or exp.limit)]
    if exp.allow_code_exec:
        cmd.append("--allow-code-exec")
    if exp.evaluate_routing is not None:
        cmd.append("--evaluate-routing" if exp.evaluate_routing else "--no-evaluate-routing")
    if exp.strict_alignment:
        cmd.append("--strict")
    if exp.wandb:
        cmd.append("--wandb")
    env = {**exp.overrides.to_env(), **exp.env}
    if exp.devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = exp.devices
    if exp.threads is not None:
        env["OMP_NUM_THREADS"] = str(exp.threads)
    return cmd, env


def judge_steps(exp: Experiment, limit: Optional[int] = None) -> list[tuple[list[str], dict[str, str]]]:
    run_dir = Path(exp.results_dir) / exp.name
    steps = []
    for judge in exp.judges:
        cmd = _cli() + ["evaluate", "--predictions", str(run_dir / "predictions.jsonl"),
                        "--judge", judge.model, "--judge-batch-size", str(judge.batch_size),
                        "--results-dir", exp.results_dir, "--name", f"{exp.name}-judged-{judge.slug}"]
        if exp.data:
            cmd += ["--data", *exp.data]
        if limit or exp.limit:
            cmd += ["--limit", str(limit or exp.limit)]
        if judge.max_tokens is not None:
            cmd += ["--judge-max-tokens", str(judge.max_tokens)]
        if judge.temperature is not None:
            cmd += ["--judge-temperature", str(judge.temperature)]
        if exp.evaluate_routing:
            cmd.append("--evaluate-routing")
        env = {"CUDA_VISIBLE_DEVICES": judge.devices} if judge.devices is not None else {}
        steps.append((cmd, env))
    return steps


def _elapsed_arg(exp: Experiment) -> list[str]:
    import json

    metrics = Path(exp.results_dir) / exp.name / "metrics.json"
    if metrics.exists():
        t = json.loads(metrics.read_text()).get("execution_time")
        if t:
            return ["--elapsed", str(t)]
    return []


def run_experiment(path: str | os.PathLike, only: Optional[str] = None, dry_run: bool = False,
                   limit: Optional[int] = None, name: Optional[str] = None,
                   data: Optional[list[str]] = None) -> int:
    exp = load_experiment(path)
    updates = {k: v for k, v in (("name", name), ("data", data), ("limit", limit)) if v}
    if updates:
        exp = Experiment.model_validate({**exp.model_dump(), **updates})
    run_dir = Path(exp.results_dir) / exp.name
    if only in (None, "benchmark") and run_dir.exists() and not dry_run:
        print(f"[{exp.name}] {run_dir} already exists; pass --name to pick another run name "
              "(or --only judge to judge the existing predictions).", flush=True)
        return 2
    if only == "judge" and not (run_dir / "predictions.jsonl").exists() and not dry_run:
        print(f"[{exp.name}] no predictions at {run_dir}; run the benchmark step first.", flush=True)
        return 2
    steps = []
    if only in (None, "benchmark"):
        steps.append(("benchmark", *benchmark_step(exp, limit)))
    if only in (None, "judge"):
        steps += [("judge", cmd, env) for cmd, env in judge_steps(exp, limit)]

    for kind, cmd, env in steps:
        if kind == "judge":
            cmd = cmd + _elapsed_arg(exp)
        shown = " ".join(f"{k}={shlex.quote(v)}" for k, v in env.items())
        print(f"[{exp.name}] {kind}: {shown + ' ' if shown else ''}fastllm {shlex.join(cmd[3:])}", flush=True)
        if dry_run:
            continue
        rc = subprocess.run(cmd, env={**os.environ, **env}).returncode
        if rc != 0:
            print(f"[{exp.name}] {kind} failed with exit code {rc}", flush=True)
            return rc
        if kind == "benchmark":
            import yaml

            # The effective experiment (with any command-line overrides), not just the source file.
            effective = {"source": str(path), **exp.model_dump(exclude_defaults=True)}
            with open(Path(exp.results_dir) / exp.name / "experiment.yaml", "w", encoding="utf-8") as f:
                yaml.safe_dump(effective, f, sort_keys=False, allow_unicode=True)
    return 0
