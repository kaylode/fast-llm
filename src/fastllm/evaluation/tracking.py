"""Run directories, saved run metadata and optional Weights & Biases logging.

The competition-era logger copied all of ``os.environ`` into ``config.json`` and
into the W&B run config, which leaked credentials such as ``WANDB_API_KEY`` and
``HF_TOKEN``. Now only an explicit allowlist of environment variables is
recorded, and anything that looks like a secret is dropped even if allowlisted.
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any, Optional

from fastllm.paths import REPO_ROOT

# Environment variables that describe the run and are safe to record.
SAFE_ENV_VARS = (
    "SEED",
    "MODEL_CACHE_DIR",
    "HF_HUB_OFFLINE",
    "TRANSFORMERS_OFFLINE",
    "CUDA_VISIBLE_DEVICES",
    "OMP_NUM_THREADS",
    "VLLM_USE_V1",
    "LLM_HOST",
    "LLM_PORT",
    "JUDGE_MODEL_NAME",
    "JUDGE_BATCH_SIZE",
    "JUDGE_TEMPERATURE",
    "JUDGE_MAX_TOKENS",
    "WANDB_PROJECT",
    "WANDB_MODE",
    "FASTLLM_ALLOW_CODE_EXECUTION",
)
_SECRET_PATTERN = re.compile(r"(KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|SESSION)", re.IGNORECASE)
_TRACKED_PACKAGES = ("fastllm", "torch", "transformers", "vllm", "sglang", "gguf", "math-verify", "pandas", "numpy")


def get_env_var(key: str, default: Any = None, cast_type: Optional[type] = None) -> Any:
    """Read an environment variable with optional casting ('None' means unset)."""
    value = os.environ.get(key, default)
    if value is None or value == "None":
        return None
    if cast_type is bool:
        return str(value).lower() in ("1", "true", "yes", "on")
    if cast_type is not None:
        return cast_type(value)
    return value


def safe_environment(env: Optional[dict] = None, allow: tuple = SAFE_ENV_VARS) -> dict:
    env = os.environ if env is None else env
    return {k: env[k] for k in allow if k in env and not _SECRET_PATTERN.search(k)}


def _git_commit() -> Optional[str]:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        return out + ("-dirty" if dirty else "")
    except Exception:
        return None


def _package_versions() -> dict:
    versions = {}
    for name in _TRACKED_PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def _hardware() -> dict:
    info: dict = {"cpu_count": os.cpu_count(), "machine": platform.machine(), "processor": platform.processor()}
    try:  # CPUs this process may actually use (affinity / cgroup-pinned), not the host total
        info["usable_cpus"] = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        info["usable_cpus"] = os.cpu_count()
    try:
        with open("/proc/cpuinfo") as f:
            info["cpu_model"] = next((ln.split(":", 1)[1].strip() for ln in f if ln.startswith("model name")), None)
    except OSError:
        pass
    try:  # shared machines: other load affects timings
        info["load_average"] = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        pass
    try:
        info["memory_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3, 1)
    except (ValueError, OSError, AttributeError):
        pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        info["gpus"] = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception:
        info["gpus"] = []
    return info


def environment_snapshot() -> dict:
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": _package_versions(),
        "hardware": _hardware(),
        "env": safe_environment(),
    }


def make_run_dir(root: str | os.PathLike, name: str) -> Path:
    """Create ``root/name`` (or ``root/name_1``, ``_2``... if it already exists)."""
    root = Path(root)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "run"
    candidate, i = root / safe, 1
    while candidate.exists():
        candidate, i = root / f"{safe}_{i}", i + 1
    candidate.mkdir(parents=True)
    return candidate


class RunTracker:
    """Writes run artifacts locally; mirrors metrics to W&B only when asked."""

    def __init__(self, run_dir: Path, config: dict, use_wandb: bool = False, tags: Optional[list] = None):
        self.run_dir = Path(run_dir)
        self.config = config
        self.wandb = None
        write_json(self.run_dir / "config.json", config)
        write_json(self.run_dir / "environment.json", environment_snapshot())
        if use_wandb:
            import wandb  # optional dependency: pip install fastllm[wandb]

            self.wandb = wandb.init(
                name=self.run_dir.name,
                project=get_env_var("WANDB_PROJECT", "fast-llm-benchmark"),
                entity=get_env_var("WANDB_ENTITY"),
                dir=str(self.run_dir),
                tags=tags or [],
                config=config,  # never the raw environment
            )

    def log(self, metrics: dict) -> None:
        if self.wandb is not None:
            self.wandb.log({k: v for k, v in metrics.items() if isinstance(v, (int, float)) and not isinstance(v, bool)})

    def finish(self) -> None:
        if self.wandb is not None:
            self.wandb.finish()


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=str)


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")


def read_jsonl(path: str | os.PathLike) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]
