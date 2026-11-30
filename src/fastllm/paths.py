"""Filesystem locations, overridable through environment variables.

Nothing here is hard-coded to a particular machine or user. Defaults are
relative to the repository or to ``~/.cache/fastllm``.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(name: str, default: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser() if value else default


def cache_dir() -> Path:
    return _env_path("FASTLLM_CACHE_DIR", Path.home() / ".cache" / "fastllm")


def data_dir() -> Path:
    """Directory holding the question sets (``data/`` in the repository)."""
    return _env_path("FASTLLM_DATA_DIR", REPO_ROOT / "data")


def export_dir() -> Path:
    """Where exported HF checkpoints, GGUF files and .llamafile executables go."""
    return _env_path("FASTLLM_EXPORT_DIR", cache_dir() / "exported")


def llamafile_home() -> Path:
    """Unpacked llamafile release (contains ``bin/``). See scripts/download_llamafile.sh."""
    return _env_path("LLAMAFILE_HOME", cache_dir() / "llamafile-0.9.3")


def cosmos_home() -> Path | None:
    """Optional directory of Cosmopolitan tools (wget, unzip) for hosts that lack them."""
    value = os.environ.get("COSMOS_HOME")
    return Path(value).expanduser() if value else None


def log_dir() -> Path:
    return _env_path("FASTLLM_LOG_DIR", Path.cwd() / "logs")


def model_cache_dir() -> str | None:
    """Hugging Face cache to load models from. ``None`` means the HF default cache."""
    return os.environ.get("MODEL_CACHE_DIR") or None
