"""HF Transformers baseline configuration, read from environment variables.

Variable names match the competition-era baseline, so old run scripts still work.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


@dataclass
class HFBaselineConfig:
    PIPELINE: str = "hf-baseline"
    MODEL_NAME: str = field(default_factory=lambda: _env("MODEL_NAME", "google/gemma-3-4b-it"))
    USE_GPU: bool = field(default_factory=lambda: _env("USE_GPU", "0") == "1")
    MAX_NEW_TOKENS: int = field(default_factory=lambda: int(_env("MAX_NEW_TOKENS", "100")))
    BATCH_SIZE: int = field(default_factory=lambda: int(_env("BATCH_SIZE", "32")))
    # KV cache: "0"/"dynamic" (default HF), "static"/"1", "sliding_window"
    USE_KV_CACHE: str = field(default_factory=lambda: _env("USE_KV_CACHE", "0").lower())
    # bitsandbytes quantisation: "0", "4" or "8" (needs fastllm[hf-quant])
    QUANTIZATION: int = field(default_factory=lambda: int(_env("QUANTIZATION", "0")))
    # "default", "sdpa", "eager", "flash_attention_2"
    ATTENTION_TYPE: str = field(default_factory=lambda: _env("ATTENTION_TYPE", "default"))
    SPECULATIVE_DECODING: bool = field(default_factory=lambda: _env("SPECULATIVE_DECODING", "0") == "1")
    ASSISTANT_MODEL_NAME: str = field(default_factory=lambda: _env("ASSISTANT_MODEL_NAME", ""))
    TORCH_COMPILE: bool = field(default_factory=lambda: _env("TORCH_COMPILE", "0") == "1")
    # Retrieval-augmented prompting: "0", "bm25" or "faiss" (needs fastllm[rag] and a corpus; see retrieval/)
    USE_RAG: str = field(default_factory=lambda: _env("USE_RAG", "0").lower())
    WARM_UP_INIT: bool = field(default_factory=lambda: _env("WARM_UP_INIT", "0") == "1")
    # Load from a GGUF file through transformers' GGUF support ("" = off)
    GGUF_FILE: str = field(default_factory=lambda: _env("GGUF_FILE", "") if _env("GGUF_FILE", "0") != "0" else "")


# Speculative-decoding pairs used in the competition experiments.
ASSISTANT_PAIRS = {
    "google/gemma-3-4b-it": "google/gemma-3-1b-it",
    "google/gemma-3-1b-it": "google/gemma-3-270m-it",
    "Qwen/Qwen3-4B": "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-1.7B": "Qwen/Qwen3-0.6B",
}


def loadConfig() -> HFBaselineConfig:
    return HFBaselineConfig()


def dump_config_instance(cfg: HFBaselineConfig) -> dict:
    return asdict(cfg)
