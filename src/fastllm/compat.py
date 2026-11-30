"""Small compatibility shims for third-party APIs that changed between versions."""

from __future__ import annotations


def dtype_kwarg(dtype) -> dict:
    """``from_pretrained`` takes ``dtype=`` from transformers 4.56 on and ``torch_dtype=`` before.

    Round 2 has to run on transformers 4.51 (the newest that vLLM 0.8.5 supports),
    so both forms are needed.
    """
    import transformers
    from packaging.version import Version

    return {"dtype": dtype} if Version(transformers.__version__) >= Version("4.56") else {"torch_dtype": dtype}
