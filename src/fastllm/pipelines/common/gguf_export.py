"""HF checkpoint -> GGUF -> quantised GGUF, shared by both competition rounds.

The flow is unchanged from the submissions. The model is loaded from the HF
cache and saved as a plain checkpoint, converted to an f32 GGUF with the
vendored ``convert_hf_to_gguf``, then quantised with ``llamafile-quantize``.
Outputs now go to ``fastllm.paths.export_dir()``, not the source tree.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Optional

from fastllm.paths import export_dir, model_cache_dir


def cache2pretrained(model_name: str, cache_dir: Optional[str], hf_saved_model: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from fastllm.compat import dtype_kwarg

    previous = os.environ.get("TOKENIZERS_PARALLELISM")
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_dir)
        model = AutoModelForCausalLM.from_pretrained(model_name, cache_dir=cache_dir, **dtype_kwarg(torch.float32))
        os.makedirs(hf_saved_model, exist_ok=True)
        tokenizer.save_pretrained(hf_saved_model)
        model.save_pretrained(hf_saved_model)
    finally:
        if previous is None:
            os.environ.pop("TOKENIZERS_PARALLELISM", None)
        else:
            os.environ["TOKENIZERS_PARALLELISM"] = previous


def prep_model(model_name: str, cache_dir: Optional[str], hf_saved_dir: Path) -> str:
    from fastllm.pipelines.common.convert_hf_to_gguf import convert_hf_to_gguf

    stem = model_name.split("/")[-1]
    hf_saved_model = str(Path(hf_saved_dir) / stem)
    cache2pretrained(model_name=model_name, cache_dir=cache_dir, hf_saved_model=hf_saved_model)
    gguf_file = str(Path(hf_saved_model) / f"{stem}.gguf")
    print(f"Converting model to GGUF format, saving to {gguf_file} ...")
    convert_hf_to_gguf(model_path=hf_saved_model, outfile=gguf_file, outtype="f32", split_max_size="50G")
    return gguf_file


def quantize_model(gguf_file: str, quantization_type: str) -> str:
    """Recommended types: Q8_0 | Q6_K | Q5_K_M | Q4_K_M | Q4_K_S. Needs ``llamafile-quantize`` on PATH."""
    from fastllm.pipelines.common.llamafile_bin import ape_command, ensure_llamafile_on_path

    ensure_llamafile_on_path()
    out_gguf_file = gguf_file.replace(".gguf", f"_{quantization_type}.gguf")
    print(f"Quantizing GGUF model {gguf_file} to {quantization_type}, saving to {out_gguf_file} ...")
    subprocess.run(
        ape_command("llamafile-quantize", "--leave-output-tensor", gguf_file, out_gguf_file, quantization_type),
        check=True,
    )
    return out_gguf_file


def resolve_gguf(model_dict: dict) -> str:
    """Return a quantised GGUF for ``model_dict``, building it if needed.

    Order: an existing ``GGUF_FILE`` path, then a previous export in
    ``export_dir()``, then a fresh export and quantisation.
    """
    model_name = model_dict["MODEL_NAME"]
    stem = model_name.split("/")[-1]
    quant = model_dict["GGUF_Q"]
    given = str(model_dict.get("GGUF_FILE") or "")
    expected = export_dir() / stem / f"{stem}_{quant}.gguf"
    if given and os.path.exists(given):
        print(f"Using provided GGUF file {given}, skipping conversion.")
        return given
    if expected.exists():
        print(f"Found existing GGUF file {expected}, skipping conversion.")
        return str(expected)
    f32 = export_dir() / stem / f"{stem}.gguf"
    if f32.exists():
        print(f"Found f32 GGUF {f32}; quantising to {quant}.")
        return quantize_model(str(f32), quant)
    print(f"No GGUF file found for `{model_name}`; exporting from the HF cache ({model_cache_dir() or 'default'}) ...")
    gguf_file = prep_model(model_name=model_name, cache_dir=model_cache_dir(), hf_saved_dir=export_dir())
    return quantize_model(gguf_file, quant)
