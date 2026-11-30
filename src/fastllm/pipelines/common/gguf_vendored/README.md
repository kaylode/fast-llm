Vendored copy of llama.cpp's `gguf-py` (MIT licence, see LICENSE), as shipped with the
competition submissions. It is newer than the PyPI `gguf==0.17.1` release despite its
version string (e.g. it has `MODEL_TENSOR.SHORTCONV_CONV`, which `convert_hf_to_gguf.py`
needs). Renamed from `gguf` so it never shadows the PyPI package that vLLM imports.
Changes: absolute `import gguf` replaced by package-relative imports; CLI scripts dropped.
