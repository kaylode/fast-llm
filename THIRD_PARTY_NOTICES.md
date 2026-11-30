# Third-party notices

## Code included in this repository

| Path | Origin | Licence | Notes |
|---|---|---|---|
| `src/fastllm/pipelines/common/convert_hf_to_gguf.py` | [llama.cpp](https://github.com/ggml-org/llama.cpp) `convert_hf_to_gguf.py` | MIT, © The ggml authors | Modified: `convert_hf_to_gguf()` entry point added; uses `gguf_vendored` |
| `src/fastllm/pipelines/common/gguf_vendored/` | llama.cpp `gguf-py` | MIT, © The ggml authors (see `LICENSE` in that folder) | Renamed package; absolute `import gguf` made package-relative; CLI scripts removed |
| `src/fastllm/evaluation/metrics/math_grader.py` | NVIDIA ([NeMo-Skills](https://github.com/NVIDIA/NeMo-Skills) math grader) | Apache-2.0, © 2025 NVIDIA Corporation | Header retained; modified for this project |
| `src/fastllm/pipelines/hf_baseline/retrieval/embedding_retrieval.py` (`process_documents`, `sectionize_documents`, `sentencize`) | **Unknown.** The docstrings point to a clinical-report pre-processing notebook, probably via a Kaggle LLM Science Exam notebook | **Unknown** | Must be attributed or rewritten before release (see `docs/release-audit.md`) |

The MIT licence of llama.cpp:

```
MIT License

Copyright (c) 2023-2024 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Downloaded at build or run time (not stored in this repository)

| Component | Licence | Where |
|---|---|---|
| llamafile 0.9.3 (llamafile, llamafile-quantize, zipalign, …) | Apache-2.0 (llama.cpp/ggml parts MIT) | `scripts/download_llamafile.sh`; **included in both Docker images** |
| vLLM base image `vllm/vllm-openai` | Apache-2.0 (bundles CUDA under NVIDIA's licence) | round-2 Docker image base |
| Model weights, e.g. Qwen/Qwen3-4B | Apache-2.0 | downloaded from Hugging Face at run time |
| Judge model google/gemma-3-4b-it | Gemma Terms of Use (gated) | optional, downloaded at run time; never redistributed |
| Datasets | various; see `data/SOURCES.md` | |
