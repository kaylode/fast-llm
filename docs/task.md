# The task

This project began as a team entry to an industry LLM-inference hackathon (Ireland,
November 2025; ended). The summary below is our own description of what the pipelines
were built for, not the organiser's text.

**Goal:** answer single-turn questions (no conversation history) as **fast** as possible
without losing **accuracy**. Scoring combined LLM-as-a-judge accuracy (60%) with
end-to-end latency (40%).

**Questions:** algebra, geography and history, later also Chinese-language questions.
Answers had to be short (at most a few thousand characters).

**Constraints:**
- Small open models only: Qwen3 (0.6B–4B) and Gemma 3 (270M–4B) families, plus small embedding models.
- Offline: no internet access at evaluation time; models pre-downloaded.
- Interface: a `loadPipeline()` function returning a callable that maps a list of
  `{questionID, question}` dicts to a list of `{questionID, answer}` dicts.
  `fastllm.pipelines` keeps this interface.
- Hardware: round 1 on a 16-core x86 CPU with 128 GB RAM (Python 3.12); round 2 on a GPU.

How the two rounds were solved: see the [README](../README.md). The original competition code is
preserved in the git tags `round1-final`, `round2-final` and `archive/*`.

## Reading list (team notes)

#### Datasets
- https://www.kaggle.com/competitions/kaggle-llm-science-exam/overview
- https://huggingface.co/datasets/vincentkoc/tiny_qa_benchmark
- https://huggingface.co/datasets/GeoGPT-Research-Project/GeoRAG-QA

#### KV Cache
- https://huggingface.co/docs/transformers/en/kv_cache

#### GGUF
- https://huggingface.co/docs/hub/en/gguf
- https://github.com/ggml-org/llama.cpp/tree/master
- https://github.com/ggml-org/llama.cpp/discussions/7927
- https://huggingface.co/unsloth/gemma-3-4b-it-GGUF/tree/main

- What you could do is train a model using the Hugging Face tooling (PEFT, TRL, Transformers) and then export your model to the GGUF format: llama.cpp/convert-hf-to-gguf.py at master · ggerganov/llama.cpp · GitHub. You can then run your quantized model on CPU.

#### Quantization
- https://huggingface.co/docs/transformers/v4.41.2/en//quantization
- https://www.reddit.com/r/LocalLLaMA/comments/1ba55rj/overview_of_gguf_quantization_methods/
- https://docs.unsloth.ai/basics/running-and-saving-models/saving-to-gguf

#### Torch Compile
- https://huggingface.co/docs/transformers/en/perf_infer_cpu
- https://huggingface.co/docs/transformers/en/perf_torch_compile


#### Model tips
- https://docs.unsloth.ai/models/gemma-3-how-to-run-and-fine-tune
- https://www.reddit.com/r/LocalLLaMA/comments/1mwwr87/what_is_gemma_3_270m_actually_used_for/
- https://medium.com/google-cloud/optimize-gemma-3-inference-vllm-on-gke-c071a08f7c78

#### Warm-up
- https://github.com/nhtlongcs/fast-llm/blob/c5ba939e3123712083398f2c6cd963f30f4aa4ee/latency-experiments/2speculative_decode.py#L43C1-L45C28
