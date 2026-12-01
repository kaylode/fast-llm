"""Round 2 (GPU) inference with vLLM on a quantised GGUF model.

Unchanged from the submission:
- HF -> GGUF -> ``GGUF_Q`` export (shared with round 1), then vLLM on the GGUF;
- engine settings: fp16, fp8 KV cache, prefix caching, chunked prefill,
  ``max_num_seqs=8``, ``max_model_len=8192``, ``enforce_eager``;
- questions grouped by subject label, prompted with that subject's router
  config, batched through a DataLoader, greedy decoding with seed 777.

Added after the competition (config ``ROUTING_MODE="llm"``, ``USE_PYTHON_CODE=True``):
- model-based topic routing (``routing.classify_question_topic``);
- the Python math tool (``math_tool.solve_with_code``), with fallback to normal generation.

Fixed:
- answers carry ``num_output_tokens`` (``len(output.token_ids)``) and the
  routing label (``topic`` / ``topic_source="label"``);
- the start-up smoke test reports real tokens/s (it counted words);
- paths are configurable, not tied to the competition container.
"""

from __future__ import annotations

import os
import time
from typing import Dict, List

from fastllm.paths import data_dir
from fastllm.pipelines.common.gguf_export import resolve_gguf
from fastllm.pipelines.round2_vllm.config import ExperimentConfig
from fastllm.pipelines.round2_vllm.dataloader import get_dataloader


def initialize_llm(model_path, tokenizer_path):
    import vllm

    print(f"Initializing vLLM with model: {model_path} and tokenizer: {tokenizer_path}")
    if "gemma" in model_path.lower():
        raise NotImplementedError("Gemma models are not supported in this setup (fp8 KV cache).")
    extra = {}
    if os.path.exists(os.path.join(tokenizer_path, "config.json")):
        # Read the model config from the exported HF checkpoint instead of parsing it out of
        # the GGUF: transformers < 4.53 cannot parse Qwen3 GGUF configs (vLLM 0.8.5 needs 4.51).
        extra["hf_config_path"] = tokenizer_path
    return vllm.LLM(
        model_path,
        **extra,
        gpu_memory_utilization=0.9,
        tokenizer=tokenizer_path,
        dtype="half",
        enable_prefix_caching=True,
        max_model_len=8192,
        max_num_seqs=8,
        enforce_eager=True,
        # Submitted: "fp8" (E4M3). Ampere GPUs such as the A100 lack E4M3 and need "fp8_e5m2".
        kv_cache_dtype=os.environ.get("FASTLLM_KV_CACHE_DTYPE", "fp8"),
        enable_chunked_prefill=True,
        max_num_batched_tokens=8192,
    )


def vllm_setup(config: ExperimentConfig):
    """Make sure the quantised GGUF exists; return (model_path, tokenizer_path)."""
    print("Preparing models...", flush=True)
    for model_dict in config.MODEL_LIST:
        model_dict["GGUF_FILE"] = resolve_gguf(model_dict)
    info = config.MODEL_LIST[0]  # single model, as submitted
    model_path = info["GGUF_FILE"]
    tokenizer_path = info.get("TOKENIZER_PATH") or os.path.dirname(os.path.realpath(model_path))
    return model_path, tokenizer_path


def sampling_params(max_tokens: int):
    import vllm

    return vllm.SamplingParams(n=1, top_p=0.9, temperature=0, seed=777, skip_special_tokens=True, max_tokens=max_tokens)


def _clean(text: str) -> str:
    return text.replace("<end_of_turn>", "").strip().replace("<think>", "").replace("</think>", "").strip()


def run_batch(model, prompts: List[str], router_config) -> List[tuple[str, int]]:
    outputs = model.generate(prompts, sampling_params=sampling_params(router_config.MAX_NEW_TOKENS), use_tqdm=True)
    return [(_clean(o.outputs[0].text), len(o.outputs[0].token_ids)) for o in outputs]


def warmup(config: ExperimentConfig, llm, samples: int = 3) -> None:
    import pandas as pd

    df = pd.read_csv(data_dir() / "public" / "fastllm-bench-100.csv").head(samples)
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "system", "content": "You are ChatGPT, an AI assistant. Answer as concisely as possible"},
             {"role": "user", "content": f"/nothink {q}"}],
            tokenize=False, add_generation_prompt=True,
        )
        for q in df["question"].tolist()
    ]
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params=sampling_params(100), use_tqdm=True)
    elapsed = time.perf_counter() - start
    tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    print(f"Warm-up: {len(prompts)} prompts, {tokens} output tokens, {tokens / elapsed:.1f} tokens/s", flush=True)


def vllm_call(model, questions: List[Dict], config: ExperimentConfig) -> List[Dict]:
    """Questions must already carry ``topic`` (see routing). Math questions try the
    Python tool first when ``USE_PYTHON_CODE`` is on and execution is allowed."""
    from fastllm.pipelines.round2_vllm.math_tool import solve_with_code
    from fastllm.tools.python_exec import code_execution_allowed

    original_order = {q["questionID"]: idx for idx, q in enumerate(questions)}
    meta = {q["questionID"]: q for q in questions}

    by_subject: dict = {}
    for q in questions:
        subject = str(q.get("topic") or q.get("subject") or "general").lower()
        by_subject.setdefault(subject, []).append(q)

    tokenizer = model.get_tokenizer()
    results, extras = [], {}
    for subject, subject_questions in by_subject.items():
        router_config = ExperimentConfig.get_topic_router_config(subject)
        remaining = subject_questions
        if subject in ("math", "algebra") and getattr(router_config, "USE_PYTHON_CODE", False):
            if code_execution_allowed():
                solved, remaining, extras_math = solve_with_code(model, subject_questions, router_config, config,
                                                                 sampling_params)
                extras.update(extras_math)
                for r in solved:
                    r.update(topic=subject, num_output_tokens=r.pop("code_tokens"))
                results.extend(solved)
                print(f"Python tool solved {len(solved)}/{len(subject_questions)} {subject} questions", flush=True)
            else:
                print("Note: USE_PYTHON_CODE is on but code execution is disabled "
                      "(set FASTLLM_ALLOW_CODE_EXECUTION=1); using direct generation for math.", flush=True)
        if not remaining:
            continue
        for batch in get_dataloader(remaining, tokenizer, config, subject=subject):
            ids = batch["questionID"]
            if hasattr(ids, "tolist"):
                ids = ids.tolist()
            for qid, (text, n_tokens) in zip(ids, run_batch(model, batch["prompt_template"], router_config)):
                extra = dict(extras.get(qid, {}))
                n_tokens += extra.pop("code_tokens", 0)
                results.append({"questionID": qid, "answer": text, "num_output_tokens": n_tokens,
                                "topic": subject, **extra})

    for r in results:
        q = meta.get(r["questionID"], {})
        r["topic_source"] = q.get("topic_source", "label")
        r["num_output_tokens"] = r.get("num_output_tokens", 0) + int(q.get("routing_tokens") or 0)
    return sorted(results, key=lambda x: original_order.get(x["questionID"], len(original_order)))
