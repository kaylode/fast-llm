"""Hugging Face Transformers reference baseline (batched ``generate``).

Fixed relative to the competition version:
- it imported ``.convert_hf_to_gguf`` from a module that was not in its
  directory, so it failed on import;
- it walked ``/app`` and ``/home/appuser``, printed every environment variable
  (including secrets), re-saved the whole model to ``./exported`` on every
  load, and ``pip install``-ed bitsandbytes at runtime. None of that happens now;
- batched generation now pads on the left, as decoder-only models need.
  Right padding put pad tokens between the prompt and the generated answer;
- ``num_output_tokens`` counts generated tokens up to EOS, not words.
"""

from __future__ import annotations

import time

from fastllm.paths import model_cache_dir
from fastllm.pipelines.hf_baseline.config import ASSISTANT_PAIRS, HFBaselineConfig, loadConfig

SYSTEM_PROMPT = """You are a concise and accurate question-answering assistant.
Your task is to answer the question directly and briefly, without providing any explanation or extra text.

Instructions:

- The question will be about math, geography, or history.
- Always give a short, factual, and correct answer — no reasoning or justification.
- If the question is multiple choice, respond only with the correct option letter or text.
- If the question is math-related, you may reason briefly but then output the final numeric or symbolic answer.
- Do not include phrases like “The answer is…”, just the answer itself.
- Keep the response as short as possible"""

PROMPT = "Please provide a brief answer to the following question: {question}"

SYSTEM_PROMPT_RAG = """You are a concise and factual question-answering assistant.
Your task is to answer questions based on the given context and your knowledge, providing a short and accurate answer only.

Instructions:

- Use the context only if it helps answer the question correctly.
- If the context is irrelevant or empty, answer based on your factual knowledge.
- The question will be about math, geography, or history.
- Always give a brief, factual, and correct answer — no explanations, reasoning, or extra words.
- If the question is multiple choice, reply only with the correct option letter or text.
- For math questions, you may think through reasoning internally but output only the final numeric or symbolic answer.
- Keep the response as short as possible. Your final output must be just the answer, nothing else."""

PROMPT_RAG = """Given the context as follows:
```
{context}
```

Please provide a brief answer to the following question:
```
{question}
```"""


def _load_model(cfg: HFBaselineConfig, name: str, device_map: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    from fastllm.compat import dtype_kwarg

    cache_dir = model_cache_dir()
    kwargs: dict = {"cache_dir": cache_dir, "device_map": device_map,
                    **dtype_kwarg(torch.bfloat16 if cfg.USE_GPU else torch.float32)}
    tok_kwargs: dict = {"cache_dir": cache_dir}
    if cfg.GGUF_FILE and name == cfg.MODEL_NAME:
        kwargs["gguf_file"] = tok_kwargs["gguf_file"] = cfg.GGUF_FILE
    if cfg.ATTENTION_TYPE in ("flash_attention_2", "sdpa", "eager"):
        kwargs["attn_implementation"] = cfg.ATTENTION_TYPE
    if cfg.QUANTIZATION:
        if cfg.QUANTIZATION == 4:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
            )
        elif cfg.QUANTIZATION == 8:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_enable_fp32_cpu_offload=True)
        else:
            raise ValueError("QUANTIZATION must be 0, 4 or 8")
    tokenizer = AutoTokenizer.from_pretrained(name, **tok_kwargs)
    tokenizer.padding_side = "left"  # required for batched generation with decoder-only models
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return model, tokenizer


class MyModel:
    def __init__(self, config: HFBaselineConfig | None = None):
        import torch

        self.cfg = cfg = config or loadConfig()
        device_map = "auto" if cfg.USE_GPU and torch.cuda.is_available() else "cpu"
        print(f"Loading `{cfg.MODEL_NAME}` on {device_map}", flush=True)
        self.model, self.tokenizer = _load_model(cfg, cfg.MODEL_NAME, device_map)

        if cfg.USE_KV_CACHE in ("static", "1"):
            self.model.generation_config.cache_implementation = "static"
            self.model.generation_config.max_cache_len = 4096
        elif cfg.USE_KV_CACHE == "sliding_window" and hasattr(self.model.config, "sliding_window"):
            self.model.config.sliding_window = 2048

        self.assistant_model = self.assistant_tokenizer = None
        if cfg.SPECULATIVE_DECODING:
            assistant = cfg.ASSISTANT_MODEL_NAME or ASSISTANT_PAIRS.get(cfg.MODEL_NAME, "")
            if assistant:
                self.assistant_model, self.assistant_tokenizer = _load_model(cfg, assistant, device_map)
            else:
                print(f"No assistant model known for {cfg.MODEL_NAME}; speculative decoding disabled.")

        if cfg.TORCH_COMPILE and not cfg.QUANTIZATION:
            self.model = torch.compile(self.model, mode="max-autotune", fullgraph=True)

        self.retriever = None
        if cfg.USE_RAG not in ("0", ""):
            from fastllm.pipelines.hf_baseline.retrieval import get_retriever

            self.retriever = get_retriever(retriever_type=cfg.USE_RAG, device="cuda" if device_map == "auto" else "cpu")
            self.topk = 3

        if cfg.WARM_UP_INIT:
            for _ in range(3):
                self.get_batch_answers(["What is the significance of the Mona Lisa painting?"])

    def __call__(self, questions: list[dict]) -> list[dict]:
        answers = []
        bs = self.cfg.BATCH_SIZE
        for i in range(0, len(questions), bs):
            batch = questions[i:i + bs]
            start = time.perf_counter()
            outputs = self.get_batch_answers([q["question"] for q in batch])
            per_q = (time.perf_counter() - start) / len(batch)
            for q, (text, n_tokens) in zip(batch, outputs):
                answers.append({"questionID": q["questionID"], "answer": text,
                                "num_output_tokens": n_tokens, "time_elapsed": per_q})
        return answers

    def _messages(self, question: str) -> list[dict]:
        if self.retriever is not None:
            context = self.retriever.retrieve(query=question, top_k=self.topk)
            prompt = PROMPT_RAG.format(question=question, context=context.text.str.cat(sep="\n"))
            return [{"role": "system", "content": SYSTEM_PROMPT_RAG}, {"role": "user", "content": prompt}]
        return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": PROMPT.format(question=question)}]

    def get_batch_answers(self, questions: list[str]) -> list[tuple[str, int]]:
        import torch

        template_kwargs = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True,
                               padding=True, truncation=True, max_length=2048)
        if self.cfg.MODEL_NAME.lower().startswith("qwen"):
            template_kwargs["enable_thinking"] = False
        inputs = self.tokenizer.apply_chat_template([self._messages(q) for q in questions], **template_kwargs)
        inputs = inputs.to(self.model.device)

        gen_kwargs = dict(**inputs, max_new_tokens=self.cfg.MAX_NEW_TOKENS,
                          pad_token_id=self.tokenizer.pad_token_id, do_sample=False)
        if self.assistant_model is not None:
            gen_kwargs.update(assistant_model=self.assistant_model, tokenizer=self.tokenizer,
                              assistant_tokenizer=self.assistant_tokenizer)
        with torch.no_grad():
            outputs = self.model.generate(**gen_kwargs)

        prompt_len = inputs["input_ids"].shape[1]
        eos_ids = self.model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids]) | {self.tokenizer.eos_token_id}
        results = []
        for row in outputs:
            generated = row[prompt_len:].tolist()
            n = next((i for i, t in enumerate(generated) if t in eos_ids), len(generated))
            text = self.tokenizer.decode(generated[:n], skip_special_tokens=True)
            results.append((text.strip().replace("\n", " "), n))
        return results


def loadPipeline():
    return MyModel()
