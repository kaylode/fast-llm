"""Topic routing for round 2.

``route_by_label``: what the scored submission did. It groups questions by their own
``subject``/``topic`` label, with no model involved (``topic_source="label"``).

``classify_question_topic``: one batched vLLM call classifies every question from
its text alone, using the same TopicRouting prompt as round 1 (``topic_source="llm"``).
Gold labels on the input are ignored and overwritten. The tokens generated
for routing are recorded in ``routing_tokens``.
"""

from __future__ import annotations

from fastllm.pipelines.round1_llamafile.routing import parse_topic, route_by_label  # noqa: F401  (shared)

# Allowed classifier outputs ("other" is parsed as "general").
TOPICS = ("math", "algebra", "geography", "history", "chinese", "other")


def _sampling_params(max_tokens: int):
    import vllm

    kwargs = dict(n=1, temperature=0, max_tokens=max_tokens, skip_special_tokens=True, seed=777)
    # Constrain the output to the topic names when this vLLM version supports it.
    try:
        from vllm.sampling_params import StructuredOutputsParams

        return vllm.SamplingParams(structured_outputs=StructuredOutputsParams(choice=list(TOPICS)), **kwargs)
    except (ImportError, TypeError):
        pass
    try:
        from vllm.sampling_params import GuidedDecodingParams

        return vllm.SamplingParams(guided_decoding=GuidedDecodingParams(choice=list(TOPICS)), **kwargs)
    except (ImportError, TypeError):
        return vllm.SamplingParams(**kwargs)


def build_chat_prompts(tokenizer, system_prompt: str, user_template: str, questions: list[dict], no_think: bool = True):
    prompts = []
    for q in questions:
        user = user_template.format(question=q["question"])
        if no_think:
            user = "/no_think " + user
        prompts.append(tokenizer.apply_chat_template(
            [{"role": "system", "content": system_prompt}, {"role": "user", "content": user}],
            tokenize=False, add_generation_prompt=True,
        ))
    return prompts


def classify_question_topic(model, questions: list[dict], config) -> list[dict]:
    cfg = config.Routers.TopicRouting
    prompts = build_chat_prompts(model.get_tokenizer(), cfg.SYSTEM_PROMPT, cfg.PROMPT, questions)
    outputs = model.generate(prompts, sampling_params=_sampling_params(5), use_tqdm=True)
    routed = []
    for q, out in zip(questions, outputs):
        routed.append({**q, "topic": parse_topic(out.outputs[0].text), "topic_source": "llm",
                       "routing_tokens": len(out.outputs[0].token_ids)})
    return routed
