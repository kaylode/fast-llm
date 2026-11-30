"""Math via generated Python for round 2 (vLLM).

1. One batched vLLM call asks for Python code for every math question
   (``PYTHON_SYSTEM_PROMPT`` / ``PYTHON_PROMPT``).
2. Each code block runs through ``fastllm.tools.python_exec`` (needs
   ``FASTLLM_ALLOW_CODE_EXECUTION=1``), in parallel threads.
3. If the code runs and prints something, that output is the answer. For multiple-choice
   questions with ``MATCH_CHOICES`` on, the printed value is mapped to its option
   ("B. 93", see ``fastllm.tools.answer_format``). If no single option matches, or the
   code fails, the question goes back to the normal math prompt.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from fastllm.pipelines.round2_vllm.routing import build_chat_prompts
from fastllm.tools.answer_format import match_choice, parse_options
from fastllm.tools.python_exec import AnswerExtractor, PythonREPL, try_parse_code_answer


def solve_with_code(model, questions: list[dict], router_config, config, sampling_params_fn):
    """Returns (solved_answers, unsolved_questions, extras) where ``extras`` maps
    questionID -> code-tool fields (and tokens spent) for the unsolved ones."""
    max_tokens = getattr(router_config, "MAX_NEW_TOKENS_PYTHON", router_config.MAX_NEW_TOKENS)
    prompts = build_chat_prompts(model.get_tokenizer(), router_config.PYTHON_SYSTEM_PROMPT,
                                 router_config.PYTHON_PROMPT, questions)
    outputs = model.generate(prompts, sampling_params=sampling_params_fn(max_tokens), use_tqdm=True)
    texts = [o.outputs[0].text for o in outputs]
    code_tokens = [len(o.outputs[0].token_ids) for o in outputs]

    executor, extractor = PythonREPL(), AnswerExtractor()
    with ThreadPoolExecutor(max_workers=max(1, config.Routers.N_WORKERS)) as pool:
        parsed = list(pool.map(lambda t: try_parse_code_answer(extractor, executor, t), texts))

    match = getattr(router_config, "MATCH_CHOICES", False)
    solved, unsolved, extras = [], [], {}
    for q, (answer, error, code), n_tokens in zip(questions, parsed, code_tokens):
        fields = {"python_code": code, "code_exec_error": error, "stdout": answer, "code_tokens": n_tokens}
        if error is None and answer not in (None, "") and match and parse_options(q["question"]):
            choice = match_choice(q["question"], answer)
            fields["choice_matched"] = choice is not None
            answer = choice  # None -> unsolved: no single option matches the computed value
        if error is None and answer not in (None, ""):
            solved.append({"questionID": q["questionID"], "answer": str(answer), **fields})
        else:
            unsolved.append(q)
            extras[q["questionID"]] = fields
    return solved, unsolved, extras
