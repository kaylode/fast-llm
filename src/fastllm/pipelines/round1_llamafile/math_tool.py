"""Math via generated Python: ask the Llamafile server for code, then run it.

Moved from the submission's ``coding.py``. Running the code uses
``fastllm.tools.python_exec`` and needs ``FASTLLM_ALLOW_CODE_EXECUTION=1``.
"""

from __future__ import annotations

from typing import Optional

from fastllm.pipelines.common.llamacpp_client import chat_completion
from fastllm.tools.python_exec import AnswerExtractor, PythonREPL, try_parse_code_answer


def request_code(system_prompt: str, user_prompt: str, question: str, port: int, max_new_tokens: int = 128,
                 max_completion_timeout: int = 60, model_name: str = "", previous_code: Optional[str] = None,
                 error: Optional[str] = None) -> tuple[str, Optional[int]]:
    prompt_text = user_prompt.format(question=question)
    if model_name.startswith("Qwen"):
        prompt_text = "/no_think " + prompt_text  # disable thinking
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": prompt_text}]
    if previous_code is not None and error is not None:
        messages.append({"role": "assistant", "content": f"```python\n{previous_code}\n```"})
        messages.append({"role": "user", "content": f"Your code resulted in an error:\n```\n{error}\n```\n"
                                                    "Please fix the code and provide the correct answer."})
    return chat_completion(port, messages, max_new_tokens=max_new_tokens, timeout=max_completion_timeout)


def solve_math_question_using_code(system_prompt: str, user_prompt: str, question: str, port: int, model_name: str,
                                   max_new_tokens: int = 128, max_completion_timeout: int = 60):
    """Returns (answer, code_exec_error, python_code, completion_tokens)."""
    response_text, tokens = request_code(system_prompt, user_prompt, question, port, max_new_tokens,
                                         max_completion_timeout, model_name)
    answer, code_exec_error, python_code = try_parse_code_answer(AnswerExtractor(), PythonREPL(), response_text)
    return answer, code_exec_error, python_code, tokens
