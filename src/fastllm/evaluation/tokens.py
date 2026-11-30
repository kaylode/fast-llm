"""Output-token accounting.

The competition-era logger counted ``len(answer.split())``, which counts
whitespace-separated words, not model tokens. That gives words/s rather than
tokens/s, and it is meaningless for Chinese, which has no spaces.

Pipelines now report the real number of generated tokens per answer
(``num_output_tokens``, taken from the backend: vLLM ``token_ids``, the
llama.cpp ``usage.completion_tokens``, or the HF generate output). If that is
missing, a tokenizer can be supplied. Otherwise no token throughput is reported.
Word counts are kept under their own name so the historical numbers can still be
compared.
"""

from __future__ import annotations

from typing import Callable, Iterable, Optional

TOKEN_FIELD = "num_output_tokens"


def summarize_output_tokens(
    answers: Iterable[dict],
    elapsed_seconds: Optional[float] = None,
    count_tokens: Optional[Callable[[str], int]] = None,
) -> dict:
    answers = list(answers)
    total_tokens = 0
    n_backend = n_tokenizer = n_unknown = 0
    total_words = 0

    for ans in answers:
        text = ans.get("answer") if isinstance(ans.get("answer"), str) else ""
        total_words += len(text.split())
        n = ans.get(TOKEN_FIELD)
        if isinstance(n, int) and not isinstance(n, bool) and n >= 0:
            total_tokens += n
            n_backend += 1
        elif count_tokens is not None:
            total_tokens += int(count_tokens(text))
            n_tokenizer += 1
        else:
            n_unknown += 1

    if not answers:
        method = "none"
    elif n_unknown:
        method = "unavailable"
    elif n_tokenizer and n_backend:
        method = "backend+tokenizer"
    elif n_tokenizer:
        method = "tokenizer"
    else:
        method = "backend"

    out: dict = {
        "token_count_method": method,
        "num_answers_without_token_count": n_unknown,
        "output_words": total_words,
    }
    has_tokens = method not in ("unavailable", "none")
    out["output_tokens"] = total_tokens if has_tokens else None
    if answers and has_tokens:
        out["avg_output_tokens"] = total_tokens / len(answers)
    if elapsed_seconds and elapsed_seconds > 0:
        out["words_per_second"] = total_words / elapsed_seconds
        out["tokens_per_second"] = total_tokens / elapsed_seconds if has_tokens else None
        out["requests_per_second"] = len(answers) / elapsed_seconds
    return out
