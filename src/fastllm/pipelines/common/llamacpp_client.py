"""Minimal client for the llama.cpp/llamafile OpenAI-compatible chat endpoint."""

from __future__ import annotations

from typing import Optional

import requests


def clean_output(text: str) -> str:
    text = text.replace("<end_of_turn>", "").strip()
    return text.replace("<think>", "").replace("</think>", "").strip()


def chat_completion(
    port: int,
    messages: list[dict],
    max_new_tokens: int,
    timeout: float,
    host: str = "localhost",
    extra: Optional[dict] = None,
) -> tuple[str, Optional[int]]:
    """Return (text, completion_tokens). ``completion_tokens`` comes from the server's
    ``usage`` block, so it is a real token count (None if the server omits it)."""
    payload = {
        "messages": messages,
        "model": "LLaMA_CPP",
        "stream": False,
        "n_predict": max_new_tokens,
        "max_tokens": max_new_tokens,
        "max_completion_tokens": max_new_tokens,
        "cache_prompt": True,
    }
    if extra:
        payload.update(extra)
    resp = requests.post(
        url=f"http://{host}:{port}/v1/chat/completions",
        headers={"Content-Type": "application/json"},
        json=payload,
        timeout=timeout,
    )
    resp.raise_for_status()
    body = resp.json()
    text = clean_output(body["choices"][0]["message"]["content"].strip())
    usage = body.get("usage") or {}
    tokens = usage.get("completion_tokens")
    return text, tokens if isinstance(tokens, int) else None
