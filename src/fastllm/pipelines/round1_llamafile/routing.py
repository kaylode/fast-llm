"""Topic routing for round 1.

``route_by_label`` is what the scored submission did (``classify_question_topic_new``).
It takes the topic from the question's own ``subject``/``topic`` field, so no
model prediction is involved. Answers are tagged ``topic_source="label"``, so
routing accuracy is never reported for them.

``classify_question_topic`` (the default since the competition) asks the model to classify each question through
the llamafile server (grammar-constrained for non-Qwen models). Answers are
tagged ``topic_source="llm"``, and routing accuracy is measured against the
gold labels.
"""

from __future__ import annotations

import random
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

from fastllm.pipelines.round1_llamafile.config import ExperimentConfig

TOPICS = ("math", "algebra", "geography", "history", "chinese")
_GRAMMAR = r'''
root ::= answer
answer ::= ("math" | "algebra" | "geography" | "history" | "chinese" | "other")
'''


def route_by_label(questions: list[dict]) -> list[dict]:
    """Copy each question, setting ``topic`` from its own label (default 'general')."""
    routed = []
    for q in questions:
        label = q.get("topic") or q.get("subject") or "general"
        routed.append({**q, "topic": str(label).lower(), "topic_source": "label"})
    return routed


def _classify_one(question: str, config: ExperimentConfig) -> tuple[str, int]:
    cfg = config.Routers.TopicRouting
    port = random.choice(cfg.PORTS)
    prompt_text = cfg.PROMPT.format(question=question)
    payload = {"messages": [{"role": "system", "content": cfg.SYSTEM_PROMPT}], "n_predict": 5}
    if config.PORT_TO_MODEL[port].startswith("Qwen"):
        prompt_text = "/no_think " + prompt_text
    else:
        payload["grammar"] = _GRAMMAR
    payload["messages"].append({"role": "user", "content": prompt_text})
    try:
        resp = requests.post(f"http://localhost:{port}/v1/chat/completions", json=payload, timeout=30)
        body = resp.json()
        tokens = int((body.get("usage") or {}).get("completion_tokens") or 0)
        return parse_topic(body["choices"][0]["message"]["content"]), tokens
    except Exception as e:
        print(f"Topic classification failed: {e}")
        return "general", 0


def parse_topic(text: str) -> str:
    t = text.replace("<end_of_turn>", "").replace("<think>", "").replace("</think>", "").strip().lower()
    t = t.strip(" .:\"'`\n")
    first = t.split()[0] if t.split() else ""
    return first if first in TOPICS else "general"


def classify_question_topic(questions: list[dict], config: ExperimentConfig) -> list[dict]:
    """Classify every question with the model, in parallel. Returns copies tagged ``topic_source='llm'``."""
    results: list = [None] * len(questions)
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=config.Routers.N_WORKERS) as executor, \
            tqdm(total=len(questions), desc="Classifying topics") as bar:
        futures = {executor.submit(_classify_one, q["question"], config): i for i, q in enumerate(questions)}
        for future in as_completed(futures):
            i = futures[future]
            try:
                topic, tokens = future.result(timeout=config.PROCESS_REQUEST_TIMEOUT)
            except Exception:
                topic, tokens = "general", 0
            with lock:
                results[i] = {**questions[i], "topic": topic, "topic_source": "llm", "routing_tokens": tokens}
                bar.update(1)
    return results
