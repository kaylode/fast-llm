"""Topic-routing accuracy.

The competition-era metric counted every history, geography or Chinese question
as correctly routed, whatever topic was predicted. Here the predicted topic is
compared with the gold label.

The scored submissions routed on the dataset's own ``subject``/``topic`` label,
not on a model prediction. Their answers carry ``topic_source="label"``. Scoring
those would compare the label with itself, so they are left out and reported as
such rather than shown as 100%.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Iterable, Optional

# Topics that share a route: the math prompt handles algebra; everything outside
# math/geography/history/chinese (e.g. "science") uses the default prompt.
TOPIC_ALIASES = {"algebra": "math", "mathematics": "math", "geo": "geography", "other": "general",
                 "science": "general"}


def normalize_topic(topic: Optional[str]) -> Optional[str]:
    if topic is None:
        return None
    if not isinstance(topic, str):
        return None
    t = topic.strip().lower()
    if not t or t in ("unknown", "nan", "none"):
        return None
    return TOPIC_ALIASES.get(t, t)


def gold_topic(question: dict) -> Optional[str]:
    return normalize_topic(question.get("topic") or question.get("subject"))


# The pipelines have three distinct prompts: math, Chinese, and a shared concise-answer
# prompt for everything else. Route accuracy measures whether a question got the right prompt.
def to_route(topic: Optional[str]) -> Optional[str]:
    if topic is None:
        return None
    return topic if topic in ("math", "chinese") else "general"


def gold_route(question: dict) -> Optional[str]:
    return to_route(gold_topic(question))


def routing_accuracy(pairs: Iterable[tuple[dict, dict]]) -> dict:
    """``pairs`` are (question, answer) dicts. Returns accuracy and a confusion count."""
    correct = total = from_labels = no_gold = route_correct = 0
    confusion: dict = defaultdict(Counter)
    for question, answer in pairs:
        if answer.get("topic_source") == "label":  # rules / llm / external predictions are scored
            from_labels += 1
            continue
        gold = gold_topic(question)
        if gold is None:
            no_gold += 1
            continue
        pred = normalize_topic(answer.get("topic")) or "<none>"
        confusion[gold][pred] += 1
        total += 1
        correct += int(pred == gold)
        route_correct += int(to_route(pred) == to_route(gold))
    return {
        "routing_accuracy": correct / total if total else None,
        # whether each question got the right prompt (math / chinese / everything else)
        "route_accuracy": route_correct / total if total else None,
        "routing_evaluated": total,
        "routing_skipped_label_routed": from_labels,
        "routing_skipped_no_gold": no_gold,
        "routing_confusion": {g: dict(c) for g, c in confusion.items()},
    }
