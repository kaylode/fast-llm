"""Score breakdowns by dataset, topic and question type."""

from __future__ import annotations

from collections import defaultdict
from typing import Iterable


def mean_by(records: Iterable[dict], key: str, score_key: str = "score") -> dict:
    totals: dict = defaultdict(lambda: [0.0, 0])
    for rec in records:
        group = rec.get(key)
        group = "unknown" if group is None or (isinstance(group, float) and group != group) else str(group)
        totals[group][0] += float(rec.get(score_key, 0) or 0)
        totals[group][1] += 1
    return {g: (t / n if n else 0.0) for g, (t, n) in sorted(totals.items())}


def breakdowns(records: list[dict], score_key: str = "score") -> dict:
    return {
        "score_per_dataset": mean_by(records, "dataset_name", score_key),
        "score_per_topic": mean_by(records, "topic", score_key),
        "score_per_question_type": mean_by(records, "question_type", score_key),
    }
