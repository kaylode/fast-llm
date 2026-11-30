"""Match predictions to questions by ID, reporting every inconsistency.

The competition-era evaluator sorted answers by ``question_ids.index(...)`` and
then ``zip``-ed them with the questions. That crashed on unknown IDs, and a
missing answer silently dropped the last question and shifted every later answer
onto the wrong question. Here each question is looked up by ID, and every
missing, duplicated, unknown or failed prediction is counted rather than hidden.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Iterable


def normalize_id(value: Any) -> Hashable:
    """Make IDs from pandas/numpy/torch compare equal to plain Python values."""
    if hasattr(value, "item") and callable(value.item):
        try:
            value = value.item()
        except (ValueError, TypeError):
            pass
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value


@dataclass
class AlignedPair:
    question: dict
    answer: dict
    missing: bool = False  # no prediction was returned for this question
    failed: bool = False  # a prediction was returned but carries an error / no answer text


@dataclass
class AlignmentReport:
    pairs: list[AlignedPair]
    missing_ids: list = field(default_factory=list)
    duplicate_ids: list = field(default_factory=list)
    unknown_ids: list = field(default_factory=list)
    failed_ids: list = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing_ids or self.duplicate_ids or self.unknown_ids or self.failed_ids)

    def summary(self) -> dict:
        return {
            "num_questions": len(self.pairs),
            "num_missing": len(self.missing_ids),
            "num_duplicate": len(self.duplicate_ids),
            "num_unknown": len(self.unknown_ids),
            "num_failed": len(self.failed_ids),
            "missing_ids": self.missing_ids,
            "duplicate_ids": self.duplicate_ids,
            "unknown_ids": self.unknown_ids,
            "failed_ids": self.failed_ids,
        }


class AlignmentError(ValueError):
    pass


def align_predictions(questions: Iterable[dict], answers: Iterable[dict], strict: bool = False) -> AlignmentReport:
    """Pair each question with its prediction, keeping the question order.

    - Question IDs must be unique (otherwise scoring is ambiguous): raises ``AlignmentError``.
    - Missing prediction: the question is kept with an empty answer and ``missing=True`` (scores 0).
    - Duplicate predictions: the first one is used and the ID is reported.
    - Predictions for IDs not in the question set are dropped and reported.
    - A prediction without an ``answer`` string or with an ``error`` is kept but flagged ``failed``.

    With ``strict=True`` any of these inconsistencies raises ``AlignmentError``.
    """
    questions = list(questions)
    question_ids = [normalize_id(q["questionID"]) for q in questions]
    seen: set = set()
    dup_questions = [qid for qid in question_ids if qid in seen or seen.add(qid)]
    if dup_questions:
        raise AlignmentError(f"Question IDs must be unique; duplicated: {sorted(set(dup_questions), key=str)}")

    known = set(question_ids)
    by_id: dict = {}
    report = AlignmentReport(pairs=[])
    for ans in answers:
        aid = normalize_id(ans.get("questionID"))
        if aid not in known:
            report.unknown_ids.append(aid)
        elif aid in by_id:
            report.duplicate_ids.append(aid)
        else:
            by_id[aid] = ans

    for qid, question in zip(question_ids, questions):
        ans = by_id.get(qid)
        if ans is None:
            report.missing_ids.append(qid)
            report.pairs.append(AlignedPair(question=question, answer={"questionID": qid, "answer": ""}, missing=True))
            continue
        text = ans.get("answer")
        failed = not isinstance(text, str) or bool(ans.get("error"))
        if failed:
            report.failed_ids.append(qid)
            ans = {**ans, "answer": text if isinstance(text, str) else ""}
        report.pairs.append(AlignedPair(question=question, answer=ans, failed=failed))

    if strict and not report.ok:
        raise AlignmentError(f"Predictions do not line up with questions: {report.summary()}")
    return report
