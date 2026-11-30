"""Evaluate predictions against a question set.

    evaluator = MetricEvaluation(judge="sglang", evaluate_routing=True)
    results, records = evaluator(questions, answers, elapsed_time=12.3)

``results`` holds the aggregate metrics and ``records`` one dict per question.
The evaluator works on predictions from any pipeline, or ones made outside it.
"""

from __future__ import annotations

import math
from typing import Callable, Optional

from fastllm.evaluation.alignment import align_predictions
from fastllm.evaluation.metrics.exact_match import ExactMatchMetric
from fastllm.evaluation.reporting import breakdowns
from fastllm.evaluation.routing_metrics import gold_topic, routing_accuracy
from fastllm.evaluation.tokens import summarize_output_tokens

MATH_TOPICS = ("math", "algebra")


def _clean(value) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value)


def build_judge(judge: str, judge_kwargs: Optional[dict] = None):
    """``judge`` is 'none', 'sglang' ('localhost' is the old alias), or 'hf:<model name>'."""
    judge_kwargs = {k: v for k, v in (judge_kwargs or {}).items() if v is not None}
    if judge in (None, "", "none"):
        return None
    if judge in ("sglang", "localhost"):
        from fastllm.evaluation.metrics.judge_sglang import JudgeModelLocalHost

        return JudgeModelLocalHost(**judge_kwargs)
    if judge.startswith("hf:"):
        from fastllm.evaluation.metrics.judge_hf import JudgeModel
        from fastllm.paths import model_cache_dir

        return JudgeModel(model_name=judge[3:], model_cache_dir=model_cache_dir(), **judge_kwargs)
    raise ValueError(f"Unknown judge {judge!r}: use 'none', 'sglang' or 'hf:<model>'")


def rule_based_score(topic: Optional[str], prediction: str, target: str) -> int:
    """Score used when no LLM judge runs: math grading for math, exact match otherwise."""
    if prediction.strip() == target.strip() and target.strip():
        return 1
    if topic in MATH_TOPICS and target:
        from fastllm.evaluation.metrics.math_grader import validate_math_answer

        try:
            return int(bool(validate_math_answer(target, prediction)["is_correct"]))
        except Exception:
            return 0
    return 0


class MetricEvaluation:
    def __init__(
        self,
        judge: str = "none",
        judge_kwargs: Optional[dict] = None,
        evaluate_routing: bool = False,
        strict_alignment: bool = False,
        judge_model=None,
    ):
        self.judge = judge_model if judge_model is not None else build_judge(judge, judge_kwargs)
        self.exact_match = ExactMatchMetric()
        self.evaluate_routing = evaluate_routing
        self.strict_alignment = strict_alignment

    def __call__(
        self,
        questions: list[dict],
        answers: list[dict],
        elapsed_time: Optional[float] = None,
        count_tokens: Optional[Callable[[str], int]] = None,
    ) -> tuple[dict, list[dict]]:
        report = align_predictions(questions, answers, strict=self.strict_alignment)

        records = []
        for pair in report.pairs:
            q, a = pair.question, pair.answer
            raw_topic = q.get("topic") or q.get("subject")
            rec = {
                "questionID": q["questionID"],
                "dataset_name": q.get("dataset_name", "unknown"),
                "topic": _clean(raw_topic).lower() or "unknown",
                "question_type": q.get("question_type", "unknown"),
                "question": _clean(q.get("question")),
                "ground_truth": _clean(q.get("ground_truth", q.get("answer"))),
                "answer": _clean(a.get("answer")),
                "predicted_topic": a.get("topic"),
                "topic_source": a.get("topic_source"),
                "missing": pair.missing,
                "failed": pair.failed,
            }
            for extra in ("python_code", "code_exec_error", "error", "num_output_tokens"):
                if extra in a:
                    rec[extra] = a[extra]
            records.append(rec)

        preds = [r["answer"] for r in records]
        targets = [r["ground_truth"] for r in records]
        results: dict = {"num_samples": len(records), "alignment": report.summary()}
        results.update(self.exact_match(preds, targets))

        if self.judge is not None:
            judged = self.judge(
                preds, targets,
                inputs=[r["question"] for r in records],
                ids=[r["questionID"] for r in records],
                topics=[r["topic"] for r in records],
            )
            details = judged.get("detail", [])
            if len(details) != len(records):
                raise RuntimeError(f"Judge returned {len(details)} verdicts for {len(records)} questions")
            for rec, det in zip(records, details):
                if det.get("questionID") != rec["questionID"]:
                    raise RuntimeError("Judge verdicts are out of order")
                rec["score"] = int(det.get("score", 0))
                for k in ("context", "analysis", "justification"):
                    if k in det:
                        rec[f"judge_{k}"] = det[k]
            results["scoring"] = "llm_judge"
        else:
            for rec in records:
                rec["score"] = rule_based_score(rec["topic"], rec["answer"], rec["ground_truth"])
            results["scoring"] = "rule_based"

        # Missing or failed predictions never earn credit.
        for rec in records:
            if rec["missing"] or rec["failed"]:
                rec["score"] = 0

        results["accuracy"] = sum(r["score"] for r in records) / len(records) if records else 0.0
        results.update(breakdowns(records))

        if self.evaluate_routing:
            results.update(routing_accuracy((p.question, p.answer) for p in report.pairs))

        results.update(summarize_output_tokens([p.answer for p in report.pairs], elapsed_time, count_tokens))
        if elapsed_time is not None:
            results["execution_time"] = elapsed_time
            results["execution_time_per_sample"] = elapsed_time / len(records) if records else None
        return results, records


__all__ = ["MetricEvaluation", "build_judge", "rule_based_score", "gold_topic"]
