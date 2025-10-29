from typing import *
from .llm_judge import JudgeModel
from .exact_match import ExactMatchMetric
import os

class MetricEvaluation:
    def __init__(self):
        self.metrics = {
            "exact_match": ExactMatchMetric(),
            "llm_judge": JudgeModel(
                os.environ.get("MODEL_CACHE_DIR", "/home/support/llm/"),
                os.environ.get("JUDGE_LLM", "google/gemma-3-270m-it"),
                max_new_tokens=int(os.environ.get("JUDGE_MAX_NEW_TOKENS", 100))
            )
        }

    def __call__(self, answers:List[dict], *args, **kwds):
        results = {}

        inputs = []
        predictions = []
        targets = []
        ids = []

        for q in answers:
            inputs.append(q['question'])
            ids.append(q['questionID'])
            predictions.append(q['answer'])
            targets.append(q['ground_truth'])

        for name, metric in self.metrics.items():
            results.update(metric(predictions, targets, ids=ids, inputs=inputs))
        return results