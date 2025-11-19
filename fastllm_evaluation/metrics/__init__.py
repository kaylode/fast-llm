from typing import *
from .llm_judge import JudgeModel
from .llm_judge_localhost import JudgeModelLocalHost
from .exact_match import ExactMatchMetric

class MetricEvaluation:
    def __init__(self, judge_model_name:str, judge_model_kwargs:dict={}):
        self.metrics = {
            "exact_match": ExactMatchMetric(),
        }
        if "localhost" in judge_model_name:
            self.metrics["llm_judge_localhost"] = JudgeModelLocalHost(
                **judge_model_kwargs
            )
        else:
            self.metrics["llm_judge"] = JudgeModel(
                model_name=judge_model_name,
                **judge_model_kwargs
            )

    def __call__(self, answers:List[dict], *args, **kwds):
        results = {}

        inputs = []
        predictions = []
        targets = []
        ids = []
        topics = []

        for q in answers:
            inputs.append(q['question'])
            ids.append(q['questionID'])
            predictions.append(q['answer'])
            targets.append(q['ground_truth'])
            if 'topic' in q:
                topics.append(q['topic'])

        if len(topics) != len(inputs):
            topics = None

        for name, metric in self.metrics.items():
            results.update(metric(predictions, targets, ids=ids, inputs=inputs, topics=topics))
        return results