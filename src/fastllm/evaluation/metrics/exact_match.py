from .base import BaseMetric


class ExactMatchMetric(BaseMetric):

    def __call__(self, predictions, targets, *args, **kwargs):
        correct = sum(p == t for p, t in zip(predictions, targets))
        return {
            "exact_match": correct / len(targets) if targets else 0.0
        }
