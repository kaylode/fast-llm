class BaseMetric:
    def __call__(self, predictions, targets, *args, **kwargs):
        raise NotImplementedError("Subclasses should implement this method.")
