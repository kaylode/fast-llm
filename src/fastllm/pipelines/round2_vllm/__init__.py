"""See load.py. Imported lazily so heavy backends load only when the pipeline is used."""


def loadPipeline():
    from fastllm.pipelines.round2_vllm.load import loadPipeline as _load

    return _load()
