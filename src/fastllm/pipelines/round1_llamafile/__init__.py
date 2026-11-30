"""See load.py. Imported lazily so heavy backends load only when the pipeline is used."""


def loadPipeline():
    from fastllm.pipelines.round1_llamafile.load import loadPipeline as _load

    return _load()
