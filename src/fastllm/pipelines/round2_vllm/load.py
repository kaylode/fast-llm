"""Round 2 pipeline: ``loadPipeline()`` returns a callable ``questions -> answers``.

The submission forced ``CUDA_VISIBLE_DEVICES=0``, ``NCCL_SOCKET_IFNAME=eth0``,
``NCCL_P2P_DISABLE``/``NCCL_IB_DISABLE``, ``FI_PROVIDER=sockets`` and
``RAY_ADDRESS`` at import time to suit the competition cluster. Those belong to
the environment you run in, so they are no longer set here.
"""

from __future__ import annotations

import gc
import multiprocessing
import os
import queue as queue_module

from fastllm.pipelines.round2_vllm.config import loadConfig

os.environ.setdefault("VLLM_USE_V1", "1")


def _setup_worker(config, queue):
    from fastllm.pipelines.round2_vllm.vllm_setup import vllm_setup

    try:
        queue.put(vllm_setup(config))
    except Exception as e:  # pass the error back to the parent
        queue.put(e)


class MyModel:
    def __init__(self, config=None):
        from fastllm.pipelines.round2_vllm.vllm_setup import initialize_llm, warmup

        self.config = config or loadConfig()
        print("Starting vLLM setup...", flush=True)
        # Export/quantise in a child process so its torch/HF memory is released before vLLM starts.
        queue = multiprocessing.Queue()
        p = multiprocessing.Process(target=_setup_worker, args=(self.config, queue))
        p.start()
        result = None
        while result is None:
            try:
                result = queue.get(timeout=5)
            except queue_module.Empty:
                if not p.is_alive():
                    break
        p.join()
        if isinstance(result, Exception):
            raise result
        if result is None or p.exitcode != 0:
            raise RuntimeError(f"vllm_setup process failed with exit code {p.exitcode}")
        model_path, tokenizer_path = result
        gc.collect()
        self.llm = initialize_llm(model_path, tokenizer_path)
        print("vLLM engine ready.", flush=True)
        if self.config.WARMUP_SAMPLES:
            warmup(self.config, self.llm, samples=self.config.WARMUP_SAMPLES)

    def __call__(self, questions: list[dict]) -> list[dict]:
        from fastllm.pipelines.round2_vllm import routing
        from fastllm.pipelines.round2_vllm.vllm_setup import vllm_call

        print(f"Received {len(questions)} questions for inference.", flush=True)
        mode = getattr(self.config, "ROUTING_MODE", "label")
        if mode == "llm":
            questions = routing.classify_question_topic(self.llm, questions, self.config)
        elif mode == "rules":
            from fastllm.pipelines.common.rule_routing import route_by_rules

            questions = route_by_rules(questions)
        else:
            questions = routing.route_by_label(questions)
        results = vllm_call(model=self.llm, questions=questions, config=self.config)
        for r in results:
            r["answer"] = str(r["answer"])
        return results


def loadPipeline():
    return MyModel()
