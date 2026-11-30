"""Round 1 pipeline: ``loadPipeline()`` returns a callable ``questions -> answers``.

This keeps the competition interface: each question is a dict with
``questionID`` and ``question``; each answer a dict with ``questionID`` and ``answer``.
"""

from __future__ import annotations

from fastllm.pipelines.common.rule_routing import route_by_rules
from fastllm.pipelines.round1_llamafile import routing, server
from fastllm.pipelines.round1_llamafile.config import loadConfig


class MyModel:
    def __init__(self, config=None):
        self.config = config or loadConfig()
        self.processes = []
        print("Starting LlamaFile setup...", flush=True)
        ok, self.processes = server.llamafile_setup(self.config)
        if not ok:
            self.close()
            raise RuntimeError("LlamaFile server failed to start; see the logs in FASTLLM_LOG_DIR.")
        print("LlamaFile servers started successfully.", flush=True)
        if self.config.WARMUP_SAMPLES:
            server.warmup(self.config, self.config.WARMUP_SAMPLES)

    def __call__(self, questions: list[dict]) -> list[dict]:
        config = self.config
        print(f"Received {len(questions)} questions for inference.", flush=True)
        all_questions = list(questions)
        if config.TOPIC_ROUTING:
            if config.ROUTING_MODE == "llm":
                all_questions = routing.classify_question_topic(all_questions, config)
            elif config.ROUTING_MODE == "rules":
                all_questions = route_by_rules(all_questions)
            else:
                all_questions = routing.route_by_label(all_questions)
        if config.SORT_QUESTIONS:
            # by topic, then length, then text: groups similar prompts for the KV/prompt cache
            all_questions = sorted(
                all_questions, key=lambda x: (x.get("topic", ""), len(x["question"].split()), x["question"])
            )
        results = server.llamafile_call(questions=all_questions, config=config)
        print(f"Completed inference for {len(results)} questions.", flush=True)
        if config.SORT_QUESTIONS:
            order = {q["questionID"]: i for i, q in enumerate(questions)}
            results = sorted(results, key=lambda r: order.get(r["questionID"], len(order)))
        return results

    def close(self) -> None:
        if self.processes:
            print("Shutting down LlamaFile servers...", flush=True)
            server.shutdown(self.processes)
            self.processes = []

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def loadPipeline():
    return MyModel()
