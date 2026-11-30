"""Run a pipeline over a question set and evaluate it, writing a self-contained run directory:

    results/<run>/
        config.json          what was run (pipeline settings, data files, judge, flags)
        environment.json     git commit, package versions, hardware, allowlisted env vars
        predictions.jsonl    raw pipeline outputs
        judgments.jsonl      one scored record per question
        metrics.json         aggregate metrics (accuracy, breakdowns, alignment, tokens/s)
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from fastllm.data.load_data import load_questions_from_file
from fastllm.evaluation import MetricEvaluation
from fastllm.evaluation.seed import seed_everything
from fastllm.evaluation.tracking import RunTracker, make_run_dir, write_json, write_jsonl


@dataclass
class BenchmarkOptions:
    pipeline: str
    data: list[str] = field(default_factory=list)
    limit: Optional[int] = None
    judge: str = "none"
    judge_kwargs: dict = field(default_factory=dict)
    evaluate_routing: Optional[bool] = None  # default: the pipeline's TOPIC_ROUTING setting
    strict_alignment: bool = False
    results_dir: str = "results"
    name: Optional[str] = None
    use_wandb: bool = False
    seed: int = 42


def evaluate_and_save(run_dir: Path, tracker: RunTracker, questions, answers, elapsed, judge, judge_kwargs,
                      evaluate_routing, strict_alignment) -> dict:
    evaluator = MetricEvaluation(judge=judge, judge_kwargs=judge_kwargs, evaluate_routing=evaluate_routing,
                                 strict_alignment=strict_alignment)
    metrics, records = evaluator(questions, answers, elapsed_time=elapsed)
    write_jsonl(run_dir / "judgments.jsonl", records)
    write_json(run_dir / "metrics.json", metrics)
    tracker.log(metrics)
    return metrics


def run_benchmark(opts: BenchmarkOptions) -> tuple[Path, dict]:
    from fastllm.pipelines import load_pipeline, pipeline_config

    seed_everything(opts.seed)
    pipe_cfg = pipeline_config(opts.pipeline)
    data_files = opts.data or pipe_cfg.get("datasets", [])
    if not data_files:
        raise ValueError("No question files given (--data) and the pipeline config lists none.")
    evaluate_routing = opts.evaluate_routing if opts.evaluate_routing is not None else bool(pipe_cfg.get("TOPIC_ROUTING"))

    questions = load_questions_from_file(data_files, limit=opts.limit)
    run_dir = make_run_dir(opts.results_dir, opts.name or f"{opts.pipeline}-{time.strftime('%Y%m%d-%H%M%S')}")
    config = {
        "pipeline": opts.pipeline, "pipeline_config": pipe_cfg, "data": data_files, "num_questions": len(questions),
        "limit": opts.limit, "judge": opts.judge, "judge_kwargs": opts.judge_kwargs, "seed": opts.seed,
        "evaluate_routing": evaluate_routing, "strict_alignment": opts.strict_alignment,
    }
    tracker = RunTracker(run_dir, config, use_wandb=opts.use_wandb, tags=[opts.pipeline, f"judge:{opts.judge}"])
    print(f"Run directory: {run_dir}  ({len(questions)} questions)", flush=True)

    pipeline = load_pipeline(opts.pipeline)
    try:
        start = time.perf_counter()
        answers = pipeline([dict(q) for q in questions])  # pipelines get copies; the gold data stays untouched
        elapsed = time.perf_counter() - start
    finally:
        if hasattr(pipeline, "close"):
            pipeline.close()
    print(f"Total inference time: {elapsed:.2f} s", flush=True)
    write_jsonl(run_dir / "predictions.jsonl", answers)

    metrics = evaluate_and_save(run_dir, tracker, questions, answers, elapsed, opts.judge, opts.judge_kwargs,
                                evaluate_routing, opts.strict_alignment)
    tracker.finish()
    return run_dir, metrics
