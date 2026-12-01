"""``fastllm`` command line.

    fastllm pipelines
    fastllm run configs/experiments/round2-gpu.yaml [--only benchmark|judge] [--dry-run]
    fastllm benchmark --pipeline round1-llamafile [--data public/fastllm-bench-100.csv] [--judge sglang]
    fastllm evaluate --predictions results/run/predictions.jsonl --data public/fastllm-bench-100.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys

SUMMARY_KEYS = ("num_samples", "accuracy", "exact_match", "scoring", "routing_accuracy",
                "token_count_method", "tokens_per_second", "words_per_second", "execution_time")


def _judge_kwargs(args) -> dict:
    return {"batch_size": args.judge_batch_size, "temperature": args.judge_temperature,
            "max_new_tokens": args.judge_max_tokens}


def _add_eval_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", nargs="+", default=[], help="question files (CSV/XLSX); relative to FASTLLM_DATA_DIR")
    p.add_argument("--limit", type=int, help="only the first N questions")
    p.add_argument("--judge", default="none", help="none | sglang | hf:<model>  (default: none = rule-based scoring)")
    p.add_argument("--judge-batch-size", type=int, default=32)
    p.add_argument("--judge-temperature", type=float, default=None)
    p.add_argument("--judge-max-tokens", type=int, default=None)
    routing = p.add_mutually_exclusive_group()
    routing.add_argument("--evaluate-routing", dest="evaluate_routing", action="store_true", default=None)
    routing.add_argument("--no-evaluate-routing", dest="evaluate_routing", action="store_false")
    p.add_argument("--strict", action="store_true", help="fail if predictions and questions do not line up")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--name", help="run directory name (default: <pipeline>-<timestamp>)")
    p.add_argument("--wandb", action="store_true", help="also log metrics to Weights & Biases")


def _print_summary(run_dir, metrics: dict) -> None:
    print(json.dumps({k: metrics.get(k) for k in SUMMARY_KEYS if k in metrics}, indent=2))
    align = metrics.get("alignment", {})
    if any(align.get(k) for k in ("num_missing", "num_duplicate", "num_unknown", "num_failed")):
        print("WARNING: predictions did not line up cleanly:", {k: v for k, v in align.items() if k.startswith("num_")})
    print(f"Results written to {run_dir}")


def main(argv=None) -> int:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass

    parser = argparse.ArgumentParser(prog="fastllm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("pipelines", help="list available pipelines")

    b = sub.add_parser("benchmark", help="run a pipeline on a question set and evaluate it")
    b.add_argument("--pipeline", required=True)
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--allow-code-exec", action="store_true",
                   help="let the math Python tool run model-generated code (see fastllm.tools.python_exec)")
    _add_eval_args(b)

    r = sub.add_parser("run", help="run an experiment config (benchmark, then each judge)")
    r.add_argument("config", help="experiment YAML, e.g. configs/experiments/round2-gpu.yaml")
    r.add_argument("--only", choices=["benchmark", "judge"], help="run just one step")
    r.add_argument("--name", help="override the run name from the config")
    r.add_argument("--limit", type=int, help="override the number of questions (e.g. for a smoke test)")
    r.add_argument("--data", nargs="+", help="override the question files from the config")
    r.add_argument("--dry-run", action="store_true", help="print the steps without running them")

    e = sub.add_parser("evaluate", help="score existing predictions (JSONL with questionID and answer)")
    e.add_argument("--predictions", required=True)
    e.add_argument("--elapsed", type=float, help="inference wall-clock seconds, for throughput metrics")
    _add_eval_args(e)

    args = parser.parse_args(argv)

    if args.command == "pipelines":
        from fastllm.pipelines import PIPELINES

        for name, (_, desc) in PIPELINES.items():
            print(f"{name:20s} {desc}")
        return 0

    if args.command == "run":
        from fastllm.experiment import run_experiment

        return run_experiment(args.config, only=args.only, dry_run=args.dry_run, limit=args.limit, name=args.name,
                              data=args.data)

    if args.command == "benchmark":
        from fastllm.benchmark import BenchmarkOptions, run_benchmark

        if args.allow_code_exec:
            os.environ["FASTLLM_ALLOW_CODE_EXECUTION"] = "1"
        run_dir, metrics = run_benchmark(BenchmarkOptions(
            pipeline=args.pipeline, data=args.data, limit=args.limit, judge=args.judge,
            judge_kwargs=_judge_kwargs(args), evaluate_routing=args.evaluate_routing,
            strict_alignment=args.strict, results_dir=args.results_dir, name=args.name,
            use_wandb=args.wandb, seed=args.seed,
        ))
        _print_summary(run_dir, metrics)
        return 0

    if args.command == "evaluate":
        from fastllm.benchmark import evaluate_and_save
        from fastllm.data.load_data import load_questions_from_file
        from fastllm.evaluation.tracking import RunTracker, make_run_dir, read_jsonl

        if not args.data:
            parser.error("evaluate needs --data")
        questions = load_questions_from_file(args.data, limit=args.limit)
        answers = read_jsonl(args.predictions)
        run_dir = make_run_dir(args.results_dir, args.name or "evaluate")
        config = {"predictions": args.predictions, "data": args.data, "judge": args.judge,
                  "judge_kwargs": _judge_kwargs(args), "num_questions": len(questions)}
        tracker = RunTracker(run_dir, config, use_wandb=args.wandb)
        metrics = evaluate_and_save(run_dir, tracker, questions, answers, args.elapsed, args.judge,
                                    _judge_kwargs(args), bool(args.evaluate_routing), args.strict)
        tracker.finish()
        _print_summary(run_dir, metrics)
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
