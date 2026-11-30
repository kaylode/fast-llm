"""Compare fastllm runs: python scripts/compare_runs.py BASELINE_RUN CANDIDATE_RUN [--judged-suffix -judged]

Each RUN is a results directory from `fastllm benchmark`. If RUN<suffix> exists (from
`fastllm evaluate --judge ...` on the same predictions), its accuracy is used as the
judged accuracy. Prints a Markdown table plus speed-up / time-reduction figures.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(run: Path, suffix: str) -> dict:
    m = json.loads((run / "metrics.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    env = json.loads((run / "environment.json").read_text())
    judged = run.parent / (run.name + suffix)
    jm = json.loads((judged / "metrics.json").read_text()) if (judged / "metrics.json").exists() else {}
    jcfg = json.loads((judged / "config.json").read_text()) if (judged / "config.json").exists() else {}
    return {
        "name": run.name,
        "pipeline": cfg.get("pipeline"),
        "n": m.get("num_samples"),
        "time": m.get("execution_time"),
        "tokens": m.get("output_tokens"),
        "tps": m.get("tokens_per_second"),
        "rps": m.get("requests_per_second"),
        "rule_acc": m.get("accuracy"),
        "judged_acc": jm.get("accuracy"),
        "judge": jcfg.get("judge"),
        "failed": m.get("alignment", {}).get("num_failed", 0) + m.get("alignment", {}).get("num_missing", 0),
        "cpu": env.get("hardware", {}).get("cpu_model") or env.get("platform"),
        "cpus": env.get("hardware", {}).get("usable_cpus") or env.get("hardware", {}).get("cpu_count"),
        "load": env.get("hardware", {}).get("load_average"),
    }


def fmt(v, spec):
    return "–" if v is None else format(v, spec)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("candidate", type=Path)
    ap.add_argument("--judged-suffix", default="-judged")
    args = ap.parse_args()
    b, c = load(args.baseline, args.judged_suffix), load(args.candidate, args.judged_suffix)

    print(f"| | {b['pipeline']} | {c['pipeline']} |")
    print("|---|---|---|")
    rows = [
        ("Questions", "n", "d"), ("Inference time (s)", "time", ".1f"), ("Output tokens", "tokens", ",d"),
        ("Output tokens/s", "tps", ".1f"), ("Questions/s", "rps", ".3f"),
        ("Judged accuracy", "judged_acc", ".2f"), ("Rule-based accuracy", "rule_acc", ".2f"),
        ("Failed/missing answers", "failed", "d"),
    ]
    for label, key, spec in rows:
        print(f"| {label} | {fmt(b[key], spec)} | {fmt(c[key], spec)} |")
    if b["time"] and c["time"]:
        print(f"\nExecution-time reduction: {100 * (1 - c['time'] / b['time']):.0f}%  "
              f"(end-to-end speed-up {b['time'] / c['time']:.2f}x)")
    if b["tps"] and c["tps"]:
        print(f"Output-token throughput gain: {c['tps'] / b['tps']:.2f}x")
    if b["judge"]:
        print(f"Judge: {b['judge']}")
    print(f"Machine: {c['cpu']}, {c['cpus']} usable CPUs, load average at start {b['load']} / {c['load']}")


if __name__ == "__main__":
    main()
