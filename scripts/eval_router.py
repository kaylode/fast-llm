"""Evaluate the rule-based router offline (no model): python scripts/eval_router.py [FILES...]

Compares rule routes (math / chinese / general) with the gold subject/topic labels mapped
to the same three routes, and prints accuracy, a confusion table and sample errors.
"""

from __future__ import annotations

import argparse
import random
from collections import Counter

from fastllm.data.load_data import load_questions_from_file
from fastllm.evaluation.routing_metrics import gold_route
from fastllm.pipelines.common.rule_routing import ROUTES, route_question


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*", default=["final/questions_1611.csv", "final/samples/questions_500s_2211_42.csv"])
    ap.add_argument("--errors", type=int, default=5, help="sample misrouted questions to show per cell")
    args = ap.parse_args()

    for f in args.files:
        qs = load_questions_from_file([f])
        confusion: dict = Counter()
        errors: dict = {}
        for q in qs:
            gold = gold_route(q)
            if gold is None:
                continue
            pred = route_question(q["question"])
            confusion[(gold, pred)] += 1
            if gold != pred:
                errors.setdefault((gold, pred), []).append(q["question"])
        total = sum(confusion.values())
        correct = sum(v for (g, p), v in confusion.items() if g == p)
        print(f"\n== {f}: route accuracy {correct}/{total} = {correct / total:.3f}")
        print("gold \\ pred  " + "".join(f"{r:>9s}" for r in ROUTES))
        for g in ROUTES:
            print(f"{g:12s} " + "".join(f"{confusion[(g, p)]:9d}" for p in ROUTES))
        rng = random.Random(0)
        for cell, qs_ in sorted(errors.items()):
            for t in rng.sample(qs_, min(args.errors, len(qs_))):
                print(f"  [{cell[0]}->{cell[1]}] {t[:140]!r}")


if __name__ == "__main__":
    main()
