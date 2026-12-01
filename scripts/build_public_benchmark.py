"""Build data/public/fastllm-bench-100.csv: a small, redistributable default benchmark.

Only permissively licensed sources are used:
  - MMLU (cais/mmlu, MIT): elementary + high-school mathematics, high-school geography, prehistory
  - SimpleQA-Verified (google/simpleqa-verified, MIT): Geography and History questions
  - tiny_qa_benchmark (vincentkoc/tiny_qa_benchmark, Apache-2.0): general questions

Composition (seeded, deterministic): 30 algebra, 30 geography, 30 history, 10 general.

    uv run --with datasets python scripts/build_public_benchmark.py
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "public" / "fastllm-bench-100.csv"


def mmlu(subjects: list[str], n: int, topic: str, rng: random.Random) -> list[dict]:
    from datasets import load_dataset

    rows = []
    for subject in subjects:
        ds = load_dataset("cais/mmlu", subject, split="test")
        for i, ex in enumerate(ds):
            if len(ex["question"]) > 600:  # skip long source-passage questions
                continue
            options = [f"{chr(65 + j)}. {c}" for j, c in enumerate(ex["choices"])]
            rows.append({
                "dataset_name": "mmlu", "topic": topic, "source_id": f"{subject}/test/{i}",
                "question": ex["question"] + "\nChoose from list below: \n\t" + "\n\t".join(options),
                "answer": options[ex["answer"]], "question_type": "multiple-choice",
            })
    return rng.sample(rows, n)


def simpleqa(topic_label: str, n: int, topic: str, rng: random.Random) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("google/simpleqa-verified", split="eval")
    rows = [{
        "dataset_name": "simpleqa_verified", "topic": topic, "source_id": str(ex["original_index"]),
        "question": ex["problem"], "answer": ex["answer"], "question_type": "factual",
    } for ex in ds if ex["topic"] == topic_label]
    return rng.sample(rows, n)


def tiny_qa(n: int, rng: random.Random) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("vincentkoc/tiny_qa_benchmark", split="train")
    rows = [{
        "dataset_name": "tiny_qa_benchmark", "topic": "general", "source_id": str(i),
        "question": ex["text"], "answer": ex["metadata"]["context"], "question_type": "factual",
    } for i, ex in enumerate(ds)]
    return rng.sample(rows, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    rows = (
        mmlu(["elementary_mathematics", "high_school_mathematics"], 30, "algebra", rng)
        + mmlu(["high_school_geography"], 15, "geography", rng)
        + simpleqa("Geography", 15, "geography", rng)
        + mmlu(["prehistory"], 15, "history", rng)
        + simpleqa("History", 15, "history", rng)
        + tiny_qa(10, rng)
    )
    df = pd.DataFrame(rows)
    df.insert(0, "questionID", range(len(df)))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} questions to {args.out}")
    print(df.groupby(["topic", "dataset_name"]).size().to_string())


if __name__ == "__main__":
    main()
