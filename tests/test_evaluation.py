import json

from fastllm.cli import main
from fastllm.data.load_data import load_questions_from_file
from fastllm.evaluation import MetricEvaluation


def test_dev_set_with_duplicate_ids_gets_unique_ids():
    # questions_1611.csv (default dev set of both rounds) has duplicate questionIDs.
    qs = load_questions_from_file(["final/questions_1611.csv"])
    ids = [q["questionID"] for q in qs]
    assert ids == list(range(len(qs)))
    assert len({q["source_questionID"] for q in qs}) < len(qs)
    assert all(q["source_file"] == "questions_1611.csv" for q in qs)


def test_limit_and_nan_cleaning():
    qs = load_questions_from_file(["final/questions_1611.csv"], limit=5)
    assert len(qs) == 5
    assert all(v is None or v == v for q in qs for v in q.values())  # no NaN


def test_rule_based_scoring_and_missing_answers():
    questions = [
        {"questionID": 0, "question": "1+1?", "answer": "2", "topic": "algebra", "dataset_name": "d1"},
        {"questionID": 1, "question": "Capital of France?", "answer": "Paris", "topic": "geography", "dataset_name": "d2"},
        {"questionID": 2, "question": "Year WW2 ended?", "answer": "1945", "topic": "history", "dataset_name": "d2"},
    ]
    answers = [
        {"questionID": 0, "answer": "The answer is \\boxed{2}", "num_output_tokens": 8},
        {"questionID": 1, "answer": "Paris", "num_output_tokens": 1},
    ]
    results, records = MetricEvaluation(judge="none")(questions, answers, elapsed_time=3.0)
    assert [r["score"] for r in records] == [1, 1, 0]
    assert records[2]["missing"] is True
    assert results["accuracy"] == 2 / 3
    assert results["score_per_dataset"] == {"d1": 1.0, "d2": 0.5}
    assert results["alignment"]["num_missing"] == 1
    # one answer has no token count -> no tokens/s claimed
    assert results["token_count_method"] == "unavailable" and results["tokens_per_second"] is None


def test_cli_evaluate_writes_run_artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("WANDB_API_KEY", "wandb-secret-value")
    preds = tmp_path / "preds.jsonl"
    qs = load_questions_from_file(["final/questions_1611.csv"], limit=3)
    preds.write_text("\n".join(json.dumps({"questionID": q["questionID"], "answer": str(q["answer"]),
                                           "num_output_tokens": 3}) for q in qs))
    rc = main(["evaluate", "--predictions", str(preds), "--data", "final/questions_1611.csv", "--limit", "3",
               "--elapsed", "1.5", "--results-dir", str(tmp_path / "results"), "--name", "t"])
    assert rc == 0
    run = tmp_path / "results" / "t"
    assert {p.name for p in run.iterdir()} == {"config.json", "environment.json", "judgments.jsonl", "metrics.json"}
    metrics = json.loads((run / "metrics.json").read_text())
    assert metrics["exact_match"] == 1.0 and metrics["accuracy"] == 1.0
    assert metrics["tokens_per_second"] == 6.0
    assert "wandb-secret-value" not in "".join(p.read_text() for p in run.iterdir())
