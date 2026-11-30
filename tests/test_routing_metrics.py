from fastllm.evaluation.routing_metrics import routing_accuracy
from fastllm.pipelines.round1_llamafile.routing import route_by_label


def test_wrong_predictions_are_counted_wrong():
    # Old metric: every history/geography/chinese question scored 1 whatever was predicted.
    pairs = [
        ({"topic": "history"}, {"topic": "math"}),
        ({"topic": "geography"}, {"topic": "geography"}),
        ({"subject": "chinese"}, {"topic": None}),
        ({"topic": "algebra"}, {"topic": "math"}),  # algebra and math share the math route
    ]
    out = routing_accuracy(pairs)
    assert out["routing_evaluated"] == 4
    assert out["routing_accuracy"] == 0.5
    assert out["routing_confusion"]["history"] == {"math": 1}
    assert out["routing_confusion"]["chinese"] == {"<none>": 1}


def test_label_routed_answers_are_not_scored():
    pairs = [({"topic": "history"}, {"topic": "history", "topic_source": "label"})]
    out = routing_accuracy(pairs)
    assert out["routing_accuracy"] is None
    assert out["routing_skipped_label_routed"] == 1


def test_route_by_label_copies_and_defaults():
    questions = [{"questionID": 1, "question": "q", "subject": "History"}, {"questionID": 2, "question": "q"}]
    routed = route_by_label(questions)
    assert [r["topic"] for r in routed] == ["history", "general"]
    assert all(r["topic_source"] == "label" for r in routed)
    assert "topic" not in questions[0]  # the caller's dicts are untouched
