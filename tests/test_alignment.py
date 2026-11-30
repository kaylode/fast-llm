import pytest

from fastllm.evaluation.alignment import AlignmentError, align_predictions


def qs(*ids):
    return [{"questionID": i, "question": f"q{i}"} for i in ids]


def test_missing_answer_does_not_shift_later_answers():
    # Old evaluator: sort + zip -> q2 got q3's answer and q3 was silently dropped.
    report = align_predictions(qs(1, 2, 3), [{"questionID": 1, "answer": "a1"}, {"questionID": 3, "answer": "a3"}])
    got = {p.question["questionID"]: p.answer["answer"] for p in report.pairs}
    assert got == {1: "a1", 2: "", 3: "a3"}
    assert report.missing_ids == [2]
    assert [p.missing for p in report.pairs] == [False, True, False]


def test_unknown_and_duplicate_predictions_are_reported_not_fatal():
    # Old evaluator: question_ids.index(99) raised ValueError.
    answers = [{"questionID": 1, "answer": "first"}, {"questionID": 1, "answer": "second"},
               {"questionID": 99, "answer": "x"}, {"questionID": 2, "answer": "b"}]
    report = align_predictions(qs(1, 2), answers)
    assert [p.answer["answer"] for p in report.pairs] == ["first", "b"]
    assert report.duplicate_ids == [1]
    assert report.unknown_ids == [99]


def test_answer_without_text_is_flagged_failed():
    # A llamafile request that raised used to return no "answer" key at all.
    report = align_predictions(qs(1), [{"questionID": 1, "error": "timeout"}])
    assert report.pairs[0].failed and report.pairs[0].answer["answer"] == ""
    assert report.failed_ids == [1]


def test_duplicate_question_ids_are_rejected():
    with pytest.raises(AlignmentError):
        align_predictions(qs(1, 1), [])


def test_strict_mode_raises_on_any_inconsistency():
    with pytest.raises(AlignmentError):
        align_predictions(qs(1, 2), [{"questionID": 1, "answer": "a"}], strict=True)


def test_numpy_and_float_ids_match_plain_ints():
    np = pytest.importorskip("numpy")
    report = align_predictions(qs(1, 2), [{"questionID": np.int64(1), "answer": "a"}, {"questionID": 2.0, "answer": "b"}])
    assert report.ok
