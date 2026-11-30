from fastllm.evaluation.tokens import summarize_output_tokens


def test_backend_token_counts_are_used_not_word_counts():
    answers = [{"answer": "The capital is Dublin.", "num_output_tokens": 7},
               {"answer": "Rome", "num_output_tokens": 2}]
    out = summarize_output_tokens(answers, elapsed_seconds=2.0)
    assert out["token_count_method"] == "backend"
    assert out["output_tokens"] == 9
    assert out["tokens_per_second"] == 4.5
    # Words are still reported, under their own name.
    assert out["output_words"] == 5
    assert out["words_per_second"] == 2.5


def test_chinese_answer_is_not_one_token():
    # "北京是中国的首都" has no spaces: split() counts 1 word.
    out = summarize_output_tokens([{"answer": "北京是中国的首都", "num_output_tokens": 6}], elapsed_seconds=1.0)
    assert out["output_words"] == 1
    assert out["output_tokens"] == 6


def test_no_token_throughput_without_real_counts():
    out = summarize_output_tokens([{"answer": "a b c"}], elapsed_seconds=1.0)
    assert out["token_count_method"] == "unavailable"
    assert out["output_tokens"] is None and out["tokens_per_second"] is None
    assert out["words_per_second"] == 3.0


def test_tokenizer_fallback_fills_missing_counts():
    out = summarize_output_tokens([{"answer": "abcd"}, {"answer": "x", "num_output_tokens": 1}],
                                  elapsed_seconds=1.0, count_tokens=len)
    assert out["token_count_method"] == "backend+tokenizer"
    assert out["output_tokens"] == 5


def test_bool_is_not_a_token_count():
    out = summarize_output_tokens([{"answer": "x", "num_output_tokens": True}])
    assert out["token_count_method"] == "unavailable"
