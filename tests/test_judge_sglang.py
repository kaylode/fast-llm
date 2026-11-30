import inspect
import json
import re

from fastllm.evaluation.metrics import judge_sglang
from fastllm.evaluation.metrics.judge_sglang import JudgeModelLocalHost


def fake_batch(responses):
    calls = []

    def batch_fn(system_prompt, questions, answers, ground_truths, temperature=None):
        calls.append(list(questions))
        return [responses[q] for q in questions]

    return batch_fn, calls


def test_each_generation_step_has_its_own_variable():
    # Competition version: sgl.gen("analysis") three times, so context/analysis were overwritten.
    names = re.findall(r'sgl\.gen\("(\w+)"', inspect.getsource(judge_sglang._judge_program))
    assert len(names) == len(set(names)), names
    assert {"context", "analysis", "justification", "output"} <= set(names)


def test_importing_the_judge_does_not_need_a_server():
    # Used to connect to localhost:30000 at import time.
    assert not hasattr(judge_sglang, "backend")


def test_math_shortcut_and_llm_verdicts():
    verdict = json.dumps({"context": "c", "analysis": "a", "justification": "j", "score": 1})
    batch_fn, calls = fake_batch({"Capital of Ireland?": verdict, "2+2?": "not json at all"})
    judge = JudgeModelLocalHost(batch_size=8, batch_fn=batch_fn)
    out = judge(
        predictions=["Dublin", "\\boxed{4}", "5"],
        targets=["Dublin", "4", "4"],
        inputs=["Capital of Ireland?", "What is 2+2 here?", "2+2?"],
        ids=[10, 11, 12],
        topics=["geography", "math", "math"],
    )
    scores = {d["questionID"]: d for d in out["detail"]}
    assert scores[10]["score"] == 1 and scores[10]["justification"] == "j"
    assert scores[11]["score"] == 1 and scores[11]["context"] == "Correct math answer"  # math grader, no LLM call
    assert scores[12]["score"] == 0 and "Parsing error" in scores[12]["context"]
    assert calls == [["Capital of Ireland?", "2+2?"]]
    assert out["llm-acc"] == 2 / 3
