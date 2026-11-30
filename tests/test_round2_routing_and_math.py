"""Round-2 model routing and Python math tool, with a fake vLLM engine."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")  # round 2 batches prompts through a torch DataLoader

from fastllm.evaluation.routing_metrics import routing_accuracy  # noqa: E402
from fastllm.pipelines.round2_vllm import routing, vllm_setup  # noqa: E402
from fastllm.pipelines.round2_vllm.config import loadConfig  # noqa: E402
from fastllm.pipelines.round2_vllm.load import MyModel  # noqa: E402


class FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True, **kwargs):
        return f"[SYS]{messages[0]['content']}[USER]{messages[1]['content']}"


class FakeLLM:
    """Classifies by keyword, writes code for math, answers everything else."""

    def __init__(self):
        self.calls = []

    def get_tokenizer(self):
        return FakeTokenizer()

    def generate(self, prompts, sampling_params=None, use_tqdm=False):
        self.calls.append(prompts)
        outs = []
        for p in prompts:
            if "classifies questions" in p:
                text = "math" if "+" in p else ("history" if "war" in p.lower() else "geography")
            elif "Python code" in p:
                text = "```python\nprint(2 + 2)\n```" if "2 + 2" in p else "```python\nraise ValueError('x')\n```"
            else:
                text = "plain answer"
            outs.append(SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[0] * len(text.split()))]))
        return outs


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(vllm_setup, "sampling_params", lambda max_tokens: None)
    monkeypatch.setattr(routing, "_sampling_params", lambda max_tokens: None)
    m = MyModel.__new__(MyModel)  # skip engine start-up
    m.config, m.llm = loadConfig(), FakeLLM()
    # Both features are opt-in; these tests exercise them.
    monkeypatch.setattr(m.config, "ROUTING_MODE", "llm")
    monkeypatch.setattr(m.config.Routers.Math, "USE_PYTHON_CODE", True)
    monkeypatch.setattr(m.config.Routers, "N_WORKERS", 0)  # no DataLoader worker processes in tests
    return m


QUESTIONS = [
    {"questionID": 0, "question": "What is 2 + 2?", "subject": "history"},  # wrong gold label on purpose
    {"questionID": 1, "question": "What is 3 + 5?", "subject": "algebra"},
    {"questionID": 2, "question": "When did the war end?", "subject": "history"},
    {"questionID": 3, "question": "Capital of Peru?", "subject": "geography"},
]


def test_model_routing_ignores_gold_labels_and_is_scored(model, monkeypatch):
    monkeypatch.delenv("FASTLLM_ALLOW_CODE_EXECUTION", raising=False)
    answers = model([dict(q) for q in QUESTIONS])
    assert [a["topic"] for a in answers] == ["math", "math", "history", "geography"]
    assert all(a["topic_source"] == "llm" for a in answers)
    out = routing_accuracy(zip(QUESTIONS, answers))
    assert out["routing_evaluated"] == 4 and out["routing_accuracy"] == 0.75  # q0's gold label is history


def test_math_tool_solves_or_falls_back(model, monkeypatch):
    monkeypatch.setenv("FASTLLM_ALLOW_CODE_EXECUTION", "1")
    answers = {a["questionID"]: a for a in model([dict(q) for q in QUESTIONS])}
    assert answers[0]["answer"] == "4" and answers[0]["code_exec_error"] is None    # solved by code
    assert answers[1]["answer"] == "plain answer" and "ValueError" in answers[1]["code_exec_error"]  # fell back
    assert answers[2]["answer"] == "plain answer" and "python_code" not in answers[2]  # not math
    # routing (1 token) + code generation (+ fallback generation) are all counted
    code_ok = len("```python\nprint(2 + 2)\n```".split())           # 5 fake tokens
    code_bad = len("```python\nraise ValueError('x')\n```".split())  # 4 fake tokens
    assert answers[0]["num_output_tokens"] == 1 + code_ok
    assert answers[1]["num_output_tokens"] == 1 + code_bad + 2


def test_math_tool_needs_opt_in(model, monkeypatch):
    monkeypatch.delenv("FASTLLM_ALLOW_CODE_EXECUTION", raising=False)
    answers = {a["questionID"]: a for a in model([dict(q) for q in QUESTIONS])}
    assert answers[0]["answer"] == "plain answer" and "python_code" not in answers[0]
    assert not any("Python code" in p for call in model.llm.calls for p in call)


def test_defaults_are_the_submitted_settings():
    cfg = loadConfig()
    assert cfg.ROUTING_MODE == "label" and cfg.Routers.Math.USE_PYTHON_CODE is False


def test_label_mode_reproduces_submission(model, monkeypatch):
    monkeypatch.setattr(model.config, "ROUTING_MODE", "label")
    answers = model([dict(q) for q in QUESTIONS])
    assert [a["topic"] for a in answers] == ["history", "algebra", "history", "geography"]
    assert all(a["topic_source"] == "label" for a in answers)


def test_math_tool_answers_multiple_choice_with_the_option(model, monkeypatch):
    monkeypatch.setenv("FASTLLM_ALLOW_CODE_EXECUTION", "1")
    monkeypatch.setattr(model.config.Routers.Math, "MATCH_CHOICES", True)
    qs = [
        {"questionID": 0, "question": "What is 2 + 2?\nChoose from list below: \n\tA. 3\n\tB. 4\n\tC. 5", "subject": "algebra"},
        {"questionID": 1, "question": "What is 2 + 2 here?\nA. 7\nB. 8", "subject": "algebra"},  # no option equals 4
    ]
    answers = {a["questionID"]: a for a in model([dict(q) for q in qs])}
    assert answers[0]["answer"] == "B. 4" and answers[0]["choice_matched"] is True
    assert answers[1]["answer"] == "plain answer" and answers[1]["choice_matched"] is False  # fell back


def test_rules_routing_needs_no_model_call(model, monkeypatch):
    monkeypatch.delenv("FASTLLM_ALLOW_CODE_EXECUTION", raising=False)
    monkeypatch.setattr(model.config, "ROUTING_MODE", "rules")
    answers = model([dict(q) for q in QUESTIONS])
    assert [a["topic"] for a in answers] == ["math", "math", "general", "general"]
    assert all(a["topic_source"] == "rules" for a in answers)
    assert not any("classifies questions" in p for call in model.llm.calls for p in call)
