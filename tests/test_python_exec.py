import pytest

from fastllm.tools.python_exec import (
    AnswerExtractor,
    CodeExecutionDisabled,
    PythonREPL,
    try_parse_code_answer,
)


@pytest.fixture
def allow(monkeypatch):
    monkeypatch.setenv("FASTLLM_ALLOW_CODE_EXECUTION", "1")


def test_execution_is_off_by_default(monkeypatch):
    monkeypatch.delenv("FASTLLM_ALLOW_CODE_EXECUTION", raising=False)
    with pytest.raises(CodeExecutionDisabled):
        PythonREPL()("print(1)")


def test_runs_code_and_returns_stdout(allow):
    assert PythonREPL()("print(6 * 7)") == (True, "42")


def test_secrets_are_not_visible_to_generated_code(allow, monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf-secret-value")
    ok, out = PythonREPL()("import os; print(os.environ.get('HF_TOKEN'))")
    assert ok and out == "None"


def test_timeout_kills_the_process(allow):
    ok, out = PythonREPL(timeout=1)("while True: pass")
    assert not ok and "timed out" in out


def test_memory_limit(allow):
    ok, out = PythonREPL(memory_mb=200)("x = bytearray(1024 * 1024 * 1024)")
    assert not ok and "MemoryError" in out


def test_errors_hide_the_temp_path(allow):
    ok, out = PythonREPL()("raise ValueError('boom')")
    assert not ok and "boom" in out and "<temporary_file>" in out


def test_modulo_normalisation_is_opt_in():
    # Competition code always applied % 1000.
    assert AnswerExtractor.canonicalize_number("123456") == 123456
    assert AnswerExtractor.canonicalize_number("123456", modulo=1000) == 456
    assert AnswerExtractor.extract_boxed_text(r"so \boxed{2024}") == 2024
    assert AnswerExtractor.canonicalize_number("inf") is None


def test_extract_and_run_code_block(allow):
    text = "Here:\n```python\nprint(sp.Integer(2) ** 10)\n```"
    answer, err, code = try_parse_code_answer(AnswerExtractor(), PythonREPL(), text)
    assert err is None and answer == "1024" and code.startswith("import math")


def test_unterminated_code_block_is_still_extracted():
    assert AnswerExtractor.extract_python_code("```python\nprint(1)") == ["print(1)"]


def test_cpu_limit_kill_is_reported(allow):
    # A pure-CPU loop on an idle core can hit RLIMIT_CPU before the wall clock fires.
    repl = PythonREPL(timeout=1)
    repl.timeout = 60  # wall clock far away...
    from fastllm.tools import python_exec

    original = python_exec._limits
    python_exec._limits = lambda cpu, mem, fsz: original(1, mem, fsz)  # ...CPU limit 1 s
    try:
        ok, out = repl("while True: pass")
    finally:
        python_exec._limits = original
    assert not ok and "timed out" in out
