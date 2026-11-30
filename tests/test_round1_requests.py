"""Round-1 request handling against a fake llama.cpp server (no llamafile needed)."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from fastllm.pipelines.round1_llamafile.config import ExperimentConfig, get_topic_router_config
from fastllm.pipelines.round1_llamafile.server import run_prompt


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        reply = {"choices": [{"message": {"content": f"<think></think>echo: {user}"}}],
                 "usage": {"completion_tokens": 5}}
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


@pytest.fixture
def fake_server():
    server = HTTPServer(("localhost", 0), _Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1]
    server.shutdown()


def test_answer_carries_real_token_count_and_topic(fake_server):
    q = {"questionID": 7, "question": "Capital of Italy?", "topic": "geography", "topic_source": "label"}
    ans = run_prompt(fake_server, get_topic_router_config("geography", ExperimentConfig), q, "Qwen/Qwen3-4B", 406, 10)
    assert ans["answer"] == "echo: /no_think Capital of Italy?"
    assert ans["num_output_tokens"] == 5
    assert ans["topic"] == "geography" and ans["topic_source"] == "label"


def test_failed_request_still_returns_an_answer():
    # Old code set answer["error"] but no answer["answer"], so the evaluator raised KeyError.
    q = {"questionID": 8, "question": "x", "topic": "history"}
    ans = run_prompt(1, get_topic_router_config("history", ExperimentConfig), q, "Qwen/Qwen3-4B", 406, 2)
    assert "error" in ans and ans["answer"].startswith("[ERROR]")


def test_math_falls_back_to_generation_when_code_exec_disabled(fake_server, monkeypatch):
    monkeypatch.delenv("FASTLLM_ALLOW_CODE_EXECUTION", raising=False)
    q = {"questionID": 9, "question": "2+2?", "topic": "math"}
    ans = run_prompt(fake_server, ExperimentConfig.Routers.Math, q, "gemma", 406, 10)
    assert ans["answer"] == "echo: 2+2?" and "python_code" not in ans


def test_long_questions_are_truncated_to_max_words(fake_server):
    q = {"questionID": 1, "question": "w " * 50, "topic": "general"}
    ans = run_prompt(fake_server, ExperimentConfig.Routers.Default, q, "gemma", 10, 10)
    assert ans["answer"] == "echo: " + " ".join(["w"] * 10)


class _ClassifierHandler(_Handler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        topic = "Math." if "+" in user else "geography"
        data = json.dumps({"choices": [{"message": {"content": topic}}], "usage": {"completion_tokens": 2}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


def test_llm_routing_uses_question_text_only():
    from fastllm.pipelines.round1_llamafile.config import loadConfig
    from fastllm.pipelines.round1_llamafile.routing import classify_question_topic

    server = HTTPServer(("localhost", 0), _ClassifierHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        cfg = loadConfig()
        port = server.server_address[1]
        cfg.Routers.TopicRouting.PORTS = [port]
        cfg.PORT_TO_MODEL = {port: "Qwen/Qwen3-4B"}
        qs = [{"questionID": 0, "question": "1 + 1?", "subject": "history"},
              {"questionID": 1, "question": "Capital of Peru?", "subject": "geography"}]
        routed = classify_question_topic(qs, cfg)
    finally:
        server.shutdown()
        cfg.Routers.TopicRouting.PORTS = [1234, 1235]
    assert [r["topic"] for r in routed] == ["math", "geography"]
    assert all(r["topic_source"] == "llm" and r["routing_tokens"] == 2 for r in routed)
