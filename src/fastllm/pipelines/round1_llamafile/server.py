"""Round 1 (CPU) inference: Llamafile servers plus concurrent chat requests.

Unchanged from the submission:
- export to GGUF and quantise (``GGUF_Q``), then ``llamafile-convert``;
- one llamafile server per entry in ``PORTS``, started with ``LLAMAFILE_FLAGS``;
- a thread pool of ``Routers.N_WORKERS`` sends each question to the
  least-assigned port of its topic's router, with topic-specific prompts and
  token limits;
- for math, optionally ask for Python code and run it (see ``math_tool``).

Fixed:
- a request that failed now still returns an ``answer`` (the default answer
  or an error string) and an ``error`` field. Before, the ``answer`` key was
  missing, which crashed the evaluator with a KeyError;
- each answer carries ``num_output_tokens`` from the server's ``usage`` block;
- binaries, exports and logs live under configurable paths, not the source tree;
- start-up polls the servers' ``/health`` endpoint instead of sleeping a fixed 20 s.
"""

from __future__ import annotations

import os
import shlex
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

from fastllm.paths import data_dir, log_dir
from fastllm.pipelines.common.gguf_export import resolve_gguf
from fastllm.pipelines.common.llamacpp_client import chat_completion
from fastllm.pipelines.common.llamafile_bin import ape_command, ensure_llamafile_on_path, llamafile_convert
from fastllm.pipelines.round1_llamafile.config import ExperimentConfig, get_topic_router_config
from fastllm.pipelines.round1_llamafile.math_tool import solve_math_question_using_code
from fastllm.tools.answer_format import match_choice, parse_options
from fastllm.tools.python_exec import code_execution_allowed

_warned_code_exec = threading.Event()


def _wait_until_healthy(ports, processes, timeout: float = 600.0) -> bool:
    deadline = time.monotonic() + timeout
    pending = set(ports)
    while pending and time.monotonic() < deadline:
        if any(p.poll() is not None for p in processes):
            return False
        for port in list(pending):
            try:
                if requests.get(f"http://localhost:{port}/health", timeout=2).status_code == 200:
                    pending.discard(port)
            except requests.RequestException:
                pass
        if pending:
            time.sleep(2)
    return not pending


def llamafile_setup(config: ExperimentConfig):
    """Build (or reuse) the .llamafile executables and start the servers.

    Returns (all_running, processes). Sets ``config.PORT_TO_MODEL``.
    """
    ensure_llamafile_on_path()
    print("Preparing models...", flush=True)
    for model_dict in config.MODEL_LIST:
        model_dict["GGUF_FILE"] = resolve_gguf(model_dict)

    for model_dict in config.MODEL_LIST:
        gguf = Path(model_dict["GGUF_FILE"])
        executable = gguf.with_suffix(".llamafile")
        if executable.exists():
            print(f"Found existing LlamaFile executable {executable}, skipping conversion.")
        else:
            print(f"Converting GGUF model {gguf} to LlamaFile executable ...")
            llamafile_convert(gguf)
        executable.chmod(0o755)
        model_dict["LLAMAFILE"] = str(executable)

    logs = log_dir()
    logs.mkdir(parents=True, exist_ok=True)
    processes, ports = [], []
    config.PORT_TO_MODEL = {}
    for model_dict in config.MODEL_LIST:
        for port in model_dict["PORTS"]:
            config.PORT_TO_MODEL[port] = model_dict["MODEL_NAME"]
            log_path = logs / f"llamafile_server_{port}.log"
            cmd = ape_command(model_dict["LLAMAFILE"], *shlex.split(model_dict["LLAMAFILE_FLAGS"]), "--port", port)
            print(f" -> Starting instance on port {port} (log: {log_path})")
            with open(log_path, "w") as log:
                processes.append(
                    subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                )
            ports.append(port)

    print("--- Waiting for LlamaFile servers to become healthy ---", flush=True)
    ok = _wait_until_healthy(ports, processes)
    print("Servers running:", ok, flush=True)
    return ok, processes


def run_prompt(port: int, router_config, prompt: dict, model_name: str, max_question_tokens: int,
               completion_request_timeout: int = 60) -> dict:
    topic = prompt.get("topic", "general")
    answer = {"questionID": prompt["questionID"], "topic": topic}
    if prompt.get("topic_source"):
        answer["topic_source"] = prompt["topic_source"]
    max_new_tokens = router_config.MAX_NEW_TOKENS
    output_tokens = int(prompt.get("routing_tokens") or 0)
    try:
        output_text = None
        if topic in ("math", "algebra") and getattr(router_config, "USE_PYTHON_CODE", False):
            if code_execution_allowed():
                math_answer, code_exec_error, python_code, code_tokens = solve_math_question_using_code(
                    router_config.PYTHON_SYSTEM_PROMPT, router_config.PYTHON_PROMPT, prompt["question"], port,
                    model_name=model_name, max_new_tokens=max_new_tokens,
                    max_completion_timeout=completion_request_timeout,
                )
                output_tokens += code_tokens or 0
                answer.update({"python_code": python_code, "code_exec_error": code_exec_error, "stdout": math_answer})
                if (code_exec_error is None and math_answer not in (None, "")
                        and getattr(router_config, "MATCH_CHOICES", False) and parse_options(prompt["question"])):
                    math_answer = match_choice(prompt["question"], math_answer)
                    answer["choice_matched"] = math_answer is not None
                if code_exec_error is None and math_answer not in (None, ""):
                    output_text = math_answer
            elif not _warned_code_exec.is_set():
                _warned_code_exec.set()
                print("Note: USE_PYTHON_CODE is on but code execution is disabled "
                      "(set FASTLLM_ALLOW_CODE_EXECUTION=1); using direct generation for math.", flush=True)

        if output_text is None:
            words = prompt["question"].split()
            prompt_text = " ".join(words[:max_question_tokens]) if len(words) > max_question_tokens else prompt["question"]
            if model_name.startswith("Qwen"):
                prompt_text = "/no_think " + prompt_text  # disable thinking
            output_text, n_tokens = chat_completion(
                port,
                [{"role": "system", "content": router_config.SYSTEM_PROMPT}, {"role": "user", "content": prompt_text}],
                max_new_tokens=max_new_tokens, timeout=completion_request_timeout,
            )
            output_tokens += n_tokens or 0
        answer["answer"] = output_text
        answer["num_output_tokens"] = output_tokens
    except Exception as e:
        default = router_config.DEFAULT_ANSWER
        answer["answer"] = default if default != "" else f"[ERROR] Exception during inference: {e}"
        answer["error"] = str(e)
    return answer


def warmup(config: ExperimentConfig, samples: int) -> None:
    """Send a few math questions through the first server as a start-up smoke test."""
    import pandas as pd

    df = pd.read_csv(data_dir() / "public" / "fastllm-bench-100.csv")
    df = df[df["topic"].isin(["math", "algebra"])].head(samples)
    port = next(iter(config.PORT_TO_MODEL))
    for q in df.to_dict(orient="records"):
        res = run_prompt(port, get_topic_router_config(q["topic"], config), q, config.PORT_TO_MODEL[port],
                         config.MAX_QUESTION_TOKENS, config.COMPLETION_REQUEST_TIMEOUT)
        print(res, flush=True)


def llamafile_call(questions: list[dict], config: ExperimentConfig) -> list[dict]:
    results: list = [None] * len(questions)
    progress_bar = tqdm(total=len(questions), desc="Processing questions", position=0, leave=True)
    lock = threading.Lock()
    counter = {port: 0 for port in config.PORT_TO_MODEL}

    with ThreadPoolExecutor(max_workers=config.Routers.N_WORKERS) as executor:
        futures = {}
        for i, p in enumerate(questions):
            router_config = get_topic_router_config(p.get("topic", "default"), config)
            port = min(router_config.PORTS, key=lambda prt: counter[prt])  # least-assigned port
            counter[port] += 1
            future = executor.submit(
                run_prompt, port=port, router_config=router_config, prompt=p,
                model_name=config.PORT_TO_MODEL[port], max_question_tokens=config.MAX_QUESTION_TOKENS,
                completion_request_timeout=config.COMPLETION_REQUEST_TIMEOUT,
            )
            futures[future] = i

        for future in as_completed(futures):
            i = futures[future]
            try:
                res = future.result(timeout=config.PROCESS_REQUEST_TIMEOUT)
            except TimeoutError:
                res = {"questionID": questions[i]["questionID"], "error": "Timeout",
                       "answer": config.Routers.Default.DEFAULT_ANSWER}
            except Exception as e:
                res = {"questionID": questions[i]["questionID"], "error": str(e),
                       "answer": config.Routers.Default.DEFAULT_ANSWER}
            with lock:
                results[i] = res
                progress_bar.update(1)
    progress_bar.close()

    return [
        r if r is not None else {"questionID": questions[i]["questionID"], "error": "No response",
                                 "answer": config.Routers.Default.DEFAULT_ANSWER}
        for i, r in enumerate(results)
    ]


def shutdown(processes, timeout: float = 10.0) -> None:
    for p in processes:
        if p.poll() is None:
            try:
                os.killpg(p.pid, 15)
            except ProcessLookupError:
                continue
    for p in processes:
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, 9)
            except ProcessLookupError:
                pass
