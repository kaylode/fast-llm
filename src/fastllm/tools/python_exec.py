"""Extract Python code from LLM output and run it (the math "Python tool").

Security model: this is **not a sandbox**. Model-generated code runs in a
separate, isolated Python interpreter (``-I``) with:

- an empty working directory that is deleted afterwards;
- a stripped environment (no API keys or tokens are passed on);
- CPU-time, memory, file-size and open-file limits (``resource.setrlimit``);
- a wall-clock timeout that kills the whole process group.

It can still read files the current user can read and use the network. Execution
is therefore **off by default**: set ``FASTLLM_ALLOW_CODE_EXECUTION=1`` (or pass
``--allow-code-exec`` to the CLI) and only do so on a machine or container you
are willing to expose to model-written code.
"""

from __future__ import annotations

import math
import os
import re
import signal
import subprocess
import sys
import tempfile
from typing import List, Optional, Tuple

ALLOW_ENV_VAR = "FASTLLM_ALLOW_CODE_EXECUTION"


def code_execution_allowed() -> bool:
    return os.environ.get(ALLOW_ENV_VAR, "").lower() in ("1", "true", "yes", "on")


class CodeExecutionDisabled(RuntimeError):
    pass


class AnswerExtractor:
    @staticmethod
    def extract_python_code(text: str) -> List[str]:
        matches = re.findall(r"```python\s*(.*?)\s*```", text, re.DOTALL)
        if matches:
            return [matches[-1]]
        # Unterminated block, e.g. generation hit the token limit.
        matches = re.findall(r"```python\s*(.*)", text, re.DOTALL)
        return [matches[-1]] if matches else []

    @staticmethod
    def process_python_code(query: str) -> str:
        return "import math\nimport numpy as np\nimport sympy as sp\n" + query.strip()

    @staticmethod
    def extract_boxed_text(text: str, modulo: Optional[int] = None):
        matches = re.findall(r"oxed{(.*?)}", text)
        if matches:
            return AnswerExtractor.canonicalize_number(matches[-1], modulo=modulo)
        return None

    @staticmethod
    def canonicalize_number(content: str, modulo: Optional[int] = None) -> Optional[int]:
        """Parse an integer answer. ``modulo`` (e.g. 1000) reproduces the
        competition-specific normalisation; by default the number is unchanged."""
        try:
            num = int(content)
        except ValueError:
            try:
                value = float(content)
            except ValueError:
                return None
            if math.isinf(value) or math.isnan(value):
                return None
            num = int(value)
        return num % modulo if modulo else num


def _limits(cpu_seconds: int, memory_bytes: int, max_file_bytes: int):
    def apply():
        import resource

        os.setsid()
        # soft < hard so the kernel sends SIGXCPU (reported as a timeout) before SIGKILL
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_bytes, memory_bytes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file_bytes, max_file_bytes))
        resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


class PythonREPL:
    """Run a Python snippet in a separate, resource-limited interpreter (see module docstring)."""

    def __init__(self, timeout: int = 20, memory_mb: int = 1024, max_file_mb: int = 16, require_opt_in: bool = True):
        self.timeout = timeout
        self.memory_bytes = memory_mb * 1024 * 1024
        self.max_file_bytes = max_file_mb * 1024 * 1024
        self.require_opt_in = require_opt_in

    def __call__(self, query: str) -> Tuple[bool, str]:
        if self.require_opt_in and not code_execution_allowed():
            raise CodeExecutionDisabled(f"Code execution is disabled; set {ALLOW_ENV_VAR}=1 to enable it.")
        with tempfile.TemporaryDirectory(prefix="fastllm-exec-") as workdir:
            script = os.path.join(workdir, "snippet.py")
            with open(script, "w", encoding="utf-8") as f:
                f.write(query)
            env = {"PATH": "/usr/bin:/bin", "HOME": workdir, "TMPDIR": workdir, "LANG": "C.UTF-8",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            proc = subprocess.Popen(
                [sys.executable, "-I", script],
                cwd=workdir, env=env, stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                # CPU limit gets 1 s of slack so the wall-clock timeout normally fires first.
                preexec_fn=_limits(self.timeout + 1, self.memory_bytes, self.max_file_bytes),
            )
            try:
                stdout, stderr = proc.communicate(timeout=self.timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.communicate()
                return False, f"Execution timed out after {self.timeout} seconds."
            stdout, stderr = stdout.strip(), stderr.strip().replace(script, "<temporary_file>")
            if proc.returncode == 0:
                return True, stdout
            if proc.returncode < 0:  # killed by a signal, typically a resource limit
                sig = signal.Signals(-proc.returncode).name
                reason = {"SIGXCPU": f"Execution timed out (CPU time limit of {self.timeout + 1}s exceeded).",
                          "SIGKILL": "Execution was killed (time or memory limit).",
                          "SIGXFSZ": "Execution exceeded the file-size limit."}.get(sig, f"Execution killed by {sig}.")
                return False, f"{stdout}\n{reason}" if stdout else reason
            return False, f"{stdout}\n{stderr}" if stdout else stderr


def try_parse_code_answer(answer_extractor, python_executor, text, previous_code=None):
    """Extract the last python block from ``text``, run it, return (answer, error, code)."""
    answer, code_exec_error, python_code = None, None, None
    try:
        python_codes = answer_extractor.extract_python_code(text)
        if python_codes:
            python_code = answer_extractor.process_python_code(python_codes[-1])
            if previous_code is not None and previous_code == python_code:
                return answer, "Repeated code execution failure.", python_code
            ok, output = python_executor(python_code)
            if ok:
                answer = output
            else:
                code_exec_error = output
    except CodeExecutionDisabled:
        raise
    except Exception as e:
        code_exec_error = str(e)
    return answer, code_exec_error, python_code
