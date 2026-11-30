"""Round 1 (CPU, Llamafile) configuration, as submitted on 2025-11-23 04:12 UTC.

Model, prompt, port and server settings are the scored values. Paths now come
from ``fastllm.paths`` (env-overridable) and are no longer hard-coded.
Defaults are the submitted settings. Other routing modes are options:
ROUTING_MODE="rules" (no model call) or "llm" (the model classifies), via FASTLLM_ROUTING_MODE.
"""
import inspect
import json
import os


class ExperimentConfig:
    """Experiment Configuration"""

    PIPELINE = "round1-llamafile"

    # Timeout configuration   # seconds
    # Submitted: 120 s. Slower machines need more (FASTLLM_REQUEST_TIMEOUT), or requests fail.
    COMPLETION_REQUEST_TIMEOUT = int(os.environ.get("FASTLLM_REQUEST_TIMEOUT", "120"))
    PROCESS_REQUEST_TIMEOUT = int(os.environ.get("FASTLLM_REQUEST_TIMEOUT", "120"))

    # Benchmark Configuration
    # Available datasets:
    # Paths are relative to fastllm.paths.data_dir()
    datasets = [
        "final/questions_1611.csv",
    ]

    # Inference Configuration
    USE_KV_CACHE = True
    SORT_QUESTIONS = True

    # Model Configuration
    # Available models:
    # - google/gemma-3-4b-it
    # - google/gemma-3-1b-it
    # - google/gemma-3-270m-it
    # - Qwen/Qwen3-1.7B
    # - Qwen/Qwen3-4B

    # N_PROCESS = os.cpu_count()
    # NUM_INSTANCES = 1
    # NUM_SLOT_PER_INSTANCE = min(N_PROCESS // NUM_INSTANCES, 4)
    # --parallel {NUM_SLOT_PER_INSTANCE} --threads-batch {N_PROCESS // NUM_INSTANCES} --threads {N_PROCESS // NUM_INSTANCES}

    MAX_QUESTION_TOKENS = 406  # (ctx_size // n_process) - max_new_tokens = 8096 // 16 - 100

    MODEL_LIST = [
        # {
        #     "MODEL_NAME": "google/gemma-3-270m-it",
        #     "LLAMAFILE_FLAGS": "--server --nobrowser --parallel 3 --threads-batch 16 --threads 16 --host localhost --temp 1.0 -to 1800 -cb -c 8096 -b 2048 --verbose --flash-attn --mlock -ngl 999 --gpu auto", # -ngl 9999 --gpu auto
        #     "PORTS": [1234, 1235],
        #     "GGUF_FILE": '0', #"/app/src/inferencePipeline/gemma-3-270m-it.F16.gguf",
        #     "GGUF_Q": 'Q8_0' #'Q4_K_M',
        # },
        {
            "MODEL_NAME": "Qwen/Qwen3-4B",
            # Submitted flags (16-core competition machine). FASTLLM_LLAMAFILE_FLAGS replaces them,
            # e.g. to match --threads to a smaller machine or to force CPU with --gpu disable.
            "LLAMAFILE_FLAGS": os.environ.get(
                "FASTLLM_LLAMAFILE_FLAGS",
                "--server --nobrowser --parallel 3 --threads-batch 16 --threads 16 --host localhost --temp 1.0 -to 1800 -cb -c 8096 -b 2048 --verbose --flash-attn --mlock -ngl 999 --gpu auto",
            ),
            "PORTS": [1234, 1235],
            "GGUF_FILE": '0',
            "GGUF_Q": 'Q5_K_M',
        }
    ]

    # Routing Configuration
    # Questions longer than MAX_QUESTION_TOKENS whitespace-separated words are truncated.
    TOPIC_ROUTING = True
    # "rules": route by text rules, no model call (pipelines/common/rule_routing.py).
    # "llm":   classify the topic with the model first (routing.classify_question_topic).
    # "label": route on the question's own `subject`/`topic` field (what the submission did).
    ROUTING_MODE = os.environ.get("FASTLLM_ROUTING_MODE", "label")

    # Number of math questions sent through the server as a smoke test after start-up (0 to skip).
    WARMUP_SAMPLES = int(os.environ.get("FASTLLM_WARMUP_SAMPLES", "10"))

    class Routers:
        # Number of workers for concurrent requests
        N_WORKERS = 4

        class Default:
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50
            PORTS = [1234, 1235]

        class TopicRouting(Default):
            SYSTEM_PROMPT = "You are a helpful assistant that classifies questions into topics: math, geography, history, chinese, or other."
            PROMPT = "Is this question related to math, geography, history, chinese or else? Answer with one word. Question: {question}"
            PORTS = [1234, 1235]

        class Math:
            SYSTEM_PROMPT = "Solve the following math problem step by step. Use standard mathematical notation. Minimize text. Make sure to put the answer (and only answer) inside \\boxed{}.\n"
            PROMPT = "\n{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 384
            PORTS = [1234, 1235]

            # Scored setting. Execution additionally requires FASTLLM_ALLOW_CODE_EXECUTION=1;
            # without it math questions fall back to direct generation.
            USE_PYTHON_CODE = os.environ.get("FASTLLM_USE_PYTHON_CODE", "1") == "1"
            # Post-competition option (off as submitted): map the printed value to the
            # multiple-choice option ("B. 93"); unmatched -> direct generation.
            MATCH_CHOICES = os.environ.get("FASTLLM_MATCH_CHOICES", "0") == "1"
            PYTHON_SYSTEM_PROMPT = "You excel at math and coding. Please provide the python code to solve the math problem by solving it step by step and print the final answer. Import necessary libraries (especially math, numpy and sympy)."
            PYTHON_PROMPT = "Solve this math question using Python code: {question}"

        class Geography:
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50
            PORTS = [1234, 1235]

        class History:
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50
            PORTS = [1234, 1235]

        class Chinese:
            # Chinese configuration placeholder
            SYSTEM_PROMPT = "你是一个知识问答助手，请直接回答问题."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50
            PORTS = [1234, 1235]

def get_topic_router_config(topic: str, config=ExperimentConfig):
    topic = (topic or "").lower()
    if topic in ("math", "algebra"):
        return config.Routers.Math
    if topic == "geography":
        return config.Routers.Geography
    if topic == "history":
        return config.Routers.History
    if topic == "chinese":
        return config.Routers.Chinese
    return config.Routers.Default


def loadConfig():
    return ExperimentConfig()

def dump_config_instance(obj):
    """Dump an instance of ExperimentConfig into JSON-serializable dict."""
    cls = obj.__class__
    return class_to_dict(cls)

def class_to_dict(cls):
    """Convert class namespace (including nested classes) to a dict."""
    result = {}

    for name, value in vars(cls).items():
        if name.startswith("_"):
            continue
        if inspect.isroutine(value):
            continue

        # Nested class
        if inspect.isclass(value):
            result[name] = class_to_dict(value)
        else:
            result[name] = convert_value(value)

    return result

def convert_value(v):
    """Convert a single value into JSON-friendly types."""
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    if isinstance(v, dict):
        return {k: convert_value(vv) for k, vv in v.items()}
    if isinstance(v, (list, tuple, set)):
        return [convert_value(x) for x in v]
    # fallback — stringify unsupported objects
    return str(v)

def save_config_to_file(config, filename):
    """Save the configuration to a JSON file."""
    config_dict = dump_config_instance(config)
    with open(filename, 'w') as f:
        json.dump(config_dict, f, indent=4)
