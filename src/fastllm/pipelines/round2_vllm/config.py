"""Round 2 (GPU, vLLM) configuration, based on the submission (vllm-khoi:inferenceFinal, 2025-11-23 15:06 UTC).

Defaults are the scored settings. Two post-competition features are supported but
off by default:
- rule-based or model-based routing: ROUTING_MODE="rules" / "llm" (FASTLLM_ROUTING_MODE)
- the Python math tool: USE_PYTHON_CODE=True (FASTLLM_USE_PYTHON_CODE=1, plus --allow-code-exec)
"""
import inspect
import json
import os


class ExperimentConfig:
    """Experiment Configuration"""

    PIPELINE = "round2-vllm"

    # Paths are relative to fastllm.paths.data_dir()
    datasets = [
        "public/fastllm-bench-100.csv",  # submitted against the team dev set final/questions_1611.csv
    ]

    # Inference Configuration
    USE_KV_CACHE = True
    SORT_QUESTIONS = True

    MODEL_LIST = [
        {
            "MODEL_NAME": "Qwen/Qwen3-4B",
            # Optional: an existing GGUF file and the directory holding its HF tokenizer.
            "GGUF_FILE": '',
            "TOKENIZER_PATH": '',
            "GGUF_Q": 'Q4_K_M',
        },
    ]

    # Routing Configuration
    TOPIC_ROUTING = True
    # "rules": text rules, no model call (math / chinese / general; pipelines/common/rule_routing.py).
    # "llm":   the model classifies each question from its text (Routers.TopicRouting prompt).
    # "label": group by the question's own subject/topic field (what the submission did).
    ROUTING_MODE = os.environ.get("FASTLLM_ROUTING_MODE", "label")

    # Questions sent through the engine as a smoke test after start-up (0 to skip).
    WARMUP_SAMPLES = 10

    class Routers:
        # Number of workers for concurrent requests
        N_WORKERS = 4
        BATCH_SIZE = 32
        SHUFFLE = False

        class Default:
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50

        class TopicRouting(Default):
            SYSTEM_PROMPT = "You are a helpful assistant that classifies questions into topics: math, geography, history, chinese, or other."
            PROMPT = "Is this question related to math, geography, history, chinese or else? Answer with one word. Question: {question}"
            PORTS = [1234]

        class Math:
            SYSTEM_PROMPT = "Solve the following math problem step by step. Use standard mathematical notation. Minimize text. Make sure to put the answer (and only answer) inside \\boxed{}.\n"
            # SYSTEM_PROMPT = "Solve the following math problem step by step. Make sure to put the answer (and only answer) inside \\boxed{}.\n"
            PROMPT = "\n{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 256

            # Off as submitted. When enabled, running the code also needs FASTLLM_ALLOW_CODE_EXECUTION=1;
            # otherwise math falls back to direct generation.
            USE_PYTHON_CODE = os.environ.get("FASTLLM_USE_PYTHON_CODE", "0") == "1"
            MAX_NEW_TOKENS_PYTHON = 384  # round-1 value; the code must fit or it is cut off
            # Map the printed value to the multiple-choice option ("B. 93"); unmatched -> math prompt.
            MATCH_CHOICES = os.environ.get("FASTLLM_MATCH_CHOICES", "1") == "1"
            # Submitted wording said "returning the final answer"; the tool reads stdout, so ask for print().
            PYTHON_SYSTEM_PROMPT = "You excel at math and coding. Please provide the python code to solve the math problem by solving it step by step and print the final answer. Import necessary Python libraries (only math, numpy and sympy)."
            PYTHON_PROMPT = "Solve this math question using Python code: {question}"

        class Geography:
            SYSTEM_PROMPT = "You are Geography Expert. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50

        class History:
            SYSTEM_PROMPT = "You are History Expert. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50

        class Chinese:
            # Chinese configuration placeholder
            SYSTEM_PROMPT = "你是一个知识问答助手，请直接回答问题."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 50

    @staticmethod
    def get_topic_router_config(topic: str):
        topic = topic.lower()
        if topic == 'math' or topic == 'algebra':
            return ExperimentConfig.Routers.Math
        elif topic == 'geography':
            return ExperimentConfig.Routers.Geography
        elif topic == 'history':
            return ExperimentConfig.Routers.History
        elif topic == 'chinese':
            return ExperimentConfig.Routers.Chinese
        else:
            return ExperimentConfig.Routers.Default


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
