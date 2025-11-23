import json
import inspect
import os

class ExperimentConfig:
    """Experiment Configuration"""
    
    # Directory Configuration
    MODEL_CACHE_DIR = '/home/nhtlong/fast-llm-llamafile/models' #"/app/models/"
    SRC_CACHE_DIR = os.path.realpath(os.path.join(os.path.dirname(__file__), "../"))

    # Timeout configuration   # seconds
    COMPLETION_REQUEST_TIMEOUT = 120
    PROCESS_REQUEST_TIMEOUT = 120
    
    # Benchmark Configuration
    # Available datasets:
    datasets = [
        # "/app/src/data/final/questions_1611.csv",
        # "/app/src/data/final/samples/questions_100s_2211_42.csv"
        # "/app/src/data/final/pre_final_benchmark/sampled_chinese_data.csv"
        "/app/src/data/final/pre_final_benchmark/sampled_math_data.csv",
        # "/app/src/data/final/pre_final_benchmark/sampled_hist_data.csv", 
        # "/app/src/data/final/pre_final_benchmark/sampled_geo_data.csv"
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
        #     "MODEL_NAME": "google/gemma-3-4b-it",
        #     # "MODEL_NAME": "Qwen/Qwen3-4B",
        #     "LLAMAFILE_FLAGS": "--server --nobrowser --parallel 2 --threads-batch 16 --threads 16 --host localhost --temp 1.0 -to 1800 -cb -c 8096 -b 4096 --verbose --flash-attn -ngl 9999", # -ngl 9999 --gpu auto
        #     "PORTS": [1234],
        #     "GGUF_FILE": '0', #"/app/src/inferencePipeline/gemma-3-270m-it.F16.gguf",
        #     "GGUF_Q": 'Q8_0' #'Q4_K_M',
        # },
        {
            "MODEL_NAME": "Qwen/Qwen3-4B",
            "LLAMAFILE_FLAGS": "--server --nobrowser --parallel 2 --threads-batch 16 --threads 16 --host localhost --temp 1.0 -to 1800 -cb -c 8096 -b 4096 --verbose --flash-attn -ngl 9999", # -ngl 9999 --gpu auto
            "PORTS": [1234],
            "GGUF_FILE": '0', #"/app/src/inferencePipeline/gemma-3-270m-it.F16.gguf",
            "GGUF_Q": 'Q4_K_M' #'Q4_K_M',
        },
    ]
       
    
    # Routing Configuration
    # If number of question tokens exceed MAX_QUESTION_TOKENS, return DEFAULT_ANSWER
    TOPIC_ROUTING = True
    
    class Routers:
        # Number of workers for concurrent requests
        N_WORKERS = 4

        class Default:
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""  
            MAX_NEW_TOKENS = 50
            PORTS = [1234]
        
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
            PORTS = [1234]

            USE_PYTHON_CODE = True
            PYTHON_SYSTEM_PROMPT = "You excel at math and coding. Please provide the python code to solve the math problem by solving it step by step and returning the final answer. Import necessary Python libraries (only math, numpy and sympy). "
            PYTHON_PROMPT = "Solve this math question using Python code: {question}"

        class Geography:
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""  
            MAX_NEW_TOKENS = 50
            PORTS = [1234]

        class History:
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""  
            MAX_NEW_TOKENS = 50
            PORTS = [1234]

        class Chinese:
            # Chinese configuration placeholder
            SYSTEM_PROMPT = "你是一个中文的 ChatGPT，是一名中文 AI 助手。请使用简体中文尽可能简洁地回答。"
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""  
            MAX_NEW_TOKENS = 50
            PORTS = [1234]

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

if __name__ == "__main__":

    config = ExperimentConfig()
    print("Model Cache Directory:", config.MODEL_CACHE_DIR)
    print("Using KV Cache:", config.USE_KV_CACHE)
    print("Math System Prompt:", config.Routers.Math.SYSTEM_PROMPT)
    save_config_to_file(config, "experiment_config.json")