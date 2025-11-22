class ExperimentConfig:
    """Experiment Configuration"""
    USE_GPU = True
    
    # Directory Configuration
    MODEL_CACHE_DIR = "/app/models/"
    SRC_CACHE_DIR = "/app/src/"

    # Timeout configuration   # seconds
    COMPLETION_REQUEST_TIMEOUT = 120
    PROCESS_REQUEST_TIMEOUT = 120
    
    # Benchmark Configuration
    # Available datasets:
    datasets = [
        "/app/src/data/final/questions_1611.csv"
        # "/app/src/data/final/pre_final_benchmark/sampled_math_data.csv",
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

    # NUM_SLOT_PER_INSTANCE = 4
    MAX_QUESTION_TOKENS = 406  # (ctx_size // n_process) - max_new_tokens = 8096 // 16 - 100

    MODEL_LIST = [
        {
            "MODEL_NAME": "google/gemma-3-4b-it",
            "LLAMAFILE_FLAGS": "--server --nobrowser --parallel 16 --threads-batch 16 --threads 16 --host localhost --temp 1.0 -to 1800 -cb -c 8096 -b 2048 --verbose --flash-attn --mlock --no-mmap", # -ngl 9999 --gpu auto
            "PORTS": [1234],
            "GGUF_FILE": '0', #"/app/src/inferencePipeline/gemma-3-270m-it.F16.gguf",
            "GGUF_Q": 'Q8_0' #'Q4_K_M',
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

        class Math:
            SYSTEM_PROMPT = "You're good at solving math. Solve the problem step-by-step and provide the final answer."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""
            MAX_NEW_TOKENS = 512
            PORTS = [1234]
            USE_PYTHON_CODE = False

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
            SYSTEM_PROMPT = "You are ChatGPT, an AI assistant. Answer as concisely as possible."
            PROMPT = "{question}"
            DEFAULT_ANSWER = ""  
            MAX_NEW_TOKENS = 50
            PORTS = [1234]

def loadConfig():
    return ExperimentConfig()

def saveConfig(config, filepath):
    import json
    with open(filepath, 'w') as f:
        json.dump(config.__dict__, f, indent=4)


if __name__ == "__main__":

    config = ExperimentConfig()
    print("Model Cache Directory:", config.MODEL_CACHE_DIR)
    print("Using KV Cache:", config.USE_KV_CACHE)
    print("Math System Prompt:", config.Routers.Math.SYSTEM_PROMPT)
    saveConfig(config, 'experiment_config.json')