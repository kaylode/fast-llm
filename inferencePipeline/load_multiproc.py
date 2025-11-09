import os
import time
import torch
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # To prevent long warnings :)
## Adjust these when submitting to leaderboard
## During local testing, these can be overriden by setting in the .env file
os.environ['MODEL_CACHE_DIR'] = os.environ.get('MODEL_CACHE_DIR', r'/app/models')
os.environ['DEV'] = os.environ.get('DEV', '0')
os.environ['MODEL_NAME'] = os.environ.get('MODEL_NAME', 'google/gemma-3-4b-it')
os.environ['USE_KV_CACHE'] = os.environ.get('USE_KV_CACHE', "0") #'STATIC'  # STATIC or DYNAMIC
os.environ['USE_GPU'] = os.environ.get('USE_GPU', "0")  # '1' or '0'
os.environ['MAX_NEW_TOKENS'] = os.environ.get('MAX_NEW_TOKENS', "100")  # '1' or '0'
os.environ['SPECULATIVE_DECODING'] = os.environ.get('SPECULATIVE_DECODING', "0")  # '1' or '0'
os.environ['QUANTIZATION'] = os.environ.get('QUANTIZATION', "0")  # '1' or '0' # pip install "bitsandbytes==0.48.2"
os.environ['ATTENTION_TYPE'] = os.environ.get('ATTENTION_TYPE', "default")  # flash_attention_2, sdpa, eager  # pip install "flash-attn"
os.environ['USE_RAG'] = os.environ.get('USE_RAG', "0")  # '1' or '0'
os.environ['WARM_UP_INIT'] = os.environ.get('WARM_UP_INIT', "0")  # '1' or '0'
os.environ['TORCH_COMPILE'] = os.environ.get('TORCH_COMPILE', "0")  # '1' or '0'
os.environ['GGUF'] = os.environ.get('GGUF', "0")  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['MEMORY_EFFICIENT'] = os.environ.get('MEMORY_EFFICIENT', "0")
os.environ['FUSE_LAYERS'] = os.environ.get('FUSE_LAYERS', "0")
os.environ['BATCH_SIZE'] = os.environ.get('BATCH_SIZE', "4")  # Add this line
os.environ['N_PROCESS'] = os.environ.get('N_PROCESS', '4')
os.environ['N_THREADS'] = os.environ.get('N_THREADS', str(torch.get_num_threads()))

import json
from transformers import AutoTokenizer, AutoModelForCausalLM
from accelerate import Accelerator
from transformers import BitsAndBytesConfig
# from multiprocessing import Pool
import torch.multiprocessing as mp
torch.set_num_threads(torch.get_num_threads())

# Patch for missing activation function in some transformers versions -- Required for AWQ models
from transformers import activations
from transformers.activations import NewGELUActivation, GELUActivation

try:
    from transformers.activations import PytorchGELUTanh
except ImportError:
    from transformers.activations import GELUTanh
    activations.PytorchGELUTanh = GELUTanh
    PytorchGELUTanh = GELUTanh

try:
    from inferencePipeline.retrieval import get_retriever
except ImportError:
    os.environ['USE_RAG'] = "0"

if os.environ['QUANTIZATION'] != '0':
    try:
        import subprocess
        import sys
        def install(package):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", package])
        install("bitsandbytes")
    except:
        os.environ['QUANTIZATION'] = '0'

"gguf-0.17.1"
GGUF_PATHS = {
    'google/gemma-3-4b-it': 'ggufs/gemma-3-4b-it-qat-Q4_0.gguf',
    'google/gemma-3-1b-it': 'ggufs/gemma-3-1b-it-qat-Q4_0.gguf',
    'google/gemma-3-270m-it': 'ggufs/gemma-3-270m-it-Q8_0.gguf',
    'Qwen/Qwen3-1.7B': 'ggufs/Qwen3-1.7B-Q3_K_M.gguf',
}


ASSISTANT_PAIRS = {
    'google/gemma-3-4b-it': 'google/gemma-3-1b-it',
    'google/gemma-3-1b-it': 'google/gemma-3-270m-it',
    'google/gemma-3-270m-it': None, # smallest model might not have assistant
    'Qwen/Qwen3-4B': 'Qwen/Qwen3-1.7B',
    'Qwen/Qwen3-0.6': 'google/gemma-3-270m-it',
    'Qwen/Qwen3-1.7B': 'Qwen/Qwen3-0.6B',
}

# see the directories
import glob
directories = glob.glob('**/', recursive=True)
for directory in directories:
    print(directory)



# Global vars used inside subprocesses
MODEL = None
TOKENIZER = None
ASSISTANT_MODEL = None
ASSISTANT_TOKENIZER = None

def _init_worker(threads_per_proc: int, get_model_fn: callable):
    """Initializer: runs ONCE per process to load the model."""
    global MODEL, TOKENIZER, ASSISTANT_MODEL, ASSISTANT_TOKENIZER
    os.environ["OMP_NUM_THREADS"] = str(threads_per_proc)
    os.environ["MKL_NUM_THREADS"] = str(threads_per_proc)

    # Call the class-provided method to get model & tokenizer
    MODEL, TOKENIZER, ASSISTANT_MODEL, ASSISTANT_TOKENIZER = get_model_fn()

    if os.environ['WARM_UP_INIT'] == '1':
        print("Warming up the model...")
        prompt =  "What is the capital of Ireland?"
        for _ in range(5):
            a = get_batch_answers(
                [prompt], 
            )

SYSTEM_PROMPT="""You are a concise and accurate question-answering assistant.
Your task is to answer the question directly and briefly, without providing any explanation or extra text.

Instructions:

- The question will be about math, geography, or history.
- Always give a short, factual, and correct answer — no reasoning or justification.
- If the question is multiple choice, respond only with the correct option letter or text.
- If the question is math-related, you may reason briefly but then output the final numeric or symbolic answer.
- Do not include phrases like “The answer is…”, just the answer itself.
- Keep the response as short as possible"""

PROMPT = 'Please provide a brief answer to the following question: {question}'


def get_batch_answers(
    questions, 
):

    global MODEL, TOKENIZER, ASSISTANT_MODEL, ASSISTANT_TOKENIZER
    model = MODEL
    tokenizer = TOKENIZER
    assistant_model = ASSISTANT_MODEL
    assistant_tokenizer = ASSISTANT_TOKENIZER

    """Process multiple questions in a single batch"""
    batch_messages = []
    
    # Prepare all messages for the batch
    for question in questions:
    
        prompt = PROMPT.format(question=question)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        batch_messages.append(messages)
    
    # Tokenize all messages at once
    chat_template_dict = dict(
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        padding=True,  # Important for batching
        truncation=True,
        max_length=2048  # Adjust based on your needs
    )
    
    if os.environ['MODEL_NAME'].lower().startswith('qwen'):
        chat_template_dict['enable_thinking'] = False
    
    """
    https://docs.unsloth.ai/models/gemma-3-how-to-run-and-fine-tune
    0 (lowest quality, fastest speed) < S < M < L (highest quality, slowest speed).
    """
    # Apply chat template to all messages
    inputs = tokenizer.apply_chat_template(batch_messages, **chat_template_dict).to(model.device)

    # Generation parameters
    generate_kwargs = dict(
        **inputs,
        max_new_tokens=int(os.environ['MAX_NEW_TOKENS']),
        pad_token_id=tokenizer.eos_token_id,
        temperature=1.0,
        do_sample=False
    )
    
    if os.environ['SPECULATIVE_DECODING'] == '1':
        generate_kwargs['assistant_model'] = assistant_model
        if (
            os.environ['MODEL_NAME'] == 'google/gemma-3-1b-it'
            and os.environ['ASSISTANT_MODEL_NAME'] == 'google/gemma-3-270m-it'
        ) or (
            os.environ['MODEL_NAME'] == 'Qwen/Qwen3-4B'
            and os.environ['ASSISTANT_MODEL_NAME'] == 'Qwen/Qwen3-1.7B'
        ):
            pass
        else:
            generate_kwargs['assistant_tokenizer'] = assistant_tokenizer
        generate_kwargs['tokenizer'] = tokenizer
        generate_kwargs['prompt_lookup_num_tokens'] = 5
    
    # Generate responses
    with torch.no_grad():
        outputs = model.generate(**generate_kwargs)
    
    # Decode answers
    answers = []
    for i, output in enumerate(outputs):
        # Get the generated tokens (excluding input)
        generated_tokens = output[len(inputs[i]):]
        answer = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        answers.append(answer.strip().replace('\n', ' '))
    return answers


def get_answer(questions, batch_size=1):
    # Process questions in batches
    answers = []
    for i in range(0, len(questions), batch_size):
        batch_questions = questions[i:i + batch_size]
        start_time = time.perf_counter()
        batch_answers = get_batch_answers([q['question'] for q in batch_questions])
        elapsed_time = time.perf_counter() - start_time
        
        # Create results for each question in the batch
        for j, (q, a) in enumerate(zip(batch_questions, batch_answers)):
            res = {'questionID': q['questionID'], 'answer': a}
            if os.environ.get('DEV', '0') == '1':
                # For batched processing, divide total time by batch size
                res['time_elapsed'] = elapsed_time / len(batch_questions)
                res['num_generated_tokens'] = len(a.split())
                res['tokens_per_second'] = len(a.split()) / (elapsed_time / len(batch_questions))
            answers.append(res)
    return answers

class MyModel:
    """
    https://huggingface.co/docs/transformers/main/en/llm_optims
    """
    

    def __init__(self, threads_per_proc: int = 8):
        # self.get_model()
        self.counter = 0
        self.total_time = 0
        self.num_processes = int(os.environ.get('N_PROCESS', '4'))
        self.threads_per_proc = int(os.environ.get('N_THREADS', '8'))

        print("Available models in cache dir:")
        print(os.listdir(os.environ['MODEL_CACHE_DIR']))
        device = "cuda" if os.environ['USE_GPU'] == '1' and torch.cuda.is_available() else 'cpu'

        if os.environ['SPECULATIVE_DECODING'] == '1':
            os.environ['ASSISTANT_MODEL_NAME'] = os.environ.get('ASSISTANT_MODEL_NAME', '0')
            if os.environ['ASSISTANT_MODEL_NAME'] == '0':
                os.environ['ASSISTANT_MODEL_NAME'] = ASSISTANT_PAIRS.get(os.environ['MODEL_NAME'], '0')
            if os.environ['ASSISTANT_MODEL_NAME'] == '0':
                os.environ['SPECULATIVE_DECODING'] = '0'

        if os.environ['USE_RAG'] != '0':
            self.topk = 3
            self.retriever = get_retriever(
                retriever_type=os.environ['USE_RAG'].lower(),
                embedding_model_name='sentence-transformers/all-MiniLM-L12-v2',
                device=device
            )

        env_vars = {k:v for k,v in os.environ.items()}
        print(json.dumps(env_vars, indent=4))

        # Create a pool with model preloaded in each worker
        self.pool = mp.Pool(
            processes=self.num_processes,
            initializer=_init_worker,
            initargs=(
                self.threads_per_proc, 
                MyModel.get_model
            )

        )

    

    def __call__(self, questions):

        chunk_size = len(questions) // self.num_processes
        chunks = [questions[i:i + chunk_size] for i in range(0, len(questions), chunk_size)]

        results_nested = self.pool.map(get_answer, chunks, int(os.environ.get('BATCH_SIZE', 1)))

        # flatten results
        answers = [item for sublist in results_nested for item in sublist]
        return answers

    @staticmethod
    def get_model():
        model_name = os.environ.get('MODEL_NAME', 'google/gemma-3-4b-it')
        assistant_model_name = os.environ.get('ASSISTANT_MODEL_NAME', 'google/gemma-3-1b-it')
        cache_dir = os.environ.get('MODEL_CACHE_DIR', r'/app/models')

        print(f"Loading model `{model_name}` from cache dir `{cache_dir}`")
        if 'DEV' in os.environ and os.environ['DEV'] == '1':
            model_name = os.path.join(cache_dir, model_name.split('/')[-1])
            assistant_model_name = os.path.join(cache_dir, assistant_model_name.split('/')[-1])
            cache_dir = None
        
        # 1. Setup tokenizer first
        tokenizer_dict = dict(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir
        )
        if os.environ['GGUF'] == '1' and model_name in GGUF_PATHS:
            gguf_file_path = GGUF_PATHS[model_name]
            print(f"Using GGUF file at: {gguf_file_path}")
            tokenizer_dict['gguf_file'] = gguf_file_path
            
        tokenizer = AutoTokenizer.from_pretrained(**tokenizer_dict)

        # 2. Setup model initialization kwargs
        model_init_kwargs = dict(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir,
            dtype=torch.float32
        )

        # 3. Set attention implementation BEFORE loading model

        # In get_model method, update attention setup:
        # 3. Set attention implementation BEFORE loading model
        attention_type = os.environ['ATTENTION_TYPE']
        if attention_type != "default":
            if attention_type == "flash_attention_2":
                model_init_kwargs['attn_implementation'] = "flash_attention_2"
            elif attention_type == "sdpa" or attention_type == "1":
                model_init_kwargs['attn_implementation'] = "sdpa"  # Scaled Dot Product Attention
            elif attention_type == "eager":
                model_init_kwargs['attn_implementation'] = "eager"


        # 4. Handle device mapping
        if os.environ['USE_GPU'] == '1':
            model_init_kwargs['device_map'] = 'auto'
        else:
            model_init_kwargs['device_map'] = 'cpu'
        
        # 5. Setup quantization config
        if os.environ['QUANTIZATION'] != '0':
            use_bits = int(os.environ['QUANTIZATION'])
            assert use_bits in [4, 8], "Only 4-bit and 8-bit quantization are supported"
            quantization_dict = {}
            if use_bits == 4:
                quantization_dict = {   
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_type": torch.float32
                }
            elif use_bits == 8:
                quantization_dict = {
                    "load_in_8bit": True,
                    "llm_int8_enable_fp32_cpu_offload": True,
                }
            bnb_config = BitsAndBytesConfig(**quantization_dict)
            model_init_kwargs['quantization_config'] = bnb_config

        # 6. Handle GGUF
        if 'gguf_file' in tokenizer_dict:
            model_init_kwargs['gguf_file'] = tokenizer_dict['gguf_file']
            
        # 7. Load the main model
        model = AutoModelForCausalLM.from_pretrained(**model_init_kwargs)

        # 8. Setup advanced KV cache configuration
        cache_strategy = os.environ['USE_KV_CACHE'].lower()
        if cache_strategy == "static" or cache_strategy == "1":
            model.generation_config.cache_implementation = "static"
            model.generation_config.max_cache_len = 4096
        elif cache_strategy == "dynamic":
            model.generation_config.cache_implementation = "dynamic"
        elif cache_strategy == "sliding_window":
            if hasattr(model.config, 'sliding_window'):
                model.config.sliding_window = 2048

        # 9. Handle speculative decoding - load assistant model
        if os.environ['SPECULATIVE_DECODING'] == '1':
            
            assistant_model = AutoModelForCausalLM.from_pretrained(
                pretrained_model_name_or_path=assistant_model_name,
                cache_dir=cache_dir,
                dtype=torch.float32
            ).to(model.device)

            if os.environ['QUANTIZATION'] == '0' and os.environ['USE_GPU'] == '1':
                device = Accelerator().device
                if model.device != device:
                    model = model.to(device)
                assistant_model.to(device)

            assistant_tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path=assistant_model_name,
                cache_dir=cache_dir
            )
        else:
            assistant_model = None
            assistant_tokenizer = None

        # 10. Apply torch.compile LAST (avoid conflicts with quantization)
        if os.environ['TORCH_COMPILE'] == '1':
            # Skip compile if using quantization as they can conflict
            if os.environ['QUANTIZATION'] == '0':
                model = torch.compile(model, mode="max-autotune", fullgraph=True)
            else:
                print("Warning: Skipping torch.compile due to quantization being enabled")

        if os.environ['MEMORY_EFFICIENT'] == '1':
            # Enable memory efficient attention
            if hasattr(model.config, 'use_memory_efficient_attention'):
                model.config.use_memory_efficient_attention = True
            
            # Clear cache periodically
            if hasattr(torch.cuda, 'empty_cache'):
                torch.cuda.empty_cache()

        # 13. Layer fusion and inference optimizations
        if os.environ['FUSE_LAYERS'] == '1':
            try:
                from torch.jit import freeze
                model.eval()
                # Fuse certain operations for inference
                if hasattr(torch.nn.utils, 'fuse_conv_bn_eval'):
                    torch.nn.utils.fuse_conv_bn_eval(model)
            except Exception as e:
                print(f"Layer fusion failed: {e}")

        # 11. Layer fusion and inference optimizations
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

        return model, tokenizer, assistant_model, assistant_tokenizer


    def __del__(self):
        self.pool.close()
        self.pool.join()

        try:
            print(f"Total questions processed: {self.counter}")
            print(f"Total processing time: {self.total_time:.2f} seconds")
        except:
            pass


def loadPipeline():
    return MyModel()


if __name__ == '__main__':

    pipeline = loadPipeline()

    questions = [{'questionID': 123, 'question': 'what is the capital of Ireland?'}, 
                 {'questionID': 456, 'question': 'what is the capital of Italy?'}]

    answers = pipeline(questions)

    print(answers)