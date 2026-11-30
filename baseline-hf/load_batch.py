import os
import os.path as osp
import time
import subprocess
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
os.environ['GGUF_FILE'] = os.environ.get('GGUF_FILE', "0")  # '1' or '0' # pip install "gguf==0.17.1"
os.environ['MEMORY_EFFICIENT'] = os.environ.get('MEMORY_EFFICIENT', "0")
os.environ['FUSE_LAYERS'] = os.environ.get('FUSE_LAYERS', "0")
os.environ['BATCH_SIZE'] = os.environ.get('BATCH_SIZE', "32")  # Add this line
os.environ['GGUF_Q'] = os.environ.get('GGUF_Q', "f16")  # '1' or '0' # pip install "gguf==0.17.1"

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from accelerate import Accelerator
from transformers import BitsAndBytesConfig
from .convert_hf_to_gguf import convert_hf_to_gguf

# Patch for missing activation function in some transformers versions -- Required for AWQ models
from transformers import activations
from transformers.activations import NewGELUActivation, GELUActivation
torch.set_num_threads(torch.get_num_threads())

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
    'google/gemma-3-4b-it': 'gemma-3-4b-it-qat-Q4_0.gguf',
    'google/gemma-3-1b-it': 'gemma-3-1b-it-qat-Q4_0.gguf',
    'google/gemma-3-270m-it': 'gemma-3-270m-it-Q8_0.gguf',
    'Qwen/Qwen3-1.7B': 'Qwen3-1.7B-Q3_K_M.gguf',
    'Qwen/Qwen3-4B': 'Qwen3-4B-Q4_K_M.gguf',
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

print(os.getcwd())

from pathlib import Path
root = Path("/home/appuser")
all_paths = list(root.rglob("*"))  # recursively matches all files and dirs
for path in all_paths:
    print(path)


root = Path("/app")
all_paths = list(root.rglob("*"))  # recursively matches all files and dirs
for path in all_paths:
    print(path)

class MyModel:
    """
    https://huggingface.co/docs/transformers/main/en/llm_optims
    """
    # SYSTEM_PROMPT = "You are a helpful assistant that provides concise answers to questions."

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

    SYSTEM_PROMPT_RAG = """You are a concise and factual question-answering assistant.
Your task is to answer questions based on the given context and your knowledge, providing a short and accurate answer only.

Instructions:

- Use the context only if it helps answer the question correctly.
- If the context is irrelevant or empty, answer based on your factual knowledge.
- The question will be about math, geography, or history.
- Always give a brief, factual, and correct answer — no explanations, reasoning, or extra words.
- If the question is multiple choice, reply only with the correct option letter or text.
- For math questions, you may think through reasoning internally but output only the final numeric or symbolic answer.
- Keep the response as short as possible. Your final output must be just the answer, nothing else."""

    PROMPT_RAG = """Given the context as follows: 
```
{context}
```

Please provide a brief answer to the following question: 
```
{question}
```"""

    def __init__(self):
        self.get_model()
        self.counter = 0
        self.total_time = 0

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
                device=device
            )
            

        if os.environ['WARM_UP_INIT'] == '1':
            print("Warming up the model...")
            prompt =  'What is the significance of the Mona Lisa painting?'
            for _ in range(10):
                a = self.get_batch_answers([prompt])

        
        env_vars = {k:v for k,v in os.environ.items()}
        print(json.dumps(env_vars, indent=4))

    def __call__(self, questions):
        batch_size = int(os.environ.get('BATCH_SIZE', '1'))
        return self._process_batched(questions, batch_size)
    

    def _process_batched(self, questions, batch_size):
        """New batched processing"""
        answers = []
        
        # Process questions in batches
        for i in range(0, len(questions), batch_size):
            batch_questions = questions[i:i + batch_size]
            self.counter += len(batch_questions)
            
            try:
                start_time = time.perf_counter()
                batch_answers = self.get_batch_answers([q['question'] for q in batch_questions])
                elapsed_time = time.perf_counter() - start_time
                self.total_time += elapsed_time
                
                # Create results for each question in the batch
                for j, (q, a) in enumerate(zip(batch_questions, batch_answers)):
                    res = {'questionID': q['questionID'], 'answer': a}
                    # For batched processing, divide total time by batch size
                    res['time_elapsed'] = elapsed_time / len(batch_questions)
                    res['num_generated_tokens'] = len(a.split())
                    res['tokens_per_second'] = len(a.split()) / (elapsed_time / len(batch_questions))
                    answers.append(res)
                    
            except KeyboardInterrupt:
                raise KeyboardInterrupt
            except Exception as e:
                # Handle batch failure - create empty answers for all questions in batch
                for q in batch_questions:
                    res = {'questionID': q['questionID'], 'answer': ''}
                    res['time_elapsed'] = None
                    res['num_generated_tokens'] = None
                    res['tokens_per_second'] = None
                    answers.append(res)
                raise Exception(e) # for debugging
                
        return answers

    def get_model(self):
        model_name = os.environ.get('MODEL_NAME', 'google/gemma-3-4b-it')
        assistant_model_name = os.environ.get('ASSISTANT_MODEL_NAME', 'google/gemma-3-1b-it')
        cache_dir = os.environ.get('MODEL_CACHE_DIR', r'/app/models')
        ori_model_name = model_name
        ori_assistant_model_name = assistant_model_name

        print(f"Loading model `{model_name}` from cache dir `{cache_dir}`")
        if 'DEV' in os.environ and os.environ['DEV'] == '1':
            model_name = os.path.join(cache_dir, model_name.split('/')[-1])
            assistant_model_name = os.path.join(cache_dir, assistant_model_name.split('/')[-1])
            cache_dir = None

        # if os.environ['GGUF'] == '1':
        # converting snapshots to local directories for gguf loading
        model = AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir,
            dtype=torch.bfloat16
        )
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir,
        )
        # save to local directory
        model_name_stem = model_name.replace('/', '_')
        hf_saved_model = f'./exported/{model_name_stem}'
        os.makedirs(hf_saved_model, exist_ok=True)
        tokenizer.save_pretrained(hf_saved_model)
        model.save_pretrained(hf_saved_model)

        model_name = hf_saved_model
        cache_dir = None
        
        # 1. Setup tokenizer first
        tokenizer_dict = dict(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir,
            local_files_only=True
        )

        # 2. Setup model initialization kwargs
        model_init_kwargs = dict(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir,
            # dtype=torch.bfloat16
            local_files_only=True,
            dtype=torch.float32
        )

        # 6. Handle GGUF
        if os.environ['GGUF'] == '1':
            if os.environ.get('GGUF_FILE', "0") == '0': # no gguf given, convert from hf to gguf
                saved_gguf_file = f"{ori_model_name.split('/')[-1]}-gguf"
                print("No GGUF file provided, converting from HuggingFace to GGUF format...")
                gguf_file = f'./exported/{model_name_stem}/{saved_gguf_file}.gguf'
                print(f"Converting model to GGUF format, saving to {gguf_file} ...")
                # python convert_hf_to_gguf.py ./exported/gemma-3-270m-it --outfile model-{quantization_type}.gguf --outtype {quantization_type} --split-max-size 50G
                convert_hf_to_gguf(
                    model_path=hf_saved_model,
                    outfile=gguf_file,
                    outtype=os.environ.get('GGUF_Q', 'f16'),
                    split_max_size='50G'
                )
            else:
                gguf_file = os.environ.get('GGUF_FILE')
                saved_gguf_file = osp.basename(gguf_file.split('/')[-1])
                print(f"Using provided GGUF file: {gguf_file}")
                # copy the gguf file to current directory
                subprocess.run(['cp', gguf_file, f'./exported/{model_name_stem}/{saved_gguf_file}.gguf'])
            tokenizer_dict['gguf_file'] = f'{saved_gguf_file}.gguf'
            model_init_kwargs['gguf_file'] = tokenizer_dict['gguf_file']

        tokenizer = AutoTokenizer.from_pretrained(**tokenizer_dict)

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
                    "bnb_4bit_compute_type": torch.bfloat16
                }
            elif use_bits == 8:
                quantization_dict = {
                    "load_in_8bit": True,
                    "llm_int8_enable_fp32_cpu_offload": True,
                }
            bnb_config = BitsAndBytesConfig(**quantization_dict)
            model_init_kwargs['quantization_config'] = bnb_config

            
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
                dtype=torch.bfloat16
            )
            assistant_tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path=assistant_model_name,
                cache_dir=cache_dir,
            )
            # save to local directory
            model_name_stem = model_name.replace('/', '_')
            hf_saved_model = f'./exported/{model_name_stem}'
            os.makedirs(hf_saved_model, exist_ok=True)
            assistant_tokenizer.save_pretrained(hf_saved_model)
            assistant_model.save_pretrained(hf_saved_model)

            assistant_model_name = hf_saved_model
            cache_dir = None
            
            assistant_tokenizer_dict = dict(
                pretrained_model_name_or_path=assistant_model_name,
                cache_dir=cache_dir
            )

            assistant_model_dict = dict(
                pretrained_model_name_or_path=assistant_model_name,
                cache_dir=cache_dir,
                dtype=torch.float32
            )

            if os.environ['GGUF'] == '1':

                gguf_file = os.environ.get('ASSISTANT_GGUF_FILE')
                saved_gguf_file = osp.basename(gguf_file.split('/')[-1])
                print(f"Using provided assistant GGUF file: {gguf_file}")
                # copy the gguf file to current directory
                subprocess.run(['cp', gguf_file, f'./exported/{model_name_stem}/{saved_gguf_file}.gguf'])
                assistant_tokenizer_dict['gguf_file'] = f'{saved_gguf_file}.gguf'
                assistant_model_dict['gguf_file'] = f'{saved_gguf_file}.gguf'

                    
            self.assistant_model = AutoModelForCausalLM.from_pretrained(
                **assistant_model_dict
            ).to(model.device)

            self.assistant_tokenizer = AutoTokenizer.from_pretrained(
                **assistant_tokenizer_dict
            )

            if os.environ['QUANTIZATION'] == '0' and os.environ['USE_GPU'] == '1':
                device = Accelerator().device
                if model.device != device:
                    model = model.to(device)
                self.assistant_model.to(device)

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

        self.model = model
        self.tokenizer = tokenizer

    def get_batch_answers(self, questions):
        """Process multiple questions in a single batch"""
        batch_messages = []
        
        # Prepare all messages for the batch
        for question in questions:
            if os.environ['USE_RAG'] != '0':
                context = self.retriever.retrieve(query=question, top_k=self.topk)
                prompt = self.PROMPT_RAG.format(question=question, context=context.text.str.cat(sep="\n"))
                messages = [
                    {"role": "system", "content": self.SYSTEM_PROMPT_RAG},
                    {"role": "user", "content": prompt},
                ]
            else:
                prompt = self.PROMPT.format(question=question)
                messages = [
                    {"role": "system", "content": self.SYSTEM_PROMPT},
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
        inputs = self.tokenizer.apply_chat_template(batch_messages, **chat_template_dict).to(self.model.device)

        # Generation parameters
        generate_kwargs = dict(
            **inputs,
            max_new_tokens=int(os.environ['MAX_NEW_TOKENS']),
            pad_token_id=self.tokenizer.eos_token_id,
            temperature=1.0,
            do_sample=False
        )
        
        if os.environ['SPECULATIVE_DECODING'] == '1':
            generate_kwargs['assistant_model'] = self.assistant_model
            if (
                os.environ['MODEL_NAME'] == 'google/gemma-3-1b-it'
                and os.environ['ASSISTANT_MODEL_NAME'] == 'google/gemma-3-270m-it'
            ) or (
                os.environ['MODEL_NAME'] == 'Qwen/Qwen3-4B'
                and os.environ['ASSISTANT_MODEL_NAME'] == 'Qwen/Qwen3-1.7B'
            ):
                pass
            else:
                generate_kwargs['assistant_tokenizer'] = self.assistant_tokenizer
            generate_kwargs['tokenizer'] = self.tokenizer
            generate_kwargs['prompt_lookup_num_tokens'] = 5
        
        # Generate responses
        with torch.no_grad():
            outputs = self.model.generate(**generate_kwargs)
        
        # Decode answers
        answers = []
        for i, output in enumerate(outputs):
            # Get the generated tokens (excluding input)
            generated_tokens = output[len(inputs[i]):]
            answer = self.tokenizer.decode(generated_tokens, skip_special_tokens=True)
            answers.append(answer.strip().replace('\n', ' '))
        return answers
    
    def __del__(self):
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