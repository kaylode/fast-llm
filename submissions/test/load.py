import os
import time
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ["TOKENIZERS_PARALLELISM"] = "false"  # To prevent long warnings :)
## Adjust these when submitting to leaderboard
## During local testing, these can be overriden by setting in the .env file
os.environ['MODEL_CACHE_DIR'] = r'/app/models'
os.environ['DEV'] = os.environ.get('DEV', '0')
os.environ['MODEL_NAME'] = 'google/gemma-3-1b-it'
os.environ['USE_GPU'] = "0"
os.environ['MAX_NEW_TOKENS'] = "100"
os.environ['SPECULATIVE_DECODING'] = "1"  
os.environ['QUANTIZATION'] = "1"   # pip install "bitsandbytes==0.48.2"
os.environ['USE_RAG'] = "0"  
os.environ['GGUF'] = "1"   # pip install "gguf==0.17.1"

import torch
# Set optimal thread count for AMD CPU
torch.set_num_threads(torch.get_num_threads())

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers import BitsAndBytesConfig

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

try:
    import subprocess
    import sys
    def install(package):
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-U", package])
    print("installing bitsandbytes...")
    install("bitsandbytes")
    print("installed bitsandbytes successfully...")
except:
    os.environ['QUANTIZATION'] = '0'
    print("installed bitsandbytes failed...")

"gguf-0.17.1"
GGUF_PATHS = {
    'google/gemma-3-4b-it': 'inferencePipeline/gemma-3-4b-it-qat-Q4_0.gguf',
    'google/gemma-3-1b-it': 'inferencePipeline/gemma-3-1b-it-qat-Q4_0.gguf',
    'google/gemma-3-270m-it': 'inferencePipeline/gemma-3-270m-it-Q8_0.gguf',
    'Qwen/Qwen3-1.7B': 'inferencePipeline/Qwen3-1.7B-Q3_K_M.gguf',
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

sample_question = 'What is a large language model?'

def get_answer(model_name, assistant_model_name, model, assistant_model, tokenizer, assistant_tokenizer, question, do_speculative_decoding='1'):

    SYSTEM_PROMPT="""You are a concise and accurate question-answering assistant.
Your task is to answer the question directly and briefly, without providing any explanation or extra text.

Instructions:

- The question will be about math, geography, or history.
- Always give a short, factual, and correct answer — no reasoning or justification.
- If the question is multiple choice, respond only with the correct option letter or text.
- If the question is math-related or algebra, you need to reason briefly before coming to the final answer.
- Do not include phrases like “The answer is…”, just the answer itself.
- Keep the response as short as possible"""

    PROMPT = 'Please provide a brief answer to the following question: {question}'
    
    prompt = PROMPT.format(question=question)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": prompt},
    ]

    chat_template_dict = dict(
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    if model_name.lower().startswith('qwen'):
        # disable qwen thinking to speed up inference
        chat_template_dict['enable_thinking'] = False

    inputs = tokenizer.apply_chat_template(
        messages,
        **chat_template_dict
    ).to(model.device)

    # inputs = self.tokenizer.encode(prompt, padding=True, return_tensors='pt').to(self.model.device)
    # attention_mask = torch.ones_like(inputs)
    """
    https://docs.unsloth.ai/models/gemma-3-how-to-run-and-fine-tune
    0 (lowest quality, fastest speed) < S < M < L (highest quality, slowest speed).
    """
    generate_kwargs = dict(
        **inputs,
        max_new_tokens=10,
        pad_token_id= tokenizer.eos_token_id,
        temperature=1.0,
        do_sample=False
    )

    if do_speculative_decoding == '1':
        generate_kwargs['assistant_model'] = assistant_model
        if (
            model_name == 'google/gemma-3-1b-it'
            and assistant_model_name == 'google/gemma-3-270m-it'
        ) or (
            model_name == 'Qwen/Qwen3-4B'
            and assistant_model_name == 'Qwen/Qwen3-1.7B'
        ):
            pass
        else:
            generate_kwargs['assistant_tokenizer'] = assistant_tokenizer
        generate_kwargs['tokenizer'] = tokenizer
        generate_kwargs['prompt_lookup_num_tokens'] = 5

    outputs = model.generate(**generate_kwargs)
    answer = tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
    return answer.strip().replace('\n', ' ')


def test_quantization(model_name):
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name,
    )
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        quantization_config=BitsAndBytesConfig(
            load_in_8bit=True
        )
    )

    answer = get_answer(
        model_name=model_name,
        assistant_model_name=None,
        model=model,
        assistant_model=None,
        tokenizer=tokenizer,
        assistant_tokenizer=None,
        question=sample_question,
        do_speculative_decoding='0'
    )
    return answer

def test_gguf_loading(
    model_name: str,
    gguf_path: str
):
    """
    Test loading a model and tokenizer with GGUF file.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=model_name,
        gguf_file=gguf_path
    )
    model = AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_name,
        gguf_file=gguf_path
    )
    print(f"Successfully loaded {model_name} with GGUF file {gguf_path}")

    answers = get_answer(
        model_name=model_name,
        assistant_model_name=None,
        model=model,
        assistant_model=None,
        tokenizer=tokenizer,
        assistant_tokenizer=None,
        question=sample_question,
        do_speculative_decoding='0'
    )

    return answers


def test_speculative_decoding(
    model_name: str,
    assistant_model_name: str,
    gguf_path: str = None,
    assistant_gguf_path: str = None
):
    """w
    Test speculative decoding setup.
    """
    model_kwargs = dict(
        pretrained_model_name_or_path=model_name,
    )
    if gguf_path:
        model_kwargs['gguf_file'] = gguf_path

    assistant_model_kwargs = dict(
        pretrained_model_name_or_path=assistant_model_name,
    )
    if assistant_gguf_path:
        assistant_model_kwargs['gguf_file'] = assistant_gguf_path

    model = AutoModelForCausalLM.from_pretrained(**model_kwargs)
    assistant_model = AutoModelForCausalLM.from_pretrained(**assistant_model_kwargs)

    tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_name)
    assistant_tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=assistant_model_name)

    answers = get_answer(
        model_name=model_name,
        assistant_model_name=assistant_model_name,
        model=model,
        assistant_model=assistant_model,
        tokenizer=tokenizer,
        assistant_tokenizer=assistant_tokenizer,
        question=sample_question,
        do_speculative_decoding='1'
    )
    return answers


class MyModel:
    """
    https://huggingface.co/docs/transformers/main/en/llm_optims
    """

    def __init__(self):
        print("Available models in cache dir:")
        print(os.listdir(os.environ['MODEL_CACHE_DIR']))
        
        os.environ['ASSISTANT_MODEL_NAME'] = os.environ.get('ASSISTANT_MODEL_NAME', '0')
        if os.environ['ASSISTANT_MODEL_NAME'] == '0':
            os.environ['ASSISTANT_MODEL_NAME'] = ASSISTANT_PAIRS.get(os.environ['MODEL_NAME'], '0')
        if os.environ['ASSISTANT_MODEL_NAME'] == '0':
            os.environ['SPECULATIVE_DECODING'] = '0'

        model_name = os.environ.get('MODEL_NAME', 'google/gemma-3-4b-it')
        assistant_model_name = os.environ.get('ASSISTANT_MODEL_NAME', 'google/gemma-3-1b-it')
        cache_dir = os.environ.get('MODEL_CACHE_DIR', r'/app/models')

        print(f"Loading model `{model_name}` from cache dir `{cache_dir}`")
        if 'DEV' in os.environ and os.environ['DEV'] == '1':
            model_name = os.path.join(cache_dir, model_name.split('/')[-1])
            assistant_model_name = os.path.join(cache_dir, assistant_model_name.split('/')[-1])
            cache_dir = None

        begin = time.perf_counter()

        try:
            start_time = time.perf_counter()
            answer1 = test_speculative_decoding(
                model_name=model_name,
                assistant_model_name=assistant_model_name,
                gguf_path=GGUF_PATHS.get(model_name, None),
                assistant_gguf_path=GGUF_PATHS.get(assistant_model_name, None)
            )
            elapsed = time.perf_counter() - start_time
            print(f"Speculative decoding test completed in {elapsed:.2f} seconds.")
            print("Length of answer:", len(answer1.split()))
            print("Answer:", answer1)
            print(f"Token per second: {len(answer1.split())/elapsed:.2f} tokens/sec")
        except Exception as e:
            print(f"Speculative decoding test failed: {e}")

        try:
            start_time = time.perf_counter()
            answer2 = test_gguf_loading(
                model_name=model_name,
                gguf_path=GGUF_PATHS.get(model_name, None)
            )
            elapsed = time.perf_counter() - start_time
            print(f"GGUF loading test completed in {elapsed:.2f} seconds.")
            print("Length of answer:", len(answer2.split()))
            print("Answer:", answer2)
            print(f"Token per second: {len(answer2.split())/elapsed:.2f} tokens/sec")
        except Exception as e:
            print(f"GGUF loading test failed: {e}")

        try:
            start_time = time.perf_counter()
            answer3 = test_quantization(model_name=model_name)
            elapsed = time.perf_counter() - start_time
            print(f"Quantization test completed in {elapsed:.2f} seconds.")
            print("Length of answer:", len(answer3.split()))
            print("Answer:", answer3)
            print(f"Token per second: {len(answer3.split())/elapsed:.2f} tokens/sec")
        except Exception as e:
            print(f"Quantization test failed: {e}")


        end = time.perf_counter()
        print(f"Model loading and testing completed in {end - begin:.2f} seconds.")
        asdd

    def __call__(self, questions):
        print(questions)
        raise NotImplementedError("This is a template for loading models. Please implement the inference logic here.")
        return answers


def loadPipeline():
    return MyModel()
