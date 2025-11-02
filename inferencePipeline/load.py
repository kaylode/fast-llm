import os
import time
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
os.environ['QUANTIZATION'] = os.environ.get('QUANTIZATION', "0")  # '1' or '0'
os.environ['USE_FLASH_ATTENTION'] = os.environ.get('USE_FLASH_ATTENTION', "0")  # '1' or '0'

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from accelerate import Accelerator
from transformers import BitsAndBytesConfig

class MyModel:
    """
    https://huggingface.co/docs/transformers/main/en/llm_optims
    """
    SYSTEM_PROMPT = "You are a helpful assistant that provides concise answers to questions."
    PROMPT = 'Please provide a brief answer to the following question: {question}'

    def __init__(self):
        self.get_model()

    def __call__(self, questions):
        answers = []
        for q in questions:
            try:
                start_time = time.perf_counter() 
                a = self.get_answer(q['question'])
                elapsed_time = time.perf_counter()- start_time

                res = {'questionID': q['questionID'], 'answer': a}
                if os.environ.get('DEV', '0') == '1':
                    res['time_elapsed'] = elapsed_time
                    res['num_generated_tokens'] = len(a.split())
                    res['tokens_per_second'] = len(a.split()) /elapsed_time # tokens per second
            except KeyboardInterrupt:
                raise KeyboardInterrupt
            except:
                res = {'questionID': q['questionID'], 'answer': ''}
                if os.environ.get('DEV', '0') == '1':
                    res['time_elapsed'] = None
                    res['num_generated_tokens'] = None
                    res['tokens_per_second'] = None
            answers.append(res)
        return answers

    def get_model(self):
        model_name = os.environ.get('MODEL_NAME', 'google/gemma-3-4b-it')
        cache_dir = os.environ.get('MODEL_CACHE_DIR', r'/app/models')
  
        if 'DEV' in os.environ and os.environ['DEV'] == '1':
            model_name = os.path.join(cache_dir, model_name.split('/')[-1])
            cache_dir = None
        
        print(f"Loading model `{model_name}` from cache dir `{cache_dir}`")
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_name,
                                                  cache_dir=cache_dir)

        model_init_kwargs = dict(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir,
            dtype=torch.bfloat16
        )

        if os.environ['USE_GPU'] == '1':
            model_init_kwargs['device_map'] = 'auto'
        else:
            model_init_kwargs['device_map'] = 'cpu'
        
        if os.environ['QUANTIZATION'] != '0':
            use_bits = int(os.environ['QUANTIZATION'])
            assert use_bits in [4, 8], "Only 4-bit and 8-bit quantization are supported"
            print(f"Using {use_bits}-bit quantization for model")
            quantization_dict = {}
            if use_bits == 4:
                quantization_dict = {
                    "load_in_4bit": True,
                    "bnb_4bit_quant_type": "nf4",
                    "bnb_4bit_compute_type": torch.bfloat16
                }
            elif use_bits == 8:
                quantization_dict = {
                    "load_in_8bit": True
                }
            bnb_config = BitsAndBytesConfig(
                **quantization_dict
            )
            model_init_kwargs['quantization_config'] = bnb_config

        model = AutoModelForCausalLM.from_pretrained(**model_init_kwargs)

        if os.environ['USE_FLASH_ATTENTION'] == '1':
            model.set_attn_implementation("flash_attention_2")

        # if os.environ['USE_KV_CACHE'] != '0':
        #     model.generation_config.cache_implementation = "static"
        #     model.forward = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)

        if os.environ['SPECULATIVE_DECODING'] == '1':
            self.device = Accelerator().device

            model = model.to(self.device)
            assistant_model_name = os.path.join(cache_dir, 'google-gemma-3-270m-it')
            self.assistant_model = AutoModelForCausalLM.from_pretrained(assistant_model_name).to(self.device)

        self.model = model
        self.tokenizer = tokenizer

    def get_answer(self, question):
        prompt = self.PROMPT.format(question=question)

        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)
 
        # inputs = self.tokenizer.encode(prompt, padding=True, return_tensors='pt').to(self.model.device)
        # attention_mask = torch.ones_like(inputs)

        generate_kwargs = dict(
            **inputs,
            max_new_tokens=int(os.environ['MAX_NEW_TOKENS']),
            pad_token_id= self.tokenizer.eos_token_id,
            temperature=1.0,
            do_sample=False
        )

        if os.environ['USE_KV_CACHE'] == 'STATIC':
            print("Using STATIC KV Cache for generation")
            generate_kwargs['cache_implementation'] = "static"
        elif os.environ['USE_KV_CACHE'] == '1':
            print("Using DYNAMIC KV Cache for generation")
            generate_kwargs['use_cache'] = True
        if os.environ['SPECULATIVE_DECODING'] == '1':
            print("Using SPECULATIVE DECODING for generation")
            generate_kwargs['assistant_model'] = self.assistant_model

        outputs = self.model.generate(**generate_kwargs)

        answer = self.tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)

        return answer.strip().replace('\n', ' ')


def loadPipeline():
    return MyModel()


if __name__ == '__main__':

    pipeline = loadPipeline()

    questions = [{'questionID': 123, 'question': 'what is the capital of Ireland?'}, 
                 {'questionID': 456, 'question': 'what is the capital of Italy?'}]

    answers = pipeline(questions)

    print(answers)