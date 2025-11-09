

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['USE_KV_CACHE'] = "1" #'STATIC'  # STATIC or DYNAMIC
os.environ['MAX_NEW_TOKENS'] = "100" #'STATIC'  # STATIC or DYNAMIC

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class MyModel:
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
                raise Exception() # for debugging
            answers.append(res)
        return answers

    def get_model(self):
        model_name = 'google/gemma-3-4b-it'

        cache_dir = os.environ.get('MODEL_CACHE_DIR', r'/app/models')
        if 'DEV' in os.environ and os.environ['DEV'] == '1':
            model_name = os.path.join(cache_dir, model_name.split('/')[-1])
            cache_dir = None

        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_name,
                                                  cache_dir=cache_dir)

        model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path=model_name,
                                                     cache_dir=cache_dir,
                                                     device_map='auto',
                                                     dtype=torch.bfloat16)
        
        # if os.environ['USE_KV_CACHE'] != '0':
        #     model.generation_config.cache_implementation = "static"
        #     model.forward = torch.compile(model.forward, mode="reduce-overhead", fullgraph=True)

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
            # print("Using STATIC KV Cache for generation")
            generate_kwargs['cache_implementation'] = "static"
        elif os.environ['USE_KV_CACHE'] == '1':
            # print("Using DYNAMIC KV Cache for generation")
            generate_kwargs['use_cache'] = True
       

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