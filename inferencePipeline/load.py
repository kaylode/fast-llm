import os
import time
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

USE_KV_CACHE = None #'STATIC'  # STATIC or DYNAMIC
USE_GPU = False

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

class MyModel:

    PROMPT = 'provide a brief answer to the following question: {question}'

    def __init__(self):
        self.get_model()

    def __call__(self, questions):
        answers = []
        for q in questions:
            try:
                start_time = time.perf_counter() 
                a = self.get_answer(q['question'])
                elapsed_time = time.perf_counter()- start_time
                tps = len(a.split()) /elapsed_time # tokens per second
            except:
                a = ''
                elapsed_time = None
                tps = None
            answers.append({'questionID': q['questionID'], 'answer': a, 'time_elapsed': elapsed_time, 'tokens_per_second': tps})
        return answers

    def get_model(self):
        model_name = os.environ.get('MODEL_NAME', 'google/gemma-3-270m-it')
        if 'MODEL_CACHE_DIR' in os.environ:
            cache_dir = os.environ['MODEL_CACHE_DIR']
        else:
            cache_dir = r'/app/models'
    
        if 'DEV' in os.environ and os.environ['DEV'] == '1':
            model_name = os.path.join(cache_dir, model_name.split('/')[-1])
            cache_dir = None
        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_name,
                                                  cache_dir=cache_dir)

        model_init_kwargs = dict(
            pretrained_model_name_or_path=model_name,
            cache_dir=cache_dir,
            dtype=torch.bfloat16
        )

        if USE_GPU:
            model_init_kwargs['device_map'] = 'auto'
        else:
            model_init_kwargs['device_map'] = 'cpu'
            
        model = AutoModelForCausalLM.from_pretrained(**model_init_kwargs)

        self.model = model
        self.tokenizer = tokenizer

    def get_answer(self, question):
        prompt = self.PROMPT.format(question=question)
 
        inputs = self.tokenizer.encode(prompt, padding=True, return_tensors='pt').to(self.model.device)

        attention_mask = torch.ones_like(inputs)

        generate_kwargs = dict(
            inputs=inputs,
            attention_mask=attention_mask,
            max_new_tokens=100,
            pad_token_id= self.tokenizer.eos_token_id,
        )

        if USE_KV_CACHE == 'STATIC':
            generate_kwargs['use_cache'] = True
            generate_kwargs['cache_implementation'] = "static"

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