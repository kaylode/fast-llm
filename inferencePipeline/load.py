import os
import time
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

## Adjust these when submitting to leaderboard
## During local testing, these can be overriden by setting in the .env file
os.environ['MODEL_CACHE_DIR'] = os.environ.get('MODEL_CACHE_DIR', r'/app/models')
os.environ['DEV'] = os.environ.get('DEV', '0')
os.environ['MODEL_NAME'] = os.environ.get('MODEL_NAME', 'google/gemma-3-270m-it')
os.environ['USE_KV_CACHE'] = os.environ.get('USE_KV_CACHE', "0") #'STATIC'  # STATIC or DYNAMIC
os.environ['USE_GPU'] = os.environ.get('USE_GPU', "0")  # '1' or '0'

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

                res = {'questionID': q['questionID'], 'answer': a}
                if os.environ.get('DEV', '0') == '1':
                    res['time_elapsed'] = elapsed_time
                    res['tokens_per_second'] = len(a.split()) /elapsed_time # tokens per second
            except KeyboardInterrupt:
                raise KeyboardInterrupt
            except:
                res = {'questionID': q['questionID'], 'answer': ''}
                if os.environ.get('DEV', '0') == '1':
                    res['time_elapsed'] = None
                    res['tokens_per_second'] = None
            answers.append(res)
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

        if os.environ['USE_KV_CACHE'] == 'STATIC':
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