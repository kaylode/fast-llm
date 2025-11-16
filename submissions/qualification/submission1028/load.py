

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class MyModel:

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
        model_name = 'google/gemma-3-270m-it'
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
        self.model = model
        self.tokenizer = tokenizer

    def get_answer(self, question):
        prompt = f'provide a brief answer to the following question: {question}'
 
        inputs = self.tokenizer.encode(prompt, padding=True, return_tensors='pt').to(self.model.device)

        attention_mask = torch.ones_like(inputs)

        outputs = self.model.generate(inputs,
                                      attention_mask=attention_mask,
                                      max_new_tokens=100,
                                      pad_token_id= self.tokenizer.eos_token_id)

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