

import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'

import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


class JudgeModel:

    JUDGE_PROMPT = """You are a strict and objective evaluator for a question-answering task.
Your job is to judge whether a candidate’s answer correctly answers the given question based only on the ground truth answer.

You will receive:

- Question: [question_text]
- Candidate Answer: [candidate_answer]
- Ground Truth Answer: [ground_truth_answer]

Instructions:

- Compare the candidate’s answer with the ground truth answer.
- If the candidate’s answer is semantically correct and matches the ground truth meaning (even if phrased differently), output 1.
- If the candidate’s answer is incorrect, incomplete, contradicts, or fails to match the ground truth meaning, output 0.
- Output only a single digit: 0 or 1. Do not output any explanation or extra text.

The question, candidate answer, and ground truth answer are as follows:
- Question: "{question_text}"
- Candidate Answer: "{candidate_answer}"
- Ground Truth Answer: "{ground_truth_answer}"

"""

    def __init__(self, model_name):
        self.get_model(model_name)

    def __call__(self, questions):
        answers = []
        for q in questions:
            # try:
            a = self.get_answer(q['question'], q['answer'], q['ground_truth'])
            # except:
                # a = ''
            answers.append({'questionID': q['questionID'], 'score': a})

        return answers

    def get_model(self, model_name):

        cache_dir = None
        model_name = f"/home/support/llm/{model_name}"

        tokenizer = AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_name,
                                                  cache_dir=cache_dir)

        model = AutoModelForCausalLM.from_pretrained(pretrained_model_name_or_path=model_name,
                                                     cache_dir=cache_dir,
                                                     device_map='auto',
                                                     dtype=torch.bfloat16)
        self.model = model
        self.tokenizer = tokenizer

    def get_answer(self, question, answer, ground_truth):
        prompt = self.JUDGE_PROMPT.format(
            question_text=question,
            candidate_answer=answer,
            ground_truth_answer=ground_truth
        )
 
        inputs = self.tokenizer.encode(prompt, padding=True, return_tensors='pt').to(self.model.device)

        attention_mask = torch.ones_like(inputs)

        outputs = self.model.generate(inputs,
                                      attention_mask=attention_mask,
                                      max_new_tokens=100,
                                      pad_token_id= self.tokenizer.eos_token_id)

        answer = self.tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)

        return answer.strip().replace('\n', ' ')


def loadPipeline(model_name):
    return JudgeModel(model_name)


if __name__ == '__main__':

    from load_data import load_questions

    questions = load_questions('llm-science')
    answers = json.load(open('inference_output.json', 'r'))
    model = loadPipeline(model_name="Qwen3-4B")
    answers = model(answers)

    print(answers)

