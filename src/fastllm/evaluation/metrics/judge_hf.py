

import os.path as osp
from typing import Optional

from fastllm.evaluation.metrics.base import BaseMetric
from fastllm.evaluation.parser import ResponseParser


class JudgeModel(BaseMetric):
    """
    If use openai/gpt-oss-20b, https://cookbook.openai.com/articles/gpt-oss/run-transformers
    """

    SYSTEM_PROMPT = """You are a strict and objective evaluator for a question-answering task.
Your job is to judge whether a candidate’s answer correctly answers the given question based only on the ground truth answer. Your response shold follow these instructions strictly:

Instructions:
- Compare the candidate’s answer with the ground truth answer.
- If the candidate’s answer is semantically correct and matches the ground truth meaning (even if phrased differently), output 1.
- If the candidate’s answer is incorrect, irrelevant, incomplete, contradicts, or fails to match the ground truth meaning, output 0.
- Output only a single binary digit: 0 or 1.
- Provide your judgment following this JSON format exactly:
```json
{{
    "context": <compare the candidate answer with the ground truth answer and provide a brief explanation here>,
    "score": int (0 or 1) # 1 if correct, 0 if incorrect, no partial credit
}}
```"""

    JUDGE_PROMPT = """Here are the candidate’s answer and the ground truth answer:
```
- Question: "{question_text}"
- Ground Truth Answer: "{ground_truth_answer}"
- Candidate Answer: "{candidate_answer}"
```

Give your brief judgement and score following the JSON format above.
"""

    def __init__(self, model_name, model_cache_dir: Optional[str] = None, max_new_tokens:int=100, **kwargs):
        self.model_path = model_cache_dir
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.parser = ResponseParser()
        self.get_model(model_cache_dir, model_name)

    def __call__(self, predictions, targets, inputs, ids, topics=None, *args, **kwargs):
        scores = []
        avg_scores = []
        for p, t, inp, i in zip(predictions, targets, inputs, ids):
            a = self.get_answer(inp, p, t)
            try:
                score = min(1, max(0, int(a.get('score', 0))))
            except (TypeError, ValueError):
                score = 0
            scores.append({
                'questionID': i, 'question': inp,
                'target': t, 'prediction': p,
                'score': score,
                'context': a.get('context', ''),
            })
            avg_scores.append(score)

        return {
            "llm-acc": sum(avg_scores) / len(avg_scores) if avg_scores else 0.0,
            "detail": scores,
        }

    def get_model(self, model_path, model_name):
        """Load ``model_path/<model stem>`` if that directory exists, else ``model_name`` from the HF cache."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from fastllm.compat import dtype_kwarg

        local = osp.join(model_path, model_name.split('/')[-1]) if model_path else None
        source = local if local and osp.isdir(local) else model_name
        cache_dir = None if source == local else model_path

        self.tokenizer = AutoTokenizer.from_pretrained(source, cache_dir=cache_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            source, cache_dir=cache_dir, device_map='auto', **dtype_kwarg(torch.bfloat16)
        )

    def get_answer(self, question, answer, ground_truth, parse_json:bool=True):
        prompt = self.JUDGE_PROMPT.format(
            question_text=question,
            candidate_answer=answer,
            ground_truth_answer=ground_truth
        )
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

        outputs = self.model.generate(**inputs,
                                      max_new_tokens=self.max_new_tokens,
                                      pad_token_id= self.tokenizer.eos_token_id)

        answer = self.tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)

        if parse_json:
            try:
                response = self.parser.parse_json(answer)[0]
                response['score'] = response.get('score', 0)
                response['context'] = response.get('context', 'Error')
                return response
            except:
                return {'score': 0, 'context': f'Parsing error. LLM Output: {answer}'}
        else:
            return answer.strip().replace('\n', ' ')
