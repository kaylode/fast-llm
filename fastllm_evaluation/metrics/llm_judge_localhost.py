from .base import BaseMetric
from fastllm_evaluation.utilities import ResponseParser
import sglang as sgl
import os

port = os.getenv("LLM_PORT", 30000)
host = os.getenv("LLM_HOST", "g128")
print(f"Server started on http://{host}:{port}")

sgl.set_default_backend(sgl.RuntimeEndpoint(f"http://{host}:{port}"))

@sgl.function
def sgl_output(s, prompt, temperature:float=0, max_tokens:int=100):
    # s += "You are an geography expert. Given the country name, provide its capital city.\n"
    s += prompt + " \nanswer: " + sgl.gen(
        "output", temperature=temperature, 
        max_tokens=max_tokens
    )

def run_batch(prompts, temperature:float=0, max_tokens:int=100):
    states = sgl_output.run_batch(
        [
            {"prompt": p, "temperature": temperature, "max_tokens": max_tokens} for p in prompts
        ],
        progress_bar=True,
    )
    return [state['output'].strip() if 'output' in state else '' for state in states]

class JudgeModelLocalHost(BaseMetric):

    JUDGE_PROMPT = """You are a strict and objective evaluator for a question-answering task.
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
```

Here are the candidate’s answer and the ground truth answer:
```
- Question: "{question_text}"
- Ground Truth Answer: "{ground_truth_answer}"
- Candidate Answer: "{candidate_answer}"
```

Give your judgement and score following the JSON format above.
"""

    def __init__(self, batch_size:int=32, max_new_tokens:int=100, temperature:float=1.0, **kwargs):
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.parser = ResponseParser()

    def __call__(self, predictions, targets, inputs, ids, *args, **kwargs):
        scores = []
        avg_scores = []
        
        # Process data in batches
        for i in range(0, len(predictions), self.batch_size):
            batch_end = min(i + self.batch_size, len(predictions))
            
            pred_batch = predictions[i:batch_end]
            target_batch = targets[i:batch_end]
            input_batch = inputs[i:batch_end]
            id_batch = ids[i:batch_end]
            
            # Process batch (you'd need to modify get_answer to handle batches)
            batch_results = self.get_answer_batch(input_batch, pred_batch, target_batch)
            
            for j, (p, t, inp, idx) in enumerate(zip(pred_batch, target_batch, input_batch, id_batch)):
                a = batch_results[j]
                scores.append({
                    'questionID': idx, 'question': inp, 
                    'target': t, 'prediction': p, 
                    'score': int(a['score']), 
                    'context': a['context'], 
                })
                avg_scores.append(int(a['score']))

        return {
            "llm-acc": sum(avg_scores) / len(avg_scores) if avg_scores else 0.0,
            "detail": scores,
        }

    def get_answer_batch(self, questions, answers, ground_truths, parse_json:bool=True):
        prompts = [
            self.JUDGE_PROMPT.format(
                question_text=q,
                candidate_answer=a,
                ground_truth_answer=g
            )
            for q, a, g in zip(questions, answers, ground_truths)
        ]

        responses = run_batch(prompts, temperature=self.temperature, max_tokens=self.max_new_tokens)
        results = []
        for response in responses:
            if parse_json:
                try:
                    result = self.parser.parse_json(response)[0]
                    result['score'] = min(1, int(result.get('score', 0)))
                    result['context'] = result.get('context', 'Error')
                    results.append(result)
                except:
                    results.append({'score': 0, 'context': f'Parsing error. LLM Output: {response}'})
            else:
                results.append({'score': 0, 'context': f'Parsing error. LLM Output: {response}'})

        return results
 