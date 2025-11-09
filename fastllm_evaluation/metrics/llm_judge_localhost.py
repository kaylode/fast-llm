from fastllm_evaluation.metrics.base import BaseMetric
from fastllm_evaluation.utilities import ResponseParser
import json
import sglang as sgl
import os
from pydantic import BaseModel, Field


port = os.getenv("LLM_PORT", 30000)
host = os.getenv("LLM_HOST", "g128")
print(f"Server started on http://{host}:{port}")

sgl.set_default_backend(sgl.RuntimeEndpoint(f"http://{host}:{port}"))


class AnswerSchema(BaseModel):
    context: str = Field(...,  description="Show how judge understand the question and the ground truth answer")
    analysis: str = Field(..., description="Analysis of the candidate answer, judge if the candidate answer is completed or not. If the users' answer is incomplete without final result, it should be marked as incomplete.")
    justification: str = Field(..., description="Justification for the score given")
    score: int = Field(..., ge=0, le=1, description="Score indicating correctness (1 for correct, 0 for incorrect)")


@sgl.function
def sgl_output(s, prompt, temperature:float=0, max_tokens:int=100):
    # s += "You are an geography expert. Given the country name, provide its capital city.\n"
    s += prompt + " \nreasoning: " + sgl.gen(
        "reasoning", temperature=temperature, 
        max_tokens=max_tokens,
    )
    s += " \nfinal json output: " + sgl.gen(
        "output", temperature=temperature, 
        max_tokens=max_tokens,
        json_schema=json.dumps(AnswerSchema.model_json_schema()),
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

    JUDGE_SYSTEM_PROMPT = """You are a strict and objective evaluator for a question-answering task.  
Your job is to determine whether the candidate’s answer correctly answers the given question, based only on the ground truth answer.  

Respond **only** in the required JSON format — no extra text or commentary outside of it.

---

### Task Context
Questions will belong to **one of three topics**: Geography, History, or Algebra.  
Follow these topic-specific guidelines:
- **Geography / History:** Answers should be brief, factual, and directly relevant — no elaboration needed.
- **Algebra:** Answers may include only the final result, or a short reasoning leading to that result. If the users' answer is incomplete without final result, it should be marked as incomplete.
- For **multiple-choice** questions, correctness depends solely on matching the correct choice in the ground truth answer.

---

### Evaluation Rules
1. Compare the *candidate’s answer* with the *ground truth answer*.  
2. If the candidate’s answer is **semantically correct** (even if phrased differently), assign **score = 1**.  
3. If the answer is **incorrect, incomplete, irrelevant, or contradictory**, assign **score = 0**.  
4. Provide brief reasoning for your judgment — then output the result strictly in JSON format.

---

### Required Output Format
Your entire response must be a **valid JSON object**:
```json
{{
  "context": "Briefly describe the question and expected answer.",
  "analysis": "State whether the candidate answer is semantically correct and why.",
  "justification": "Give a one-sentence explanation for the score.",
  "score": 0 or 1
}}

Only integers 0 or 1 are allowed for "score".

Do not include any text outside this JSON block.

---

### Examples

Example 1
Question: In which country is the Eiffel Tower located?
Ground Truth Answer: France
Candidate Answer: France

Your judgement should be:
{{
  "context": "The question asks for the country where the Eiffel Tower is located. The expected answer is 'France'.",
  "analysis": "The candidate's answer 'France' matches exactly and is semantically correct.",
  "justification": "The answer correctly identifies the country, so the score is 1.",
  "score": 1
}}

Example 2
Question: Which nation was NOT involved in the 1921 Four-Power Treaty?
Options: A. France B. Great Britain C. Japan D. The Netherlands
Ground Truth Answer: D. The Netherlands
Candidate Answer: B

Your judgement should be:
{{
  "context": "The question asks for the nation not involved in the 1921 Four-Power Treaty. The expected answer is 'D. The Netherlands'.",
  "analysis": "The candidate's answer 'B' does not match the correct option.",
  "justification": "The candidate chose the wrong option, so the score is 0.",
  "score": 0
}}

Example 3
Question: "The expression $6x^2 + 17x + 5$ can be written in the form $(Ax+1)(Bx+5)$ where $A$ and $B$ are integers. What is the value of $AB$?"
- Ground Truth Answer: "We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$. Thus, $A = 3$ and $B = 2$ so $AB = 3 \\cdot 2 = \\boxed{6}$."
Candidate Answer: 11

Your judgement should be:
{{
  "context": "The question asks for the value of AB when factoring 6x^2 + 17x + 5. The expected answer is 6.",
  "analysis": "The candidate's answer '11' is incorrect and does not match the ground truth value.",
  "justification": "The candidate provided the wrong numeric value, so the score is 0.",
  "score": 0
}}

Example 4
Question: "The expression $6x^2 + 17x + 5$ can be written in the form $(Ax+1)(Bx+5)$ where $A$ and $B$ are integers. What is the value of $AB$?"
- Ground Truth Answer: "6"
Candidate Answer: We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$. 

Your judgement should be:
{{
  "context": "The question asks for the value of AB when factoring 6x^2 + 17x + 5. The expected answer is 6.",
  "analysis": "The candidate's answer '$6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$' is incomplete without a final answer thus does not match the ground truth value.",
  "justification": "The candidate provided partially correct reasoning but did not arrive at the final answer.",
  "score": 0
}}"""


    PROMPT="""---
Evaluation Input

Now evaluate the following QA pair:

Question: {question_text}
Ground Truth Answer: {ground_truth_answer}
Candidate Answer: {candidate_answer}

Output only the JSON object as described above."""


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
                    'context': a.get('context', ''), 
                    'analysis': a.get('analysis', ''),
                    'justification': a.get('justification', ''),
                })
                avg_scores.append(int(a['score']))

        return {
            "llm-acc": sum(avg_scores) / len(avg_scores) if avg_scores else 0.0,
            "detail": scores,
        }

    def get_answer_batch(self, questions, answers, ground_truths, parse_json:bool=True):
        batch_messages = []
        # Prepare all messages for the batch
        for q, a, g in zip(questions, answers, ground_truths):
            prompt = self.PROMPT.format(
                question_text=q,
                candidate_answer=a,
                ground_truth_answer=g
            )
            messages = self.JUDGE_SYSTEM_PROMPT + '\n\n' + prompt
            
            batch_messages.append(messages)

        responses = run_batch(batch_messages, temperature=self.temperature, max_tokens=self.max_new_tokens)
        print(responses)

        # results = [safe_json_load(responses[i]) for i in range(len(responses))]

        results = []
        for response in responses:
            if parse_json:
                try:
                    result = self.parser.parse_json(response)[0]
                    result['score'] = min(1, int(result.get('score', 0)))
                    result['context'] = result.get('context', 'Error')
                    result['analysis'] = result.get('analysis', 'Error')
                    result['justification'] = result.get('justification', 'Error')
                    results.append(result)
                except:
                    results.append({'score': 0, 'context': f'Parsing error. LLM Output: {response}'})
            else:
                results.append({'score': 0, 'context': f'Parsing error. LLM Output: {response}'})

        return results



if __name__ == '__main__':
    # Test the JudgeModelLocalHost
    judge = JudgeModelLocalHost(batch_size=2, max_new_tokens=1024, temperature=0.0)

    # {
    #     "questionID": 169,
    #     "question": "How many Indigenous languages were designated in Togo in 1975?",
    #     "target": "Two",
    #     "prediction": "16.",
    #     "score": 1,
    #     "context": "the question is how many bugs were reported in 2020",
    #     "analysis": "the text mentions 1720 bugs were reported in 2020",
    #     "justification": "Thus Reading of the Text"
    # }

    questions = [
        "In which genus was the orange-spotted bulbul originally described in 1821?",
        "What's the population of \u00d6zbek, \u015eaban\u00f6z\u00fc according to the 2021 census?",
        "The expression 6x^2 + 17x + 5 can be written as (Ax+1)(Bx+5). What is AB?",
        "Given that the graphs of $y=h(x)$ and $y=j(x)$ intersect at $(2,2),$ $(4,6),$ $(6,12),$ and $(8,12),$ there is one point where the graphs of $y=h(2x)$ and $y=2j(x)$ must intersect. What is the sum of the coordinates of that point?",
        "How many Indigenous languages were designated in Togo in 1975?",
    ]
    ground_truths = [
        "Turdus",
        "121 (acceptable range: anything between 119 and 123)",
        "6",
        "16",
        'two'
    ]
    predictions = [
        "Neophanta",
        "Approximately 430,000",
        "We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$.",
        'The given information tells us that $$\begin{{array}}{{c@{{\qquad}}c}} h(2)=j(2)=2, & h(4)=j(4)=6, h(6)=j(6)=12, & h(8)=j(8)=12. \end{{array}}$$If the graphs of $y=h(2x)$ and $y=2j(x)$ intersect at $(a,b),$ then $$h(2a)=2j(a)= b.$$Checking the possibilities in the table above, we see that $h(8)=2j(4)=12.$ Thus, the graphs of $y=h(2x)$ and $y=2j(x)$ intersect at $(4,12)'
        '2'
    ]
    ids = ["q1", "q2", 'q3', 'q4', 'q5']

    results = judge(predictions, ground_truths, questions, ids)
    print(json.dumps(results, indent=4))