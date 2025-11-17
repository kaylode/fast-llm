from fastllm_evaluation.metrics.base import BaseMetric
from fastllm_evaluation.utilities import ResponseParser
import json
import sglang as sgl
from sglang import system, user, assistant
import os
from pydantic import BaseModel, Field

port = os.getenv("LLM_PORT", 30000)
host = os.getenv("LLM_HOST", "g128")

sgl.set_default_backend(sgl.RuntimeEndpoint(f"http://{host}:{port}"))
print(f"Server started on http://{host}:{port}")

class AnswerSchema(BaseModel):
    justification: str = Field(..., description="A one-sentence justification for the score given.")
    score: int = Field(..., ge=0, le=1, description="Score indicating correctness (1 for correct, 0 for incorrect)")
    context: str = Field(..., description="Context of the question and expected answer.")
    analysis: str = Field(..., description="Detailed analysis of the candidate answer.")

@sgl.function
def sgl_output(s, system_prompt, user_prompt, temperature:float=0, max_tokens:int=100):

    s += system(system_prompt)
    s += assistant("I understand the task. I need to evaluate the QA pair based on the provided guidelines. Please provide the question, candidate answer, and ground truth answer for evaluation.")
    s += user("Now evaluate the following QA pair:\n" + user_prompt)
    s += assistant("Sure.")

    s += user("Please provide your analysis first on 3 dimensions sequentially: Context, Analysis, Justification. Then end your analysis with the word 'END ANALYSIS'.")
    s += assistant("Here is my analysis:" + sgl.gen("analysis", temperature=temperature, max_tokens=max_tokens, stop="END ANALYSIS"))

    s += user("Now, based on your analysis, please provide your final judgement including a one-sentence justification and a score of 0 or 1.")
    s += assistant("Here is my judgement:" + sgl.gen("judgement", temperature=temperature, max_tokens=max_tokens, stop='.') + ".\n Therefore, the score is " + sgl.gen("score", temperature=None, max_tokens=5) + ".")
    # s += user("Finally, please output your entire response as a valid JSON object in the required format: {\"justification\": <your justification>, \"score\": <your score>}.")
    s += user("Finally, please output your entire response as a valid JSON object in the required format")
    s += assistant(sgl.gen("output", temperature=temperature, max_tokens=max_tokens,
        json_schema=json.dumps(AnswerSchema.model_json_schema()),
    ))
    return s


def run_batch(system_prompt, prompts, temperature:float=0, max_tokens:int=100):
    states = sgl_output.run_batch(
        [
            {"system_prompt": system_prompt, "user_prompt": p, "temperature": temperature, "max_tokens": max_tokens} for p in prompts
        ],
        progress_bar=True,
    )
    return [state['output'].strip() if 'output' in state else '' for state in states]

class JudgeModelLocalHost(BaseMetric):

    JUDGE_SYSTEM_PROMPT = """You are a strict and objective evaluator for a question-answering task.  
Your job is to determine whether the candidate’s answer correctly answers the given question, based only on the ground truth answer.  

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
4. Provide detailed analysis on the following dimensions:
   - Context: Briefly describe the question and expected answer.
   - Analysis: Reason whether the candidate answer is semantically correct or not.
   - Justification: Provide a one-sentence justification for the score given.
5. Provide brief reasoning for your judgment.

### Examples

-- Example 1 --
Question: In which country is the Eiffel Tower located?
Ground Truth Answer: France
Candidate Answer: France

Reasoning:
1. Context: The question asks for the country where the Eiffel Tower is located. The expected answer is 'France'.
2. Analysis: The candidate's answer 'France' matches exactly and is semantically correct.
3. Justification: The answer correctly identifies the country, so the score is 1.

Your judgement should be:
- Justification: The answer correctly identifies the country, so the score is 1.
- Score: 1
---

-- Example 2 --
Question: Which nation was NOT involved in the 1921 Four-Power Treaty?
Options: A. France B. Great Britain C. Japan D. The Netherlands
Ground Truth Answer: D. The Netherlands
Candidate Answer: B

Reasoning:
1. Context: The question asks for the nation not involved in the 1921 Four-Power Treaty. The expected answer is 'D. The Netherlands'.
2. Analysis: The candidate's answer 'B' does not match the correct option.
3. Justification: The candidate chose the wrong option, so the score is 0."

Your judgement should be:
- Justification: The candidate chose the wrong option, so the score is 0.
- Score: 0
---

-- Example 3 --
Question: "The expression $6x^2 + 17x + 5$ can be written in the form $(Ax+1)(Bx+5)$ where $A$ and $B$ are integers. What is the value of $AB$?"
- Ground Truth Answer: "We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$. Thus, $A = 3$ and $B = 2$ so $AB = 3 \\cdot 2 = \\boxed{6}$."
Candidate Answer: 11

Reasoning:
1. Context: The question asks for the value of AB when factoring 6x^2 + 17x + 5. The expected answer is 6.
2. Analysis: The candidate's answer '11' is incorrect and does not match the ground truth value.
3. Justification: The candidate provided the wrong numeric value, so the score is 0.

Your judgement should be:
- Justification: The candidate provided the wrong numeric value, so the score is 0.
- Score: 0
---

-- Example 4 --
Question: "The expression $6x^2 + 17x + 5$ can be written in the form $(Ax+1)(Bx+5)$ where $A$ and $B$ are integers. What is the value of $AB$?"
- Ground Truth Answer: "6"
Candidate Answer: We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$. 

Reasoning:
1. Context: The question asks for the value of AB when factoring 6x^2 + 17x + 5. The expected answer is 6.
2. Analysis: The candidate's answer '$6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$' is incomplete without a final answer thus does not match the ground truth value.
3. Justification: The candidate provided partially correct reasoning but did not arrive at the final answer.

Your judgement should be:
- Justification: The candidate provided partially correct reasoning but did not arrive at the final answer.
- Score: 0

--- End of Examples --"""


    PROMPT="""Question: `{question_text}`
Ground Truth Answer: `{ground_truth_answer}`
Candidate Answer: `{candidate_answer}`"""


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
            "detail": scores,
            "llm-acc": sum(avg_scores) / len(avg_scores) if avg_scores else 0.0,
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
            messages = prompt
            batch_messages.append(messages)

        responses = run_batch(self.JUDGE_SYSTEM_PROMPT, batch_messages, temperature=self.temperature, max_tokens=self.max_new_tokens)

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
    judge = JudgeModelLocalHost(batch_size=2, max_new_tokens=512, temperature=0.0)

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
        'The given information tells us that $$\begin{{array}}{{c@{{\qquad}}c}} h(2)=j(2)=2, & h(4)=j(4)=6, h(6)=j(6)=12, & h(8)=j(8)=12. \end{{array}}$$If the graphs of $y=h(2x)$ and $y=2j(x)$ intersect at $(a,b),$ then $$h(2a)=2j(a)= b.$$Checking the possibilities in the table above, we see that $h(8)=2j(4)=12.$ Thus, the graphs of $y=h(2x)$ and $y=2j(x)$ intersect at $(4,12). Therefore, the sum of the coordinates of that point is $4+12=16.$',
        '2'
    ]
    ids = ["q1", "q2", 'q3', 'q4', 'q5']

    results = judge(predictions, ground_truths, questions, ids)
    print(json.dumps(results, indent=4))