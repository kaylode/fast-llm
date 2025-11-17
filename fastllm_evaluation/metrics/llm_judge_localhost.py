from fastllm_evaluation.metrics.base import BaseMetric
from fastllm_evaluation.utilities import ResponseParser
import json
import sglang as sgl
from sglang import system, user, assistant
import os
from pydantic import BaseModel, Field

port = os.getenv("LLM_PORT", 30000)
host = os.getenv("LLM_HOST", "localhost")

sgl.set_default_backend(sgl.RuntimeEndpoint(f"http://{host}:{port}"))
print(f"Server started on http://{host}:{port}")

class AnswerSchema(BaseModel):
    context: str = Field(..., description="Context of the question and expected answer.")
    analysis: str = Field(..., description="Detailed analysis of the candidate answer.")
    justification: str = Field(..., description="A one-sentence justification for the score given.")
    score: int = Field(..., ge=0, le=1, description="Score indicating correctness (1 for correct, 0 for incorrect)")


# @sgl.function
# def sgl_output(s, system_prompt, user_prompt, temperature:float=0, max_tokens:int=100):
#     """
#     https://huggingface.co/blog/paresh2806/sglang-efficient-llm-workflows
#     """
#     s += system(system_prompt)
#     s += assistant("I understand the task and the examples above. Now please provide the question, candidate answer, and ground truth answer for me to evaluate.")
#     s += user("Please evaluate the following QA pair:\n```" + user_prompt + "\n```")
#     s += user("Please provide your analysis first on 3 dimensions sequentially: Context, Analysis, Justification.")
#     s += assistant("Context:" + sgl.gen("analysis", stop=".") + "Analysis:" + sgl.gen("analysis", stop=".") + "Justification:" + sgl.gen("analysis", stop=".\n"))
#     s += user("Now, based on your analysis, please provide your final judgement including a one-sentence justification and a score of 0 or 1.")
#     s += assistant("Here is my judgement:" + sgl.gen("judgement", stop='.') + "\nBased on that, the candidate answer is " + sgl.gen("judgement", choices=['correct', 'incorrect', 'incomplete'], max_tokens=2) + ".\n Therefore, the score of the candidate answer is " + sgl.gen("score", choices=['0', '1'], max_tokens=2) + ".")
#     s += user("Finally, please output your entire response as a valid JSON object in the required format")
#     s += assistant(sgl.gen("output",
#         json_schema=json.dumps(AnswerSchema.model_json_schema()),
#     ))
#     return s

@sgl.function
def sgl_output(s, system_prompt, question, candidate_answer, ground_truth):
    """
    https://huggingface.co/blog/paresh2806/sglang-efficient-llm-workflows
    """
    s += system(system_prompt)
    s += user(
        f"Given this question: `{question}`\n" +
        f"The correct answer is: `{ground_truth}`\n"
    )
    s += assistant("I understand.")
    s += user("Is this the candidate answer correct, incorrect, or incomplete? " + f"`{candidate_answer}`")
    s += assistant(
        "The candidate answer is " + sgl.gen("complete", choices=['correct', 'incorrect', 'incomplete'], max_tokens=2) + "."
    )

    s += user("Please provide your analysis first on 3 dimensions sequentially: Context, Analysis, Justification.")
    s += assistant("\n-Context:" + sgl.gen("analysis", stop=".") + "\n-Analysis:" + sgl.gen("analysis", stop=".") + "\n-Justification:" + sgl.gen("analysis", stop=".\n"))

    s += user("Based on the above, what is your final judgement? ")
    s += assistant(
        "Based on that, the candidate answer is " + sgl.gen("judgement", choices=['correct', 'incorrect', 'incomplete'], max_tokens=2) + ".\n Therefore, the score of the candidate answer is " + sgl.gen("score", choices=['0', '1'], max_tokens=2) + "."
    )
    s += user("Please output your entire response as a valid JSON object in the required format")
    s += assistant(sgl.gen("output",
        json_schema=json.dumps(AnswerSchema.model_json_schema()),
        max_tokens=1024,
    ))
    return s

def run_batch(system_prompt, questions, candidate_answers, ground_truths):
    states = sgl_output.run_batch(
        [
            {"system_prompt": system_prompt, "question": q, "candidate_answer": c, "ground_truth": g} for q, c, g in zip(questions, candidate_answers, ground_truths)
        ],
        progress_bar=True,
    )
    breakpoint()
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
"""

# """
# ### Examples

# -- Example 1 --
# Question: In which country is the Eiffel Tower located?
# Ground Truth Answer: France
# Candidate Answer: France

# Reasoning:
# 1. Context: The question asks for the country where the Eiffel Tower is located. The expected answer is 'France'.
# 2. Analysis: The candidate's answer 'France' matches exactly and is semantically correct.
# 3. Justification: The answer correctly identifies the country, so the score is 1.

# Your judgement should be:
# - Justification: The answer correctly identifies the country, so the score is 1.
# - Score: 1
# ---

# -- Example 2 --
# Question: Which nation was NOT involved in the 1921 Four-Power Treaty?
# Options: A. France B. Great Britain C. Japan D. The Netherlands
# Ground Truth Answer: D. The Netherlands
# Candidate Answer: B

# Reasoning:
# 1. Context: The question asks for the nation not involved in the 1921 Four-Power Treaty. The expected answer is 'D. The Netherlands'.
# 2. Analysis: The candidate's answer 'B' does not match the correct option.
# 3. Justification: The candidate chose the wrong option, so the score is 0."

# Your judgement should be:
# - Justification: The candidate chose the wrong option, so the score is 0.
# - Score: 0
# ---

# -- Example 3 --
# Question: "The expression $6x^2 + 17x + 5$ can be written in the form $(Ax+1)(Bx+5)$ where $A$ and $B$ are integers. What is the value of $AB$?"
# - Ground Truth Answer: "We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$. Thus, $A = 3$ and $B = 2$ so $AB = 3 \\cdot 2 = \\boxed{6}$."
# Candidate Answer: 11

# Reasoning:
# 1. Context: The question asks for the value of AB when factoring 6x^2 + 17x + 5. The expected answer is 6.
# 2. Analysis: The candidate's answer '11' is incorrect and does not match the ground truth value.
# 3. Justification: The candidate provided the wrong numeric value, so the score is 0.

# Your judgement should be:
# - Justification: The candidate provided the wrong numeric value, so the score is 0.
# - Score: 0
# ---

# -- Example 4 --
# Question: "The expression $6x^2 + 17x + 5$ can be written in the form $(Ax+1)(Bx+5)$ where $A$ and $B$ are integers. What is the value of $AB$?"
# - Ground Truth Answer: "6"
# Candidate Answer: We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$. 

# Reasoning:
# 1. Context: The question asks for the value of AB when factoring 6x^2 + 17x + 5. The expected answer is 6.
# 2. Analysis: The candidate's answer '$6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$' is incomplete without a final answer thus does not match the ground truth value.
# 3. Justification: The candidate provided partially correct reasoning but did not arrive at the final answer.

# Your judgement should be:
# - Justification: The candidate provided partially correct reasoning but did not arrive at the final answer.
# - Score: 0

# --- End of Examples --
# """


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
        # batch_messages = []
        # # Prepare all messages for the batch
        # for q, a, g in zip(questions, answers, ground_truths):
        #     prompt = self.PROMPT.format(
        #         question_text=q,
        #         candidate_answer=a,
        #         ground_truth_answer=g
        #     )
        #     messages = prompt
        #     batch_messages.append(messages)

        responses = run_batch(
            self.JUDGE_SYSTEM_PROMPT, questions, answers, ground_truths
        )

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
                except Exception as e:
                    results.append({'score': 0, 'analysis': str(e), 'context': f'Parsing error. LLM Output: {response}'})
            else:
                results.append({'score': 0, 'analysis': str(e), 'context': f'Parsing error. LLM Output: {response}'})

        return results



if __name__ == '__main__':
    # Test the JudgeModelLocalHost
    judge = JudgeModelLocalHost(batch_size=4, max_new_tokens=1024, temperature=0.0)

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
        "The quotient of two positive integers is $\\frac{5}{2}$ and their product is 160. What is the value of the larger of the two integers?",
        "The expression 6x^2 + 17x + 5 can be written as (Ax+1)(Bx+5). What is AB?",
        "Given that the graphs of $y=h(x)$ and $y=j(x)$ intersect at $(2,2),$ $(4,6),$ $(6,12),$ and $(8,12),$ there is one point where the graphs of $y=h(2x)$ and $y=2j(x)$ must intersect. What is the sum of the coordinates of that point?",
        "What is the value of \\[\\frac{x^1\\cdot x^2\\cdot x^3\\cdots x^{15}}{x^2\\cdot x^4 \\cdot x^6 \\cdots x^{20}}\\]if $x=2$?"
    ]
    ground_truths = [
        "Let $2x$ be the smaller integer.  Then the larger integer is $5x$.  The product of the integers is 160, so $(2x)(5x)=160\\implies 10x^2=160 \\implies x^2=16$.  Since $x$ is positive, this implies $x=4$ which in turn implies that the larger integer is $5\\cdot4=\\boxed{20}$.",
        "121 (acceptable range: anything between 119 and 123)",
        "16",
        "The numerator is equal to $x^{1+2+3+\\cdots + 15}$. The exponent is the sum of the first 15 consecutive positive integers, so its sum is $\\frac{15\\cdot16}{2}=120$. So the numerator is $x^{120}$.\nThe denominator is equal to $x^{2+4+6+\\cdots + 20}=x^{2(1+2+3+\\cdots + 10)}$. The exponent is twice the sum of the first 10 consecutive positive integers, so its sum is $2\\cdot \\frac{10\\cdot11}{2}=110$. So the denominator is $x^{110}$.\nThe entire fraction becomes $\\frac{x^{120}}{x^{110}}=x^{120-110}=x^{10}$. Plugging in $x=2$ yields $2^{10}=\\boxed{1024}$."
    ]
    predictions = [
        "Let the two positive integers be $x$ and $y$. We are given that $\\frac{x}{y} = \\frac{5}{2}$ and $xy = 160$.\nFrom the first equation, we have $",
        "We see that $6x^2 + 17x + 5$ can be rewritten as $(3x + 1)(2x + 5)$.",
        'The given information tells us that $$\begin{{array}}{{c@{{\qquad}}c}} h(2)=j(2)=2, & h(4)=j(4)=6, h(6)=j(6)=12, & h(8)=j(8)=12. \end{{array}}$$If the graphs of $y=h(2x)$ and $y=2j(x)$ intersect at $(a,b),$ then $$h(2a)=2j(a)= b.$$Checking the possibilities in the table above, we see that $h(8)=2j(4)=12.$ Thus, the graphs of $y=h(2x)$ and $y=2j(x)$ intersect at $(4,12). Therefore, the sum of the coordinates of that point is $4+12=16.$',
        "\\[\\frac{x^1\\cdot x^2\\cdot x^3\\cdots x^{15}}{x^2\\cdot x^4 \\cdot x^6 \\cdots x^{20}} = \\frac{x^{"
    ]

    ids = ["q1", "q2", 'q3', 'q4']

    results = judge(predictions, ground_truths, questions, ids)
    print(json.dumps(results, indent=4))