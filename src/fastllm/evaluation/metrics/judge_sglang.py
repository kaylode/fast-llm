"""Structured LLM-as-a-judge on an SGLang server.

The judge program walks the model through a constrained verdict
(correct / incorrect / incomplete), a three-part analysis (context, analysis,
justification), and a final JSON object matching ``AnswerSchema``.
Math answers that ``validate_math_answer`` already marks correct skip the LLM.

Start a server with deploy/sglang-judge, then point at it with
``LLM_HOST``/``LLM_PORT`` (default localhost:30000).
"""
from __future__ import annotations

import json
import os
from typing import Callable, List, Optional

from pydantic import BaseModel, Field

from fastllm.evaluation.metrics.base import BaseMetric
from fastllm.evaluation.metrics.math_grader import validate_math_answer
from fastllm.evaluation.parser import ResponseParser


class AnswerSchema(BaseModel):
    context: str = Field(..., description="Context of the question and expected answer.")
    analysis: str = Field(..., description="Detailed analysis of the candidate answer.")
    justification: str = Field(..., description="A one-sentence justification for the score given.")
    score: int = Field(..., ge=0, le=1, description="Score indicating correctness (1 for correct, 0 for incorrect)")


_PROGRAM = None


def _judge_program():
    """Build the SGLang program on first use, so importing this module needs no server."""
    global _PROGRAM
    if _PROGRAM is not None:
        return _PROGRAM
    import sglang as sgl
    from sglang import assistant, system, user

    @sgl.function
    def sgl_output(s, system_prompt, question, candidate_answer, ground_truth):
        """https://huggingface.co/blog/paresh2806/sglang-efficient-llm-workflows"""
        s += system(system_prompt)
        s += user(f"Given this question: `{question}`\n" + f"The correct answer is: `{ground_truth}`\n")
        s += assistant("I understand.")
        s += user("Is this the candidate answer correct, incorrect, or incomplete? " + f"`{candidate_answer}`")
        s += assistant(
            "The candidate answer is "
            + sgl.gen("complete", choices=["correct", "incorrect", "incomplete"], max_tokens=2)
            + "."
        )
        s += user("Please provide your analysis first on 3 dimensions sequentially: Context, Analysis, Justification.")
        # Each step gets its own variable. The competition version wrote all three to
        # "analysis", so only the justification was kept.
        s += assistant(
            "\n-Context:" + sgl.gen("context", stop=".")
            + "\n-Analysis:" + sgl.gen("analysis", stop=".")
            + "\n-Justification:" + sgl.gen("justification", stop=".\n")
        )
        s += user("Based on the above, what is your final judgement? ")
        s += assistant(
            "Based on that, the candidate answer is "
            + sgl.gen("judgement", choices=["correct", "incorrect", "incomplete"], max_tokens=2)
            + ".\n Therefore, the score of the candidate answer is "
            + sgl.gen("score", choices=["0", "1"], max_tokens=2)
            + "."
        )
        s += user("Please output your entire response as a valid JSON object in the required format")
        s += assistant(sgl.gen("output", json_schema=json.dumps(AnswerSchema.model_json_schema()), max_tokens=1024))
        return s

    _PROGRAM = sgl_output
    return _PROGRAM


def connect(host: Optional[str] = None, port: Optional[int] = None):
    import sglang as sgl

    host = host or os.getenv("LLM_HOST", "localhost")
    port = port or int(os.getenv("LLM_PORT", 30000))
    backend = sgl.RuntimeEndpoint(f"http://{host}:{port}")
    sgl.set_default_backend(backend)
    try:
        sgl.flush_cache(backend)
    except Exception as e:  # cache flush is best-effort
        print(f"Warning: could not flush SGLang cache on http://{host}:{port}: {e}")
    return backend


def run_batch(system_prompt, questions, candidate_answers, ground_truths, temperature: Optional[float] = None):
    kwargs = {"progress_bar": True}
    if temperature is not None:
        kwargs["temperature"] = temperature
    states = _judge_program().run_batch(
        [
            {"system_prompt": system_prompt, "question": q, "candidate_answer": c, "ground_truth": g}
            for q, c, g in zip(questions, candidate_answers, ground_truths)
        ],
        **kwargs,
    )
    outputs = []
    for state in states:
        try:
            outputs.append(state["output"].strip())
        except Exception:
            outputs.append("")
    return outputs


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


    PROMPT="""Question: `{question_text}`
Ground Truth Answer: `{ground_truth_answer}`
Candidate Answer: `{candidate_answer}`"""


    def __init__(
        self,
        batch_size: int = 32,
        max_new_tokens: int = 100,
        temperature: Optional[float] = None,
        host: Optional[str] = None,
        port: Optional[int] = None,
        batch_fn: Optional[Callable] = None,
        **kwargs,
    ):
        """``temperature=None`` keeps SGLang's default, which is what the competition runs used.
        ``batch_fn`` replaces the SGLang call (used by tests)."""
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.parser = ResponseParser()
        if batch_fn is None:
            connect(host, port)
            batch_fn = run_batch
        self.batch_fn = batch_fn

    def __call__(self, predictions, targets, inputs, ids, topics=None, *args, **kwargs):
        scores = []
        for i in range(0, len(predictions), self.batch_size):
            sl = slice(i, i + self.batch_size)
            pred_batch, target_batch, input_batch, id_batch = predictions[sl], targets[sl], inputs[sl], ids[sl]
            topic_batch = topics[sl] if topics is not None else None
            batch_results = self.get_answer_batch(input_batch, pred_batch, target_batch, topics=topic_batch)
            for a, p, t, inp, idx in zip(batch_results, pred_batch, target_batch, input_batch, id_batch):
                scores.append({
                    "questionID": idx, "question": inp, "target": t, "prediction": p,
                    "score": int(a.get("score", 0)),
                    "context": a.get("context", ""),
                    "analysis": a.get("analysis", ""),
                    "justification": a.get("justification", ""),
                })
        avg = [s["score"] for s in scores]
        return {"detail": scores, "llm-acc": sum(avg) / len(avg) if avg else 0.0}

    def get_answer_batch(self, questions, answers, ground_truths, topics: Optional[List] = None):
        """Math answers that the math grader confirms are scored 1 without calling the LLM."""
        results = [{} for _ in questions]
        indexes = list(range(len(questions)))
        if topics is not None:
            keep = []
            for i in indexes:
                if str(topics[i]).lower() in ("math", "algebra"):
                    validated = validate_math_answer(ground_truths[i], answers[i])
                    results[i]["analysis"] = (
                        f"Extracted GT: {validated['extracted_gt']}\nExtracted Pred: {validated['extracted_pred']}"
                    )
                    if validated["is_correct"]:
                        results[i].update({"context": "Correct math answer", "score": 1})
                        continue
                keep.append(i)
            indexes = keep

        if indexes:
            responses = self.batch_fn(
                self.JUDGE_SYSTEM_PROMPT,
                [questions[i] for i in indexes],
                [answers[i] for i in indexes],
                [ground_truths[i] for i in indexes],
                temperature=self.temperature,
            )
        else:
            responses = []

        for idx, response in zip(indexes, responses):
            try:
                result = self.parser.parse_json(response)[0]
                result["score"] = min(1, max(0, int(result.get("score", 0))))
                result.setdefault("context", "Error")
                result.setdefault("analysis", "Error")
                result.setdefault("justification", "Error")
                if "analysis" in results[idx]:
                    result["analysis"] = results[idx]["analysis"] + "\n" + result["analysis"]
                results[idx].update(result)
            except Exception as e:
                results[idx].update({"score": 0, "analysis": str(e), "context": f"Parsing error. LLM Output: {response}"})
        return results
