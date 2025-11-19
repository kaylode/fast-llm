# Copyright (c) 2025, NVIDIA CORPORATION.  All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import re

"""
pip install "latex2sympy2_extended[antlr4_13_2]"
pip install "math-verify[antlr4_13_2]"
"""


from latex2sympy2_extended import NormalizationConfig, normalize_latex
from math_verify import LatexExtractionConfig, StringExtractionConfig, parse, verify



def _additional_normalization(expr):
    # Remove % and \\% from the number
    percentage_pattern = r"^(\d+\.?\d*)(?:\\%|%)$"
    match_gt = re.fullmatch(percentage_pattern, expr)
    if match_gt:
        expr = match_gt.group(1)
    # Remove . corresponding to the end of sentence
    expr = expr.rstrip(".\\")
    return expr


def math_equal(gt_answer, predicted_answer, take_modulo: int | None = None, **kwargs):
    if predicted_answer is None:
        return False

    gt_answer = str(gt_answer)
    predicted_answer = str(predicted_answer)

    # if we are sure that gt is always integer
    if take_modulo is not None:
        gt_answer = int(gt_answer) % take_modulo
        try:
            predicted_answer = int(predicted_answer) % take_modulo
        except Exception:
            predicted_answer = None
        # no need to simpy call in this case
        return predicted_answer == gt_answer

    # Try to compare as MCQ options
    mcq_options = "ABCDEFGHIJ"
    norm_gt_mcq = gt_answer.strip()

    is_mcq = re.fullmatch("|".join(mcq_options), norm_gt_mcq)
    parsed_gt = parse(gt_answer, [StringExtractionConfig(strings=tuple(mcq_options))])
    parsed_pred = parse(predicted_answer, [StringExtractionConfig(strings=tuple(mcq_options))])
    if is_mcq and verify(parsed_gt, parsed_pred):
        return verify(parsed_gt, parsed_pred)

    # Additional normalization step
    gt_answer = _additional_normalization(gt_answer)
    predicted_answer = _additional_normalization(predicted_answer)

    # Try literal comparison
    literal_pattern = r"[a-zA-Z ,]+|[0-9 ]+"
    normalized_gt = normalize_latex(gt_answer, NormalizationConfig)
    normalized_pred = normalize_latex(predicted_answer, NormalizationConfig)
    is_literal = re.fullmatch(literal_pattern, normalized_gt) and re.fullmatch(literal_pattern, normalized_pred)
    is_normalized_equal = normalized_gt.replace(" ", "") == normalized_pred.replace(" ", "")

    if is_literal or is_normalized_equal:
        return is_normalized_equal

    # Fallback to symbolic comparison
    current_gt_answer = gt_answer
    current_predicted_answer = predicted_answer

    # math_verify.parse expects input to be in latex environment, e.g. $...$
    latex_env_search_pattern = r"\$.*\$|\\\(.*\\\)|\\\[.*\\\]|\\boxed\{"
    if not re.search(latex_env_search_pattern, current_gt_answer, re.DOTALL):
        current_gt_answer = f"${current_gt_answer}$"
    if not re.search(latex_env_search_pattern, current_predicted_answer, re.DOTALL):
        current_predicted_answer = f"${current_predicted_answer}$"

    parsed_gt = parse(current_gt_answer, [LatexExtractionConfig()])
    parsed_pred = parse(current_predicted_answer, [LatexExtractionConfig()])

    return verify(parsed_gt, parsed_pred, **kwargs)


def extract_answer(
    string: str, extract_from_boxed: bool = True, relaxed=False
):
    """Extract Answer String from \\boxed expression or based on regex
    If relaxed=True: try both methods, boxed first.
    If relaxed=False: use only one method based on extract_from_boxed flag.
    """
    if relaxed:
        return search_boxed(string) or search_multiple_regex(string)

    if extract_from_boxed:
        return search_boxed(string)
    return search_multiple_regex(string)


def search_regex(string: str, regex: str):
    match = re.findall(regex, string)
    if match:
        return match[-1]
    return None

def search_multiple_regex(string: str):
    """Try multiple regex patterns to extract answers from various formats"""
    # List of regex patterns to try in order
    regex_patterns = [
        r"The final answer is (.+)\.$",  # With period at end
        r"Final Answer: (.+)$",  # Final Answer format
        r"Final Answer: (.+)\.$",  # Final Answer with period
        r"[A-J]\.\s*\$?(.+?)\$?\s*$",  # MCQ format: A. 45 or A. $45$
        r"[A-J]\.\s*(.+)$",  # MCQ format without math symbols
        r"^\$(.+)\$$",  # Pure math format: $45$
        r"^(.+)$"  # Fallback: entire string
    ]
    
    for pattern in regex_patterns:
        match = re.findall(pattern, string.strip())
        if match:
            answer = match[-1].strip()
            # Clean up common math formatting
            answer = re.sub(r'^\$(.+)\$$', r'\1', answer)  # Remove outer $ signs
            answer = answer.strip()
            if answer:
                return answer

def search_boxed(string: str):
    if "\\boxed" not in string:
        return None

    idx = string.rfind("\\boxed")
    if idx < 0:
        idx = string.rfind("\\fbox")
        if idx < 0:
            return None

    i = idx
    right_brace_idx = None
    num_left_braces_open = 0
    while i < len(string):
        if string[i] == "{":
            num_left_braces_open += 1
        if string[i] == "}":
            num_left_braces_open -= 1
            if num_left_braces_open == 0:
                right_brace_idx = i
                break
        i += 1

    if right_brace_idx is None:
        retval = None
    else:
        retval = string[idx : right_brace_idx + 1]

    if retval:
        left = "\\boxed{"
        try:
            assert retval[: len(left)] == left
            assert retval[-1] == "}"
            return retval[len(left) : -1]
        except AssertionError:
            return None

    return None


def validate_math_answer(
    gt_answer: str,
    predicted_answer: str,
    take_modulo: int | None = None,
    **kwargs,
) -> bool:
    """Validate if the predicted answer matches the ground truth answer mathematically."""
    extracted_gt = extract_answer(gt_answer, relaxed=True)
    extracted_pred = extract_answer(predicted_answer, relaxed=True)
        
    return {
        'extracted_gt': extracted_gt,
        'extracted_pred': extracted_pred,
        'is_correct': math_equal(
            extracted_gt,
            extracted_pred,
            take_modulo=take_modulo,
            **kwargs,
        )
    }
        

if __name__ == "__main__":
    # simple test
    # import json
    # answer_json = json.load(open("/home/nhtlong/fast-llm-llamafile/results/benchmark-1611-pre-finale/google-gemma-3-4b-it-CPU-PromptLen12-MaxNewTokens50-GGUF-BatchSize2048-Qf16-NProcess16-Ctx8096-TopicRouting/metrics_output.json", "r"))
    # details = answer_json['detail']

    # for item in details:
    #     gt = item['target']
    #     pred = item['prediction']
    #     validated = validate_math_answer(gt, pred)
    #     print("Question:", item['question'])
    #     print("GT:", gt)
    #     print("Pred:", pred)
    #     print("Extracted GT:", validated['extracted_gt'])
    #     print("Extracted Pred:", validated['extracted_pred'])
    #     print("Is Correct:", validated['is_correct'])
    #     print("Old score:", item.get('score', 'N/A'))
    #     print("-" * 50)
    #     breakpoint()

    # "target": "C. 6.0 miles",
    #         "prediction": "Here's how to solve the problem step-by-step:\n\n1. **Calculate the total hiking time:**\n   * The members hiked for 2.4 hours.\n\n2. **Calculate the distance covered per member:**\n   * They covered 2.5 miles per hour.\n   * Total distance per member = hiking time * miles per hour\n   * Total distance per member = 2.4 hours * 2.5 miles/hour = 6 miles\n\n3. **Since the question asks how far *the members* hiked, we assume it's the total distance covered by the group.**\n   * Total distance = distance per member * number of members.  We are not given the number of members, so we assume the question is asking for the distance covered by one member.\n\nTherefore, the members hiked 6 miles.\n\n\\boxed{6.0}",

    gt = "C. 6.0 miles"
    pred = "Here's how to solve the problem step-by-step:\n\n1. **Calculate the total hiking time:**\n   * The members hiked for 2.4 hours.\n\n2. **Calculate the distance covered per member:**\n   * They covered 2.5 miles per hour.\n   * Total distance per member = hiking time * miles per hour\n   * Total distance per member = 2.4 hours * 2.5 miles/hour = 6 miles\n\n3. **Since the question asks how far *the members* hiked, we assume it's the total distance covered by the group.**\n   * Total distance = distance per member * number of members.  We are not given the number of members, so we assume the question is asking for the distance covered by one member.\n\nTherefore, the members hiked 6 miles.\n\n\\boxed{6.0}"
    extracted_gt = extract_answer(gt, relaxed=True)
    extracted_pred = extract_answer(pred, relaxed=True)
    print("GT Extracted:", extracted_gt)
    print("Pred Extracted:", extracted_pred)
    print("Are they equal?", math_equal(extracted_gt, extracted_pred))
     