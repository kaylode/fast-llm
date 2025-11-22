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

    # Try unit normalization for numerical answers with units
    gt_normalized = _normalize_units(gt_answer)
    pred_normalized = _normalize_units(predicted_answer)
    
    if gt_normalized != gt_answer or pred_normalized != predicted_answer:
        # If units were removed, try comparison
        try:
            if float(gt_normalized) == float(pred_normalized):
                return True
        except (ValueError, TypeError):
            pass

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

def _clean_latex_formatting(text):
    """Clean LaTeX formatting from extracted text"""
    if not text:
        return text
    
    # Remove common LaTeX commands
    text = re.sub(r'\\text\{([^}]*)\}', r'\1', text)  # \text{miles} -> miles
    text = re.sub(r'\\mathrm\{([^}]*)\}', r'\1', text)  # \mathrm{...} -> ...
    text = re.sub(r'\\(?!sqrt|frac)[a-zA-Z]+\{([^}]*)\}', r'\1', text)  # Other \command{...} -> ... but preserve \sqrt, \frac
    text = re.sub(r'\\\\', ' ', text)  # \\ -> space
    text = re.sub(r'\\(?![a-zA-Z])', '', text)  # Remove backslashes not followed by letters
    text = re.sub(r'\s+', ' ', text)  # Normalize whitespace
    text = text.strip()
    
    return text

def _normalize_units(text):
    """Remove common units from numerical answers for comparison"""
    if not text:
        return text
    
    # Common units to remove
    units = [
        'parts', 'part', 'units', 'unit', 'items', 'item',
        'miles', 'mile', 'km', 'kilometers', 'meters', 'm',
        'hours', 'hour', 'minutes', 'minute', 'seconds', 'second',
        'degrees', 'degree', '°', 'radians', 'radian',
        'dollars', 'dollar', '$', 'cents', 'cent',
        'percent', '%', 'percentage'
    ]
    
    # Try to match number followed by unit
    for unit in units:
        # Match patterns like "110 parts", "110.0 parts", etc.
        pattern = rf'^(\d+(?:\.\d+)?)\s+{re.escape(unit)}s?$'
        match = re.match(pattern, text.strip(), re.IGNORECASE)
        if match:
            return match.group(1)
    
    return text

def extract_answer(
    string: str, extract_from_boxed: bool = True, relaxed=False
):
    """Extract Answer String from \\boxed expression or based on regex
    If relaxed=True: try both methods, boxed first.
    If relaxed=False: use only one method based on extract_from_boxed flag.
    """
    if relaxed:
        result = search_boxed(string) or search_multiple_regex(string)
    elif extract_from_boxed:
        result = search_boxed(string)
    else:
        result = search_multiple_regex(string)
    
    # Clean LaTeX formatting from the result
    _result = None
    while _result != result:
        _result = result
        result = _clean_latex_formatting(result)
        result = search_multiple_regex(result)

    return result if result is not None else string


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
    return string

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