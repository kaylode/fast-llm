"""Rule-based topic routing: no model call.

The pipelines only have three genuinely different prompts: math (step-by-step, \\boxed{},
optional Python tool), Chinese (Chinese system prompt) and everything else (geography,
history and general questions share a concise-answer prompt that differs at most by a
persona line). So routing reduces to three decisions, each cheap to make from the text:

- ``chinese``: the question is written in Chinese (CJK characters);
- ``math``: mathematical notation, an equation or arithmetic, a calculation keyword, or
  multiple-choice options that are all numbers or formulas;
- ``general``: everything else.

Model-based routing (``ROUTING_MODE="llm"``) spent a full generation pass on this and
misrouted 56/125 geography and 47/125 Chinese questions on the 500-question sample.
"""

from __future__ import annotations

import re

from fastllm.tools.answer_format import option_values, parse_options

ROUTES = ("math", "chinese", "general")

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
# LaTeX that is mathematical (not chemistry formulas like ${\mathrm{SO}}_2$ or currency).
_LATEX_MATH = re.compile(r"\\(?:frac|sqrt|cdot|times|div|pi|leq?|geq?|neq|infty|sum|int|log|ln|sin|cos|tan|binom|pmod)\b"
                         r"|\$[^$\n]*\d[^$\n]*[=+*/^<>][^$\n]*\$")
# 3 + 4, 2(x - 1), 3x, x^2, x², 5 × 6. Not years such as 1500s / '60s.
_ARITHMETIC = re.compile(r"\d\s*[-+*/×÷^]\s*\(?\s*[\d.(xyzn]|\(\s*\d+\s*[-+*/]|\b\d+\s*[xyzn]\b(?!')|\b[xyzn]\s*(?:\^|²|³)"
                         r"|\b\d+[a-z]\s*[-+]\s*\d+\b")  # 2m+7
_HTML_TAG = re.compile(r"</?[a-zA-Z]+[^>]*>")
_EQUATION = re.compile(r"(?<![<>=!])=(?!=)|[<>≤≥]\s*[-−]?\d")
_NUMBER = re.compile(r"(?<![\w.])[-−]?\d+(?:[.,]\d+)*%?")
# Enough on its own.
_STRONG_WORDS = re.compile(
    r"\b(solve|simplify|evaluate|factor(?:ise|ize)?|equations?|expressions?|polynomials?|"
    r"quadratic|derivative|integral|logarithm|abelian|homomorphism|isomorphi\w*|roots? of unity|"
    r"divisible|remainder|probability|square root|cube root|exponent|slope|intercept|\d+ over \d+|"
    r"what is the value|find the value|how many (?:more|less|fewer|times)|best buy|at (?:that|this|the same) rate)\b",
    re.IGNORECASE)
# Abstract algebra (MMLU style): structure words together with algebraic properties.
_ALGEBRA_STRUCTURE = re.compile(
    r"\b(?:group|ring|field|subgroup|matri(?:x|ces)|vector space)s?\b.*?"
    r"\b(?:order|elements?|identity|inverse|cyclic|commutative|abelian|subgroup|ring|field|isomorph\w*|"
    r"homomorphism|determinant|eigen\w*|invertible|multiplicative|additive|generat\w+)\b",
    re.IGNORECASE | re.DOTALL)
_STATEMENT_PAIR = re.compile(r"Statement 1 \|.*Statement 2 \|", re.DOTALL)
# Year ranges such as 2002-2009 or 1939–45 are not subtraction.
_YEAR_RANGE = re.compile(r"\b(?:1[0-9]|20)\d{2}\s*[-–]\s*(?:(?:1[0-9]|20)\d{2}|\d{2})\b")

# Only with numbers in the question (history and geography use these words too).
_QUANTITY_WORDS = re.compile(
    r"\b(how (?:many|much|far|long|fast|old)|total|difference|average|mean|median|sum|product|quotient|percent(?:age)?|"
    r"ratio|proportion|perimeter|area|volume|radius|diameter|circumference|round(?:ed)? to|fraction|decimal|"
    r"integer|times as|per (?:hour|day|week|minute)|each (?:hour|day|week)|cost|price|earn(?:ed|s)?|spend|spent)\b",
    re.IGNORECASE)


def _numeric_options(question: str) -> bool:
    """Every option is a number or formula (e.g. "A. 92", "B. \\frac{1}{3}", "C. 4.9 miles")."""
    options = parse_options(question)
    if not options:
        return False
    for text in options.values():
        words = re.findall(r"[A-Za-z]{3,}", re.sub(r"\\[a-zA-Z]+", "", text))
        if not option_values(text) or len(words) > 2:
            return False
    return True


def route_question(question: str) -> str:
    text = question or ""
    if len(_CJK.findall(text)) >= 2:
        return "chinese"
    stem = re.split(r"\n\s*(?:Choose from list below|[A-J][.)]\s)", text, maxsplit=1)[0]
    plain = _YEAR_RANGE.sub(" ", _HTML_TAG.sub("", stem))  # NO<sub>3</sub> is not an inequality
    if (_LATEX_MATH.search(plain) or _ARITHMETIC.search(plain) or _EQUATION.search(plain)
            or _STRONG_WORDS.search(plain) or _numeric_options(text)):
        return "math"
    if _ALGEBRA_STRUCTURE.search(plain) and (_STATEMENT_PAIR.search(plain) or re.search(r"\d|\b[GHRF]\b", plain)):
        return "math"
    if _STATEMENT_PAIR.search(plain) and re.search(r"\b(?:group|ring|field|polynomial|function|integer)s?\b", plain, re.I):
        return "math"
    numbers = [n for n in _NUMBER.findall(plain) if not re.fullmatch(r"1[0-9]{3}|20[0-9]{2}", n.lstrip("-−"))]  # not years
    if len(numbers) >= 2 and _QUANTITY_WORDS.search(plain):
        return "math"  # word problem: several quantities and a quantity question
    return "general"


def route_by_rules(questions: list[dict]) -> list[dict]:
    """Copies of ``questions`` with ``topic`` set by the rules (``topic_source='rules'``)."""
    return [{**q, "topic": route_question(q.get("question", "")), "topic_source": "rules"} for q in questions]
