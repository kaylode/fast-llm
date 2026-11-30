"""Map a computed value onto a multiple-choice option.

The Python math tool prints values ("Jane's mean score is: 93.0"), but most math
questions are multiple choice and the gold answers name the option ("B. 93"). This
module finds the option whose value equals a number in the tool's output. It is
deterministic (no extra model call) and conservative: if zero or several options
match, it returns None and the caller falls back to normal generation.
"""

from __future__ import annotations

import math
import re
from typing import Optional

# "A. text" / "B) text" on its own line, optionally indented (e.g. "\tA. 92").
_OPTION_RE = re.compile(r"(?m)^[ \t]*([A-J])[.)][ \t]+(.+?)[ \t]*$")
_NUMBER_RE = re.compile(r"(?<![\w.])[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)?(?:\.\d+)?(?:[eE][-+]?\d+)?(?![\w.])")
_FRACTION_RE = re.compile(r"(?<![\w.])([-+]?\d+)\s*/\s*(\d+)(?![\w.])")


def parse_options(question: str) -> dict[str, str]:
    """Options as {letter: text}, only if they form a run starting at A (A, B, C...)."""
    found: dict[str, str] = {}
    for letter, text in _OPTION_RE.findall(question):
        found.setdefault(letter, text.strip())
    letters = sorted(found)
    expected = [chr(ord("A") + i) for i in range(len(letters))]
    if len(letters) < 2 or letters != expected:
        return {}
    return found


def numbers_in(text: str) -> list[float]:
    values = []
    for m in _FRACTION_RE.finditer(text):
        den = float(m.group(2))
        if den:
            values.append(float(m.group(1)) / den)
    for m in _NUMBER_RE.finditer(text):
        s = m.group(0).replace(",", "")
        if s in ("", "+", "-", "."):
            continue
        try:
            values.append(float(s))
        except ValueError:
            continue
    return [v for v in values if math.isfinite(v)]


def _latex_value(text: str) -> Optional[float]:
    """Numeric value of a LaTeX option such as \\frac{\\sqrt{3}}{3}, via math-verify."""
    if "\\" not in text and "$" not in text:
        return None
    try:
        from math_verify import parse

        for expr in parse(text if "$" in text else f"${text}$"):
            try:
                value = float(expr.evalf())
                if math.isfinite(value):
                    return value
            except Exception:
                continue
    except Exception:
        return None
    return None


def option_values(text: str) -> list[float]:
    latex = _latex_value(text)
    return [latex] if latex is not None else numbers_in(text)


def _close(a: float, b: float, rel: float = 1e-3, abs_: float = 1e-6) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=abs_)


def match_choice(question: str, computed: str) -> Optional[str]:
    """Return "<letter>. <option text>" if exactly one option's value appears in ``computed``."""
    options = parse_options(question)
    if not options or computed is None:
        return None
    produced = numbers_in(str(computed))
    if not produced:
        return None
    matches = []
    for letter, text in options.items():
        values = option_values(text)
        # A single-valued option must equal a printed number. Multi-number options
        # (e.g. sequences "5, 20, 35") are too ambiguous to match on numbers alone.
        if len(values) == 1 and any(_close(values[0], p) for p in produced):
            matches.append(letter)
    if len(matches) != 1:
        return None
    letter = matches[0]
    return f"{letter}. {options[letter]}"
