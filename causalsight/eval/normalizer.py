"""Deterministic Closed-Form Answer Normalizer (Zero LLM Grading)."""

from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple, Union

from causalsight.schemas import AnswerType

WORD_NUMBERS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def normalize_answer(
    raw_text: str,
    answer_type: AnswerType,
    allowed_values: Optional[List[str]] = None,
) -> Tuple[Optional[Union[bool, int, str]], bool]:
    """Deterministically parse model text into a canonical typed value.

    Supports strict JSON `{"answer": ...}`, fenced JSON blocks, `Answer: <val>`,
    boolean literals (`true/false/yes/no`), integer digits, and number words.
    """
    if raw_text is None:
        return None, False
    cleaned = raw_text.strip()
    if not cleaned:
        return None, False

    # 1. Try direct JSON or fenced JSON block
    candidate_val = None
    json_match = re.search(r"\{.*?\}", cleaned, flags=re.DOTALL)
    if json_match:
        try:
            obj = json.loads(json_match.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                candidate_val = obj["answer"]
        except json.JSONDecodeError:
            pass

    if candidate_val is not None:
        parsed, ok = _coerce_value(candidate_val, answer_type, allowed_values)
        if ok:
            return parsed, True

    # 2. Check explicit Answer: prefix if present, else full string
    ans_line = re.search(r"(?:final\s+answer|answer)\s*[:=]\s*([^\n\r.;]+)", cleaned, flags=re.IGNORECASE)
    probe = ans_line.group(1).strip() if ans_line else cleaned
    return _coerce_value(probe, answer_type, allowed_values)


def _coerce_value(
    val: object,
    answer_type: AnswerType,
    allowed_values: Optional[List[str]],
) -> Tuple[Optional[Union[bool, int, str]], bool]:
    if answer_type == AnswerType.BOOLEAN:
        if isinstance(val, bool):
            return val, True
        s = str(val).strip().lower()
        # Check unambiguous boolean tokens
        if re.fullmatch(r"(true|yes|connected)", s):
            return True, True
        if re.fullmatch(r"(false|no|disconnected)", s):
            return False, True
        tokens = re.findall(r"\b(true|false|yes|no)\b", s)
        if tokens:
            last = tokens[-1]
            return last in ("true", "yes"), True
        return None, False

    if answer_type == AnswerType.INTEGER:
        if isinstance(val, bool):
            return None, False
        if isinstance(val, int):
            return val, True
        s = str(val).strip().lower()
        if re.fullmatch(r"-?\d+", s):
            return int(s), True
        ints = re.findall(r"\b(\d+)\b", s)
        if ints:
            return int(ints[-1]), True
        for w, num in WORD_NUMBERS.items():
            if re.search(rf"\b{w}\b", s):
                return num, True
        return None, False

    # ENTITY_ID
    s = str(val).strip()
    if allowed_values:
        low_map = {a.lower(): a for a in allowed_values}
        if s.lower() in low_map:
            return low_map[s.lower()], True
        for a in allowed_values:
            if re.search(rf"\b{re.escape(a)}\b", s, flags=re.IGNORECASE):
                return a, True
        return None, False
    return (s, True) if s else (None, False)
