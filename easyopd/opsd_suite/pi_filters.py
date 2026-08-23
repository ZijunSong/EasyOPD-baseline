"""Answer leakage filters for privileged signals."""

from __future__ import annotations

import re
from typing import Optional

from easyopd.methods.self_distill_common.verifier import normalize_answer


def check_literal_answer(text: str, answer: str) -> bool:
    """Check if answer appears literally in text."""
    if not text or not answer:
        return False
    return normalize_answer(answer) in normalize_answer(text)


def check_boxed_answer(text: str, answer: str) -> bool:
    """Check for boxed answer leakage."""
    boxed = re.findall(r"\\boxed\{([^}]*)\}", text)
    for b in boxed:
        if normalize_answer(b) == normalize_answer(answer):
            return True
    return False


def check_number_occurrence(text: str, answer: str) -> bool:
    """Check normalized number occurrence."""
    ans = normalize_answer(answer)
    if not ans:
        return False
    nums = re.findall(r"-?\d+\.?\d*", text)
    return any(normalize_answer(n) == ans for n in nums)


def check_tail_overlap(text: str, reference_solution: str, n_lines: int = 3) -> bool:
    """Check high overlap with reference solution tail."""
    text_lines = [ln.strip() for ln in text.splitlines() if ln.strip()][-n_lines:]
    ref_lines = [ln.strip() for ln in reference_solution.splitlines() if ln.strip()][-n_lines:]
    if not text_lines or not ref_lines:
        return False
    overlap = sum(1 for t, r in zip(text_lines, ref_lines) if t == r)
    return overlap >= min(n_lines, len(ref_lines))


def has_answer_leakage(
    card_text: str,
    reference_answer: str,
    reference_solution: Optional[str] = None,
) -> bool:
    """Combined leakage check for PI cards."""
    if check_literal_answer(card_text, reference_answer):
        return True
    if check_boxed_answer(card_text, reference_answer):
        return True
    if check_number_occurrence(card_text, reference_answer):
        return True
    if reference_solution and check_tail_overlap(card_text, reference_solution):
        return True
    return False


def filter_card(
    card_text: str,
    reference_answer: str,
    reference_solution: Optional[str] = None,
) -> tuple[str, bool]:
    """Return (card, is_usable). Empty string if leaked."""
    if has_answer_leakage(card_text, reference_answer, reference_solution):
        return "", False
    return card_text, True
