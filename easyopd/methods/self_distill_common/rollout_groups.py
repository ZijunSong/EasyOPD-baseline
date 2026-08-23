"""Rollout group statistics and selection for opsd_suite."""

from __future__ import annotations

from collections import Counter
from typing import Optional

from easyopd.methods.self_distill_common.types import RolloutGroupStats
from easyopd.methods.self_distill_common.verifier import normalize_answer, verify_answer


def compute_group_stats(
    rollouts: list[str],
    reference_answer: str,
) -> RolloutGroupStats:
    """Compute pass rate and majority answer from rollout group."""
    answers = []
    correctness = []
    for r in rollouts:
        ans = normalize_answer(r)
        answers.append(ans)
        correctness.append(verify_answer(r, reference_answer))

    pass_rate = sum(correctness) / max(len(correctness), 1)
    norm_answers = [normalize_answer(a) for a in answers]
    if norm_answers:
        counts = Counter(norm_answers)
        majority, count = counts.most_common(1)[0]
        confidence = count / len(norm_answers)
    else:
        majority, confidence = None, 0.0

    return RolloutGroupStats(
        answers=answers,
        correctness=correctness,
        pass_rate=pass_rate,
        majority_answer=majority,
        confidence=confidence,
        rollouts=rollouts,
    )


def select_pseudo_solution(
    rollouts: list[str],
    reference_answer: str,
    confidence_threshold: float = 0.5,
) -> tuple[Optional[str], bool]:
    """U-OPSD pseudo privileged signal selection. arXiv:2608.06296."""
    stats = compute_group_stats(rollouts, reference_answer)
    if stats.confidence < confidence_threshold:
        return None, False
    if not stats.majority_answer:
        return None, False

    # Select shortest rollout matching majority answer
    candidates = [
        r for r in rollouts
        if normalize_answer(r) == stats.majority_answer
    ]
    if not candidates:
        return None, False
    pseudo = min(candidates, key=len)
    return pseudo, True


def select_target_rollout(
    rollouts: list[str],
    reference_answer: str,
    pseudo_solution: str,
) -> Optional[str]:
    """Select longest incorrect rollout as student target trajectory."""
    incorrect = [r for r in rollouts if not verify_answer(r, reference_answer)]
    if not incorrect:
        return pseudo_solution
    return max(incorrect, key=len)


def should_distill_u_opsd(
    rollouts: list[str],
    reference_answer: str,
    confidence_threshold: float = 0.5,
) -> bool:
    """Gate distillation for U-OPSD based on self-consistency."""
    stats = compute_group_stats(rollouts, reference_answer)
    return stats.confidence >= confidence_threshold and stats.majority_answer is not None
