"""Teacher policy utilities."""

from __future__ import annotations

from typing import Any, Optional


def frozen_initial_teacher_mode() -> str:
    """Default teacher mode for unified suite."""
    return "frozen_initial"


def compute_teacher_advantage(
    teacher_logprob: float,
    student_logprob: float,
) -> float:
    """SKALD teacher-advantage gate signal."""
    return teacher_logprob - student_logprob


def should_distill_skald(
    teacher_advantage: float,
    threshold: float = 0.0,
) -> bool:
    """Gate distillation when skill-conditioned teacher has positive advantage."""
    return teacher_advantage > threshold


def anneal_tilt(
    initial_tilt: float,
    final_tilt: float,
    step: int,
    total_steps: int,
) -> float:
    """Anneal tilt parameter for SKALD."""
    if total_steps <= 0:
        return final_tilt
    progress = min(1.0, step / total_steps)
    return initial_tilt + (final_tilt - initial_tilt) * progress


def alignment_score(prediction: str, reference: str) -> float:
    """Token-level alignment proxy for SDS anchor weight."""
    from easyopd.methods.self_distill_common.verifier import normalize_answer
    pred = normalize_answer(prediction)
    ref = normalize_answer(reference)
    if not pred or not ref:
        return 0.0
    if pred == ref:
        return 1.0
    # Partial overlap
    common = sum(1 for a, b in zip(pred, ref) if a == b)
    return common / max(len(ref), 1)
