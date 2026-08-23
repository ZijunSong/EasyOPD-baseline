"""Skill-SD core. arXiv:2604.10674."""

from __future__ import annotations

import torch
from typing import Any, Tuple

from easyopd.methods.self_distill_common.distill_losses import importance_weighted_reverse_kl
from easyopd.methods.self_distill_common.pi import build_trajectory_skill_prompt
from easyopd.methods.self_distill_common.teacher import alignment_score


def compute_skill_importance(
    teacher_logprob_mean: float,
    student_logprob_mean: float,
    skill_usefulness: float = 1.0,
) -> float:
    """Importance ratio for Skill-SD weighted reverse-KL."""
    advantage = teacher_logprob_mean - student_logprob_mean
    return max(0.0, advantage) * skill_usefulness


def compute_skill_sd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    importance_weight: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    return importance_weighted_reverse_kl(
        student_log_probs, teacher_log_probs, response_mask, importance_weight, loss_agg_mode
    )


def summarize_trajectory_skill(problem: str, rollouts: list[str]) -> str:
    """Heuristic trajectory skill summarizer."""
    return (
        "Trajectory-derived skill:\n"
        "- Verify substitutions and domain constraints before solving.\n"
        "- Check denominator restrictions after algebraic manipulation.\n"
        f"Evidence from {len(rollouts)} on-policy rollouts."
    )
