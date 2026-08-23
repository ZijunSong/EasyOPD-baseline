"""U-OPSD core. arXiv:2608.06296."""

from __future__ import annotations

import torch
from typing import Optional, Tuple

from easyopd.methods.self_distill_common.distill_losses import forward_kl
from easyopd.methods.self_distill_common.rollout_groups import (
    select_pseudo_solution,
    select_target_rollout,
    should_distill_u_opsd,
)


def compute_u_opsd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    loss, metrics = forward_kl(student_log_probs, teacher_log_probs, response_mask, loss_agg_mode)
    metrics["u_opsd/accepted_rate"] = 1.0
    return loss, metrics


def prepare_u_opsd_state(
    rollouts: list[str],
    reference_answer: str,
    confidence_threshold: float = 0.5,
) -> tuple[Optional[dict], bool]:
    if not should_distill_u_opsd(rollouts, reference_answer, confidence_threshold):
        return None, False
    pseudo, ok = select_pseudo_solution(rollouts, reference_answer, confidence_threshold)
    if not ok or pseudo is None:
        return None, False
    target = select_target_rollout(rollouts, reference_answer, pseudo)
    return {"pseudo_solution": pseudo, "target_rollout": target}, True
