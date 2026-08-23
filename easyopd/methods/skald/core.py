"""SKALD skill internalization. arXiv:2608.09826."""

from __future__ import annotations

import torch
from typing import Tuple

from easyopd.methods.self_distill_common.distill_losses import tilted_distillation_loss
from easyopd.methods.self_distill_common.teacher import (
    anneal_tilt,
    compute_teacher_advantage,
    should_distill_skald,
)


def compute_skald_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    tilt: float = 1.0,
    gate: bool = True,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    if not gate:
        zero = torch.tensor(0.0, device=student_log_probs.device, requires_grad=True)
        return zero, {"skald/gate_rate": 0.0, "loss/distill": 0.0}
    loss, metrics = tilted_distillation_loss(
        student_log_probs, teacher_log_probs, response_mask, tilt, loss_agg_mode
    )
    metrics["skald/gate_rate"] = 1.0
    return loss, metrics


def skald_gate(
    teacher_logprob_mean: float,
    student_logprob_mean: float,
    threshold: float = 0.0,
) -> tuple[bool, float]:
    adv = compute_teacher_advantage(teacher_logprob_mean, student_logprob_mean)
    return should_distill_skald(adv, threshold), adv
