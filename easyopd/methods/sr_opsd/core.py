"""SR-OPSD Rényi projection. arXiv:2608.09745."""

from __future__ import annotations

import torch
from typing import Tuple

from easyopd.methods.self_distill_common.distill_losses import renyi_projection_loss


def compute_sr_opsd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    reference_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    lambda_mix: float = 0.5,
    renorm_order: float = 1.0,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    return renyi_projection_loss(
        student_log_probs,
        teacher_log_probs,
        reference_log_probs,
        response_mask,
        lambda_mix,
        renorm_order,
        loss_agg_mode,
    )
