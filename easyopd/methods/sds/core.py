"""SDS adaptive supervised anchoring. arXiv:2608.07935."""

from __future__ import annotations

import torch
from typing import Tuple

from easyopd.methods.self_distill_common.distill_losses import (
    adaptive_supervised_anchor_loss,
    forward_kl,
)
from easyopd.methods.self_distill_common.teacher import alignment_score


def compute_sds_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    canonical_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    rollout_text: str,
    reference_solution: str,
    anchor_alpha: float = 1.0,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    align = alignment_score(rollout_text, reference_solution)
    distill, m1 = forward_kl(student_log_probs, teacher_log_probs, response_mask, loss_agg_mode)
    anchor, m2 = adaptive_supervised_anchor_loss(
        student_log_probs, canonical_log_probs, response_mask, align, anchor_alpha, loss_agg_mode
    )
    total = distill + anchor
    metrics = {**m1, **m2, "loss/total": total.detach().item(), "sds/alignment": align}
    return total, metrics
