"""PS-OPSD core. arXiv:2608.01589."""

from __future__ import annotations

import torch
from typing import Tuple

from easyopd.methods.self_distill_common.distill_losses import forward_kl


def compute_ps_opsd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    return forward_kl(student_log_probs, teacher_log_probs, response_mask, loss_agg_mode)
