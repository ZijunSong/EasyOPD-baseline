"""OPSD core algorithm. arXiv:2601.18734."""

from __future__ import annotations

import torch
from typing import Any, Optional, Tuple

from easyopd.methods.self_distill_common.distill_losses import forward_kl
from easyopd.methods.self_distill_common.prompt_builders import (
    build_student_prompt,
    build_teacher_context,
)


def compute_opsd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """Token-level OPSD distillation: KL(student || privileged teacher)."""
    return forward_kl(student_log_probs, teacher_log_probs, response_mask, loss_agg_mode)


def build_opsd_teacher_context(sample: dict[str, Any]) -> str:
    return build_teacher_context(sample, "opsd")
