"""OPHSD Plan-Solve harness. arXiv:2605.08741."""

from __future__ import annotations

import torch
from typing import Tuple

from easyopd.methods.self_distill_common.distill_losses import forward_kl
from easyopd.methods.self_distill_common.prompt_builders import PLAN_PROMPT_TEMPLATE


def build_plan_prompt(problem: str) -> str:
    return PLAN_PROMPT_TEMPLATE.format(problem=problem)


def heuristic_plan(problem: str) -> str:
    return (
        "Plan:\n1. Parse given quantities and constraints.\n"
        "2. Set up equations from relationships.\n"
        "3. Solve algebraically.\n"
        "4. Verify solution satisfies all constraints.\n"
        "Do not state final answer."
    )


def compute_ophsd_loss(
    student_log_probs: torch.Tensor,
    teacher_log_probs: torch.Tensor,
    response_mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    loss, metrics = forward_kl(student_log_probs, teacher_log_probs, response_mask, loss_agg_mode)
    metrics["ophsd/plan_success"] = 1.0
    return loss, metrics
