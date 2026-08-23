"""SDS hooks."""

from __future__ import annotations

from typing import Any

import torch

from easyopd.hooks import Config, Metrics


class SDSLossHook:
    def compute_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor,
        config: Config,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Metrics]:
        from easyopd.methods.sds.core import compute_sds_loss
        canonical = kwargs.get("canonical_log_probs", teacher_logits)
        rollout_text = kwargs.get("rollout_text", "")
        ref_sol = kwargs.get("reference_solution", "")
        alpha = config.get("anchor_alpha", 1.0) if isinstance(config, dict) else 1.0
        loss_agg = config.get("loss_agg_mode", "token-mean") if isinstance(config, dict) else "token-mean"
        return compute_sds_loss(
            student_logits, teacher_logits, canonical, mask, rollout_text, ref_sol, alpha, loss_agg
        )
