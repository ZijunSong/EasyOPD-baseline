"""Skill-SD hooks."""

from __future__ import annotations

from typing import Any

import torch

from easyopd.hooks import Config, Metrics


class SkillSDLossHook:
    def compute_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor,
        config: Config,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Metrics]:
        from easyopd.methods.skill_sd.core import compute_skill_sd_loss
        iw = kwargs.get("importance_weight")
        if iw is None:
            iw = torch.ones_like(mask)
        loss_agg = config.get("loss_agg_mode", "token-mean") if isinstance(config, dict) else "token-mean"
        return compute_skill_sd_loss(student_logits, teacher_logits, mask, iw, loss_agg)
