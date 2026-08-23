"""SKALD hooks."""

from __future__ import annotations

from typing import Any

import torch

from easyopd.hooks import Config, Metrics


class SKALDLossHook:
    def compute_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor,
        config: Config,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Metrics]:
        from easyopd.methods.skald.core import compute_skald_loss
        tilt = config.get("tilt", 1.0) if isinstance(config, dict) else 1.0
        gate = kwargs.get("gate", True)
        loss_agg = config.get("loss_agg_mode", "token-mean") if isinstance(config, dict) else "token-mean"
        return compute_skald_loss(student_logits, teacher_logits, mask, tilt, gate, loss_agg)
