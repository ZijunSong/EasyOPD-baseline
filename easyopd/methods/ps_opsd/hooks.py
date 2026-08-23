"""PS-OPSD hooks."""

from __future__ import annotations

from typing import Any

import torch

from easyopd.hooks import Config, Metrics


class PSOPSDLossHook:
    def compute_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor,
        config: Config,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Metrics]:
        from easyopd.methods.ps_opsd.core import compute_ps_opsd_loss
        loss_agg = config.get("loss_agg_mode", "token-mean") if isinstance(config, dict) else "token-mean"
        return compute_ps_opsd_loss(student_logits, teacher_logits, mask, loss_agg)
