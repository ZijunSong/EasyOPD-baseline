"""SR-OPSD hooks."""

from __future__ import annotations

from typing import Any

import torch

from easyopd.hooks import Config, Metrics


class SROPSDLossHook:
    def compute_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor,
        config: Config,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Metrics]:
        from easyopd.methods.sr_opsd.core import compute_sr_opsd_loss
        ref = kwargs.get("reference_log_probs")
        if ref is None:
            raise ValueError("sr_opsd requires reference_log_probs")
        lam = config.get("lambda_mix", 0.5) if isinstance(config, dict) else 0.5
        order = config.get("renorm_order", 1.0) if isinstance(config, dict) else 1.0
        loss_agg = config.get("loss_agg_mode", "token-mean") if isinstance(config, dict) else "token-mean"
        return compute_sr_opsd_loss(student_logits, teacher_logits, ref, mask, lam, order, loss_agg)
