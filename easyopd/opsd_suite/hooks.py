"""Unified LossHook for the 10 OPSD-suite methods.

Original EasyOPD hooks for ``opcd`` / ``sdpo`` expect different teacher
tensors (full-vocab / EMA-reprompt). The suite trainer always distills
per-token log-probs against the frozen-initial ref, so all 10 methods
share this adapter around ``compute_distill_loss``.
"""

from __future__ import annotations

from typing import Any

import torch

from easyopd.hooks import Config, Metrics, MethodHooks
from easyopd.methods.self_distill_common.distill_losses import compute_distill_loss


class OPSDSuiteLossHook:
    def __init__(self, method: str):
        self.method = method

    def compute_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        mask: torch.Tensor,
        config: Config,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, Metrics]:
        cfg = dict(config) if isinstance(config, dict) else {}
        ref = kwargs.get("reference_log_probs")
        if ref is None:
            ref = kwargs.get("canonical_log_probs", teacher_logits)
        if self.method in ("sr_opsd", "sds") and ref is None:
            ref = teacher_logits
        return compute_distill_loss(
            self.method,
            student_logits,
            teacher_logits,
            mask,
            reference_logprobs=ref,
            sample_weight=kwargs.get("importance_weight"),
            config=cfg,
        )

    def compute_loss_with_context(self, context) -> tuple[torch.Tensor, Metrics]:
        kwargs = context.to_kwargs()
        return self.compute_loss(**kwargs)


def build_opsd_suite_hooks(method_name: str) -> MethodHooks:
    return MethodHooks(loss_hook=OPSDSuiteLossHook(method_name))
