"""Distillation loss functions for opsd_suite methods.

Paper references are noted inline at each function.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def aggregate_token_loss(
    per_token_loss: torch.Tensor,
    mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> torch.Tensor:
    """Aggregate per-token loss with masking."""
    if loss_agg_mode == "token-mean":
        return (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)
    if loss_agg_mode == "seq-mean-token-sum":
        seq_losses = (per_token_loss * mask).sum(dim=-1)
        return seq_losses.mean()
    return (per_token_loss * mask).sum() / mask.sum().clamp(min=1.0)


def forward_kl(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """Forward KL: KL(student || teacher). OPSD arXiv:2601.18734."""
    kld = student_logprobs - teacher_logprobs
    loss = aggregate_token_loss(kld, mask, loss_agg_mode)
    metrics = {
        "loss/distill": loss.detach().item(),
        "distill/token_kl": ((kld * mask).sum() / mask.sum().clamp(min=1.0)).detach().item(),
    }
    return loss, metrics


def reverse_kl(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    mask: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """Reverse KL: KL(teacher || student). OPCD arXiv:2602.12275."""
    kld = teacher_logprobs - student_logprobs
    loss = aggregate_token_loss(kld, mask, loss_agg_mode)
    metrics = {
        "loss/distill": loss.detach().item(),
        "distill/token_kl": ((kld * mask).sum() / mask.sum().clamp(min=1.0)).detach().item(),
    }
    return loss, metrics


def importance_weighted_reverse_kl(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    mask: torch.Tensor,
    importance_weight: torch.Tensor,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """Importance-weighted reverse KL. Skill-SD arXiv:2604.10674 Eq. weighted reverse-KL."""
    kld = teacher_logprobs - student_logprobs
    weighted = kld * importance_weight
    loss = aggregate_token_loss(weighted, mask, loss_agg_mode)
    metrics = {
        "loss/distill": loss.detach().item(),
        "skill_sd/importance_weight": importance_weight.mean().detach().item(),
        "distill/token_kl": ((kld * mask).sum() / mask.sum().clamp(min=1.0)).detach().item(),
    }
    return loss, metrics


def generalized_jsd(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    mask: torch.Tensor,
    alpha: float = 0.5,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """Generalized JSD with mixing parameter alpha. SDPO arXiv:2601.20802."""
    # log m = alpha * log pi_teacher + (1-alpha) * log pi_student (in log-space mix)
    m = torch.logsumexp(
        torch.stack([teacher_logprobs + torch.log(torch.tensor(alpha)), student_logprobs + torch.log(torch.tensor(1 - alpha))]),
        dim=0,
    )
    kl_t = teacher_logprobs - m
    kl_s = student_logprobs - m
    jsd = alpha * kl_t + (1 - alpha) * kl_s
    loss = aggregate_token_loss(jsd, mask, loss_agg_mode)
    metrics = {"loss/distill": loss.detach().item()}
    return loss, metrics


def adaptive_supervised_anchor_loss(
    student_logprobs: torch.Tensor,
    canonical_logprobs: torch.Tensor,
    mask: torch.Tensor,
    alignment: float,
    alpha: float = 1.0,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """SDS adaptive anchor. arXiv:2608.07935: L_total = L_distill + alpha * w(align) * L_anchor."""
  # w_anchor increases when alignment is low
    w_anchor = max(0.0, 1.0 - alignment)
    anchor_loss = -canonical_logprobs
    loss = alpha * w_anchor * aggregate_token_loss(anchor_loss, mask, loss_agg_mode)
    metrics = {
        "loss/anchor": loss.detach().item(),
        "sds/alignment": alignment,
        "sds/anchor_weight": w_anchor,
    }
    return loss, metrics


def renyi_projection_loss(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    reference_logprobs: torch.Tensor,
    mask: torch.Tensor,
    lambda_mix: float = 0.5,
    renorm_order: float = 1.0,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """SR-OPSD Rényi-family projection. arXiv:2608.09745.

    Target: log q = lambda * log pi_teacher + (1-lambda) * log pi_ref (normalized).
    Student minimizes KL(student || q) via forward KL on log-probs.
    """
    if renorm_order == 1.0:
        target = lambda_mix * teacher_logprobs + (1 - lambda_mix) * reference_logprobs
    else:
        # Rényi interpolation in probability space then back to log
        pt = torch.exp(teacher_logprobs)
        pr = torch.exp(reference_logprobs)
        q = lambda_mix * pt.pow(renorm_order) + (1 - lambda_mix) * pr.pow(renorm_order)
        target = torch.log(q.clamp(min=1e-20))

    kld = student_logprobs - target
    loss = aggregate_token_loss(kld, mask, loss_agg_mode)
    metrics = {
        "loss/distill": loss.detach().item(),
        "sr_opsd/reference_kl": ((student_logprobs - reference_logprobs) * mask).sum().detach().item()
        / mask.sum().clamp(min=1.0).detach().item(),
    }
    return loss, metrics


def tilted_distillation_loss(
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    mask: torch.Tensor,
    tilt: float = 1.0,
    loss_agg_mode: str = "token-mean",
) -> Tuple[torch.Tensor, dict]:
    """SKALD tilted objective. arXiv:2608.09826 exponentially tilted distillation."""
    tilted_teacher = teacher_logprobs * tilt
    kld = student_logprobs - tilted_teacher
    loss = aggregate_token_loss(kld, mask, loss_agg_mode)
    metrics = {
        "loss/distill": loss.detach().item(),
        "skald/tilt": tilt,
    }
    return loss, metrics


def compute_distill_loss(
    method: str,
    student_logprobs: torch.Tensor,
    teacher_logprobs: torch.Tensor,
    mask: torch.Tensor,
    reference_logprobs: Optional[torch.Tensor] = None,
    sample_weight: Optional[torch.Tensor] = None,
    config: Optional[dict] = None,
) -> Tuple[torch.Tensor, dict]:
    """Unified distillation loss dispatcher."""
    config = config or {}
    loss_agg = config.get("loss_agg_mode", "token-mean")

    if method in ("opsd", "ps_opsd", "ophsd", "u_opsd"):
        loss, metrics = forward_kl(student_logprobs, teacher_logprobs, mask, loss_agg)
    elif method in ("opcd", "skill_sd"):
        iw = sample_weight if sample_weight is not None else torch.ones_like(mask)
        loss, metrics = importance_weighted_reverse_kl(
            student_logprobs, teacher_logprobs, mask, iw, loss_agg
        )
    elif method == "sdpo":
        loss, metrics = generalized_jsd(
            student_logprobs, teacher_logprobs, mask, config.get("alpha", 0.5), loss_agg
        )
    elif method == "sds":
        distill, m1 = forward_kl(student_logprobs, teacher_logprobs, mask, loss_agg)
        if reference_logprobs is not None:
            anchor, m2 = adaptive_supervised_anchor_loss(
                student_logprobs,
                reference_logprobs,
                mask,
                config.get("alignment", 0.5),
                config.get("anchor_alpha", 1.0),
                loss_agg,
            )
            loss = distill + anchor
            metrics = {**m1, **m2, "loss/total": loss.detach().item()}
        else:
            loss, metrics = distill, m1
    elif method == "sr_opsd":
        if reference_logprobs is None:
            raise ValueError("sr_opsd requires reference_logprobs")
        loss, metrics = renyi_projection_loss(
            student_logprobs,
            teacher_logprobs,
            reference_logprobs,
            mask,
            config.get("lambda_mix", 0.5),
            config.get("renorm_order", 1.0),
            loss_agg,
        )
    elif method == "skald":
        loss, metrics = tilted_distillation_loss(
            student_logprobs,
            teacher_logprobs, mask,
            config.get("tilt", 1.0),
            loss_agg,
        )
    else:
        raise ValueError(f"Unknown method: {method}")

    if sample_weight is not None and method not in ("opcd", "skill_sd"):
        loss = loss * sample_weight.mean()
        metrics["distill/sample_weight"] = sample_weight.mean().detach().item()

    metrics["loss/total"] = metrics.get("loss/total", metrics.get("loss/distill", loss.detach().item()))
    return loss, metrics
