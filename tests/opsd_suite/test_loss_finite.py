"""Loss finiteness tests."""

import torch

from easyopd.methods.self_distill_common.distill_losses import compute_distill_loss

METHODS = [
    "opsd", "opcd", "sdpo", "skill_sd", "ophsd",
    "ps_opsd", "u_opsd", "sds", "sr_opsd", "skald",
]


def _tensors():
    B, T = 2, 8
    s = torch.randn(B, T, requires_grad=True)
    t = torch.randn(B, T)
    r = torch.randn(B, T)
    m = torch.ones(B, T)
    return s, t, r, m


def test_all_methods_finite():
    s, t, r, m = _tensors()
    for method in METHODS:
        cfg = {"alignment": 0.5, "anchor_alpha": 1.0, "tilt": 1.0}
        ref = r if method in ("sr_opsd", "sds") else None
        loss, metrics = compute_distill_loss(method, s, t, m, ref, None, cfg)
        assert not torch.isnan(loss), method
        assert not torch.isinf(loss), method
        loss.backward(retain_graph=True)
        s.grad.zero_()
