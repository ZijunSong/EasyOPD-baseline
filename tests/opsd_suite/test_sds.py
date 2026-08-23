"""SDS tests."""

import torch

from easyopd.methods.sds.core import compute_sds_loss


def test_sds_anchor_weight():
    B, T = 2, 4
    s = torch.randn(B, T)
    t = torch.randn(B, T)
    c = torch.randn(B, T)
    m = torch.ones(B, T)
    loss, metrics = compute_sds_loss(s, t, c, m, "wrong", "correct ref", anchor_alpha=1.0)
    assert "sds/anchor_weight" in metrics
    assert not torch.isnan(loss)
