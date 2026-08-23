"""SR-OPSD limiting case tests."""

import torch

from easyopd.methods.sr_opsd.core import compute_sr_opsd_loss


def test_lambda_one_teacher_only():
    B, T = 2, 4
    s = torch.randn(B, T)
    t = torch.randn(B, T)
    r = torch.randn(B, T)
    m = torch.ones(B, T)
    loss, _ = compute_sr_opsd_loss(s, t, r, m, lambda_mix=1.0)
    assert not torch.isnan(loss)


def test_lambda_zero_reference():
    B, T = 2, 4
    s = torch.randn(B, T)
    t = torch.randn(B, T)
    r = torch.randn(B, T)
    m = torch.ones(B, T)
    loss, _ = compute_sr_opsd_loss(s, t, r, m, lambda_mix=0.0)
    assert not torch.isnan(loss)
