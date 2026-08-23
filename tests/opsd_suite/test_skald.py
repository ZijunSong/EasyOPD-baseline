"""SKALD tests."""

import torch

from easyopd.methods.skald.core import compute_skald_loss, skald_gate


def test_gate_blocks_distill():
    B, T = 2, 4
    s = torch.randn(B, T, requires_grad=True)
    t = torch.randn(B, T)
    m = torch.ones(B, T)
    loss, metrics = compute_skald_loss(s, t, m, gate=False)
    assert metrics["skald/gate_rate"] == 0.0


def test_teacher_advantage_gate():
    ok, adv = skald_gate(2.0, 1.0)
    assert ok
    assert adv > 0
