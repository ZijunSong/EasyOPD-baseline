"""Top-16 baseline tests."""

from easyopd.methods.top_16.core import get_eval_config, is_eval_only


def test_eval_only():
    assert is_eval_only()


def test_samples_per_problem():
    cfg = get_eval_config({"eval": {"samples_per_problem": 16}})
    assert cfg["samples_per_problem"] == 16
    assert cfg["metric"] == "avg@16"
