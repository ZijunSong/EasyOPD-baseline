"""Training entrypoint tests for the 10 OPSD-suite methods."""

from __future__ import annotations

from pathlib import Path

import pytest

SUITE_METHODS = [
    "opsd", "opcd", "sdpo", "skill_sd", "ophsd",
    "ps_opsd", "u_opsd", "sds", "sr_opsd", "skald",
]

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def ensure_methods_loaded():
    from easyopd.registry import ensure_discovered

    ensure_discovered()


def test_all_suite_methods_expose_train():
    from easyopd import EasyOPD

    for name in SUITE_METHODS:
        cls = EasyOPD.get_method(name)
        assert callable(getattr(cls, "train", None)), f"{name} missing train()"


@pytest.mark.parametrize("method", SUITE_METHODS)
def test_suite_train_dry_run_builds_main_ppo(method, tmp_path):
    from easyopd import EasyOPD

    cfg = PROJECT_ROOT / "easyopd" / "config" / "opsd_suite" / f"{method}.yaml"
    instance = EasyOPD.from_hparams(
        method,
        config_path=str(cfg),
        auto_resolve_data=False,
        **{
            "model": {"name_or_path": "Qwen/Qwen3-4B-Instruct-2507"},
            "suite": {"seed": 42},
            "logging": {"output_root": str(tmp_path)},
        },
    )
    manifest = instance.train(dry_run=True, output_dir=str(tmp_path))
    assert manifest["method"] == method
    assert manifest["dry_run"] is True
    cmd = [str(x) for x in manifest["command"]]
    joined = " ".join(cmd)
    assert "-m" in cmd
    assert "verl.trainer.main_ppo" in cmd
    assert f"actor_rollout_ref.actor.opsd_suite.method={method}" in joined
    assert "+easyopd.method.name=" + method in joined
    assert "algorithm.adv_estimator=grpo" in joined
    assert Path(manifest["train_parquet"]).exists()
    assert "actor/opsd_suite" not in joined  # command uses actor_rollout_ref path


def test_hook_dispatcher_compute_loss_all_suite_methods():
    import torch
    from easyopd.hook_dispatch import HookDispatcher

    student = torch.randn(2, 8, requires_grad=True)
    teacher = torch.randn(2, 8)
    mask = torch.ones(2, 8)
    for method in SUITE_METHODS:
        dispatcher = HookDispatcher.from_config(
            {"opsd_suite": {"method": method, "tilt": 1.0, "anchor_alpha": 1.0, "alpha": 0.5}},
            auto_resolve_data=False,
        )
        assert dispatcher.enabled and dispatcher.hooks.has_loss, method
        loss, metrics = dispatcher.compute_loss(
            student_logits=student,
            teacher_logits=teacher,
            mask=mask,
            reference_log_probs=teacher,
            canonical_log_probs=teacher,
        )
        assert loss is not None and torch.isfinite(loss), method
        loss.backward(retain_graph=True)
        student.grad.zero_()
    from easyopd.hook_dispatch import HookDispatcher

    dispatcher = HookDispatcher.from_config(
        {"opsd_suite": {"method": "opsd", "distill_coef": 1.0}},
        auto_resolve_data=False,
    )
    assert dispatcher.enabled
    assert dispatcher.method_name == "opsd"
    assert dispatcher.hooks.has_loss


def test_original_sdpo_config_does_not_hijack_suite_trainer():
    from easyopd.opsd_suite.trainer import is_opsd_suite_launch

    original = {"method": {"name": "sdpo"}, "training": {"policy_loss": {"loss_mode": "sdpo"}}}
    assert is_opsd_suite_launch("sdpo", original) is False
    suite = {"suite": {"seed": 42}, "method": {"name": "sdpo", "privileged_signal": "peer_feedback"}}
    assert is_opsd_suite_launch("sdpo", suite) is True


def test_original_sdpo_train_still_requires_suite_config():
    from easyopd import EasyOPD

    instance = EasyOPD.from_hparams("sdpo", auto_resolve_data=False)
    with pytest.raises(NotImplementedError, match="without an OPSD-suite config"):
        instance.train(dry_run=True)
