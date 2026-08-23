"""Skill-SD specific tests."""

from easyopd.methods.skill_sd.core import compute_skill_importance, summarize_trajectory_skill


def test_importance_non_negative():
    w = compute_skill_importance(1.5, 1.0)
    assert w >= 0


def test_trajectory_skill_no_answer():
    skill = summarize_trajectory_skill("problem", ["rollout1", "rollout2"])
    assert "rollout" in skill.lower() or "trajectory" in skill.lower()
