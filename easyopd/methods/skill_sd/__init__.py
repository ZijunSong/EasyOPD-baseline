"""Skill-SD: Skill-Conditioned Self-Distillation. arXiv:2604.10674."""

from easyopd.opsd_suite.train_entry import opsd_suite_train
from easyopd.registry import register_method


@register_method("skill_sd")
class SkillSDMethod:
    name = "skill_sd"
    description = "Skill-SD: trajectory skill internalization via weighted reverse-KL"
    paper_url = "https://arxiv.org/abs/2604.10674"
    train = classmethod(opsd_suite_train)
