"""OPHSD: On-Policy Harness Self-Distillation. arXiv:2605.08741."""

from easyopd.opsd_suite.train_entry import opsd_suite_train
from easyopd.registry import register_method


@register_method("ophsd")
class OPHSDMethod:
    name = "ophsd"
    description = "Plan-Solve harness self-distillation for reasoning"
    paper_url = "https://arxiv.org/abs/2605.08741"
    train = classmethod(opsd_suite_train)
