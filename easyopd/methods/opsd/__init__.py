"""OPSD: Self-Distilled Reasoner. arXiv:2601.18734."""

from easyopd.methods.opsd.core import compute_opsd_loss, build_opsd_teacher_context
from easyopd.opsd_suite.train_entry import opsd_suite_train
from easyopd.registry import register_method


@register_method("opsd")
class OPSDMethod:
    name = "opsd"
    description = "Self-Distilled Reasoner: On-Policy Self-Distillation"
    paper_url = "https://arxiv.org/abs/2601.18734"
    code_url = "https://github.com/siyan-zhao/OPSD"
    train = classmethod(opsd_suite_train)
