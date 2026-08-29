"""U-OPSD: unsupervised self-consistency PI. arXiv:2608.06296."""

from easyopd.opsd_suite.train_entry import opsd_suite_train
from easyopd.registry import register_method


@register_method("u_opsd")
class UOPSDMethod:
    name = "u_opsd"
    description = "On-Policy Self-Distillation without supervision"
    paper_url = "https://arxiv.org/abs/2608.06296"
    train = classmethod(opsd_suite_train)
