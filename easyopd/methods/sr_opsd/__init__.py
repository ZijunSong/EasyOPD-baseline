"""SR-OPSD: Self-Referenced OPSD. arXiv:2608.09745."""

from easyopd.opsd_suite.train_entry import opsd_suite_train
from easyopd.registry import register_method


@register_method("sr_opsd")
class SROPSDMethod:
    name = "sr_opsd"
    description = "Self-referenced on-policy self-distillation with Rényi projection"
    paper_url = "https://arxiv.org/abs/2608.09745"
    train = classmethod(opsd_suite_train)
