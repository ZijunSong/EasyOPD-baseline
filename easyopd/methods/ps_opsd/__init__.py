"""PS-OPSD: Problem-Space structure PI. arXiv:2608.01589."""

from easyopd.opsd_suite.train_entry import opsd_suite_train
from easyopd.registry import register_method


@register_method("ps_opsd")
class PSOPSDMethod:
    name = "ps_opsd"
    description = "Problem-solving structure privileged self-distillation"
    paper_url = "https://arxiv.org/abs/2608.01589"
    train = classmethod(opsd_suite_train)
