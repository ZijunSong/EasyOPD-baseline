"""SKALD: skill card privileged self-distillation. arXiv:2608.09826."""

from easyopd.opsd_suite.train_entry import opsd_suite_train
from easyopd.registry import register_method


@register_method("skald")
class SKALDMethod:
    name = "skald"
    description = "Distill abstract skills into weights via tilted OPSD"
    paper_url = "https://arxiv.org/abs/2608.09826"
    train = classmethod(opsd_suite_train)
