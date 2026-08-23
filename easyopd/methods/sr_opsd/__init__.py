"""SR-OPSD: Self-Referenced OPSD. arXiv:2608.09745."""

from easyopd.registry import register_method


@register_method("sr_opsd")
class SROPSDMethod:
    name = "sr_opsd"
    description = "Self-referenced on-policy self-distillation with Rényi projection"
    paper_url = "https://arxiv.org/abs/2608.09745"
