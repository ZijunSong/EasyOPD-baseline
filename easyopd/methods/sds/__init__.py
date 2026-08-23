"""SDS: Adaptive Supervised Anchoring. arXiv:2608.07935."""

from easyopd.registry import register_method


@register_method("sds")
class SDSMethod:
    name = "sds"
    description = "Adaptive supervised anchoring for on-policy self-distillation"
    paper_url = "https://arxiv.org/abs/2608.07935"
