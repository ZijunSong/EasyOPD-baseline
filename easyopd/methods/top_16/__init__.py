"""Top-16 baseline: no training, base checkpoint evaluated with 16 samples per problem."""

from easyopd.methods.top_16.core import get_eval_config, is_eval_only
from easyopd.registry import register_method


@register_method("top_16", loss_mode_aliases=("top-16",))
class Top16Baseline:
    """Eval-only baseline: Qwen3-4B-Instruct-2507 avg@16 (no OPSD training)."""

    name = "top_16"
    description = "Untrained base model baseline with 16 samples per problem (avg@16)"
    paper_url = "https://arxiv.org/abs/2601.18734"
    eval_only = True
