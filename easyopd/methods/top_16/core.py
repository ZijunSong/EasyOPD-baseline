"""Top-16 eval baseline: untrained base model, avg@16 / pass@16."""

from __future__ import annotations

from typing import Any


def get_eval_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return eval settings for top-16 baseline (OPSD paper avg@16 protocol)."""
    cfg = config or {}
    eval_cfg = cfg.get("eval", {})
    return {
        "samples_per_problem": eval_cfg.get("samples_per_problem", 16),
        "temperature": eval_cfg.get("temperature", 0.7),
        "top_p": eval_cfg.get("top_p", 0.95),
        "max_new_tokens": eval_cfg.get("max_new_tokens", 4096),
        "metric": "avg@16",
    }


def is_eval_only() -> bool:
    return True
