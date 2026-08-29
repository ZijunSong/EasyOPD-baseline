"""Shared baseline definitions for opsd_suite."""

from __future__ import annotations

from pathlib import Path

DEFAULT_SCREEN_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
SMOKE_MODEL = "Qwen/Qwen3-0.6B-Base"
DEFAULT_SEEDS = (42, 43, 44)

# Unified screen / paper-run defaults (not smoke). Aligned across methods.
SCREEN_TRAIN_STEPS = 500
SCREEN_TRAIN_BATCH_SIZE = 64
SCREEN_LR = 5.0e-7
SCREEN_TEMPERATURE = 0.7
SCREEN_TOP_P = 0.95
SCREEN_MAX_NEW_TOKENS = 4096
SCREEN_GROUP_SIZE = 8
SCREEN_MAX_MODEL_LEN = 8192
SCREEN_EVAL_SAMPLES = 8
TOP16_EVAL_SAMPLES = 16


def model_slug(model_name: str) -> str:
    """Filesystem-safe id for a HF repo id or local checkpoint path."""
    name = model_name.rstrip("/")
    path = Path(name)
    if path.is_absolute() or name.startswith("."):
        parts = [p for p in path.parts if p not in ("/", ".")]
        name = "__".join(parts[-2:]) if len(parts) >= 2 else path.name
    return name.replace("/", "__")


def resolve_model_path(model_name: str) -> str:
    """Prefer an existing local directory, else keep the HF id / given path."""
    direct = Path(model_name)
    if direct.exists():
        return str(direct.resolve())
    local = Path("/data/szj/models") / model_name
    if local.exists():
        return str(local.resolve())
    return model_name


def suite_run_dir(
    method: str,
    seed: int,
    model_name: str,
    root: str | Path = "outputs/opsd_suite",
) -> Path:
    return Path(root) / method / model_slug(model_name) / f"seed{seed}"


def eval_samples_for_method(method: str) -> int:
    if method == "top_16":
        return TOP16_EVAL_SAMPLES
    return SCREEN_EVAL_SAMPLES

# Eval-only baselines (no distillation training)
EVAL_ONLY_BASELINES = ["top_16"]

# Core OPSD method comparison set
SUITE_METHODS = [
    "opsd", "opcd", "sdpo", "skill_sd", "ophsd",
    "ps_opsd", "u_opsd", "sds", "sr_opsd", "skald",
]

# Baselines shown in aggregate table (before trained methods)
BASELINE_METHODS = ["top_16"]

ALL_METHODS = BASELINE_METHODS + SUITE_METHODS
