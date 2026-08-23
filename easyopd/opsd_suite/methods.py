"""Shared baseline definitions for opsd_suite."""

from __future__ import annotations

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
