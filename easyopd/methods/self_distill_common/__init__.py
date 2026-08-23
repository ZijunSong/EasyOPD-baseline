"""Shared self-distillation utilities for OPSD suite."""

from easyopd.methods.self_distill_common.distill_losses import compute_distill_loss
from easyopd.methods.self_distill_common.prompt_builders import (
    build_student_messages,
    build_student_prompt,
    build_teacher_context,
    build_teacher_messages,
)
from easyopd.methods.self_distill_common.rollout_groups import (
    compute_group_stats,
    select_pseudo_solution,
    select_target_rollout,
    should_distill_u_opsd,
)
from easyopd.methods.self_distill_common.types import (
    DistillBatch,
    PrivilegedSignal,
    RolloutGroupStats,
    SampleRecord,
)
from easyopd.methods.self_distill_common.verifier import (
    extract_final_answer,
    normalize_answer,
    verify_answer,
)

__all__ = [
    "compute_distill_loss",
    "build_student_prompt",
    "build_teacher_context",
    "build_student_messages",
    "build_teacher_messages",
    "compute_group_stats",
    "select_pseudo_solution",
    "select_target_rollout",
    "should_distill_u_opsd",
    "DistillBatch",
    "PrivilegedSignal",
    "RolloutGroupStats",
    "SampleRecord",
    "extract_final_answer",
    "normalize_answer",
    "verify_answer",
]
