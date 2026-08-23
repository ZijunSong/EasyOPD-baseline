"""Shared types for OPSD suite self-distillation methods."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class PrivilegedSignal:
    """Teacher-only privileged information."""

    kind: str
    text: Optional[str]
    source: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RolloutGroupStats:
    """Statistics from a group of on-policy rollouts."""

    answers: list[str]
    correctness: list[bool]
    pass_rate: float
    majority_answer: Optional[str]
    confidence: float
    rollouts: list[str] = field(default_factory=list)


@dataclass
class DistillBatch:
    """Batch tensors for distillation loss computation."""

    student_logprobs: Any
    teacher_logprobs: Any
    reference_logprobs: Optional[Any] = None
    token_mask: Any = None
    sample_weight: Optional[Any] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class SampleRecord:
    """Unified data schema for opsd_suite training."""

    id: str
    problem: str
    reference_solution: str
    reference_answer: str
    context_card: Optional[str] = None
    problem_space_card: Optional[str] = None
    skill_card: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)
