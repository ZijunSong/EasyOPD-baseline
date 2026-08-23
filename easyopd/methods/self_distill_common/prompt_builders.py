"""Student and teacher prompt builders for opsd_suite methods."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Optional

from easyopd.methods.self_distill_common.types import SampleRecord

STUDENT_MATH_TEMPLATE = (
    "Solve the following math problem. Show your reasoning and put the final answer in \\boxed{{}}.\n\n"
    "Problem:\n{problem}"
)

OPSD_TEACHER_TEMPLATE = (
    "You are a teacher with access to the reference solution. "
    "Score the student's on-policy continuation.\n\n"
    "Problem:\n{problem}\n\n"
    "Reference Solution:\n{reference_solution}\n\n"
    "Student continuation follows."
)

CONTEXT_TEACHER_TEMPLATE = (
    "You are a teacher with access to contextual experience.\n\n"
    "Problem:\n{problem}\n\n"
    "Context Card:\n{context_card}\n\n"
    "Student continuation follows."
)

PROBLEM_SPACE_TEACHER_TEMPLATE = (
    "You are a teacher with access to problem-solving structure.\n\n"
    "Problem:\n{problem}\n\n"
    "Problem-Space Card:\n{problem_space_card}\n\n"
    "Student continuation follows."
)

SKILL_TEACHER_TEMPLATE = (
    "You are a teacher with access to an abstract skill card.\n\n"
    "Problem:\n{problem}\n\n"
    "Skill Card:\n{skill_card}\n\n"
    "Student continuation follows."
)

PLAN_PROMPT_TEMPLATE = (
    "Create a step-by-step plan to solve this math problem. "
    "Do NOT provide the final numerical answer.\n\n"
    "Problem:\n{problem}"
)

PLAN_TEACHER_TEMPLATE = (
    "You are a teacher with access to a plan harness.\n\n"
    "Problem:\n{problem}\n\n"
    "Plan:\n{plan}\n\n"
    "Student continuation follows."
)

PSEUDO_SOLUTION_TEACHER_TEMPLATE = (
    "You are a teacher with access to a pseudo-solution from self-consistency.\n\n"
    "Problem:\n{problem}\n\n"
    "Pseudo Solution:\n{pseudo_solution}\n\n"
    "Student continuation follows."
)


def build_student_prompt(sample: SampleRecord | dict[str, Any]) -> str:
    """Build privileged-information-free student prompt."""
    problem = sample["problem"] if isinstance(sample, dict) else sample.problem
    return STUDENT_MATH_TEMPLATE.format(problem=problem)


def build_teacher_context(
    sample: SampleRecord | dict[str, Any],
    method: str,
    rollout: Optional[str] = None,
    method_state: Optional[dict[str, Any]] = None,
) -> str:
    """Build teacher-side privileged context for the given method."""
    method_state = method_state or {}
    if isinstance(sample, dict):
        problem = sample["problem"]
        reference_solution = sample.get("reference_solution", "")
        context_card = sample.get("context_card")
        problem_space_card = sample.get("problem_space_card")
        skill_card = sample.get("skill_card")
    else:
        problem = sample.problem
        reference_solution = sample.reference_solution
        context_card = sample.context_card
        problem_space_card = sample.problem_space_card
        skill_card = sample.skill_card

    if method == "opsd":
        return OPSD_TEACHER_TEMPLATE.format(
            problem=problem, reference_solution=reference_solution
        )
    if method == "opcd":
        card = context_card or method_state.get("context_card", "")
        return CONTEXT_TEACHER_TEMPLATE.format(problem=problem, context_card=card)
    if method == "ps_opsd":
        card = problem_space_card or method_state.get("problem_space_card", "")
        return PROBLEM_SPACE_TEACHER_TEMPLATE.format(
            problem=problem, problem_space_card=card
        )
    if method in ("skald", "skill_sd"):
        card = method_state.get("skill_card") or skill_card or ""
        return SKILL_TEACHER_TEMPLATE.format(problem=problem, skill_card=card)
    if method == "ophsd":
        plan = method_state.get("plan", "")
        return PLAN_TEACHER_TEMPLATE.format(problem=problem, plan=plan)
    if method == "u_opsd":
        pseudo = method_state.get("pseudo_solution", "")
        return PSEUDO_SOLUTION_TEACHER_TEMPLATE.format(
            problem=problem, pseudo_solution=pseudo
        )
    if method in ("sds", "sr_opsd", "sdpo"):
        return OPSD_TEACHER_TEMPLATE.format(
            problem=problem, reference_solution=reference_solution
        )
    raise ValueError(f"Unknown method for teacher context: {method}")


def build_student_messages(sample: SampleRecord | dict[str, Any]) -> list[dict[str, str]]:
    """Build chat messages for student."""
    return [{"role": "user", "content": build_student_prompt(sample)}]


def build_teacher_messages(
    sample: SampleRecord | dict[str, Any],
    method: str,
    method_state: Optional[dict[str, Any]] = None,
) -> list[dict[str, str]]:
    """Build chat messages for teacher."""
    ctx = build_teacher_context(sample, method, method_state=method_state)
    return [{"role": "user", "content": ctx}]
