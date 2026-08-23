"""Privileged signal extraction helpers."""

from __future__ import annotations

import json
from typing import Any, Optional


CONTEXT_CARD_PROMPT = (
    "Extract transferable math reasoning strategies from this problem and solution. "
    "Do NOT include the final numerical answer.\n\n"
    "Problem: {problem}\n\nSolution: {reference_solution}"
)

PROBLEM_SPACE_PROMPT = (
    "Extract problem-solving structure as JSON with fields: initial_state, goal, "
    "constraints, selected_transition_path. Do NOT include final answer.\n\n"
    "Problem: {problem}\n\nSolution: {reference_solution}"
)

SKILL_CARD_PROMPT = (
    "Extract an abstract skill card describing transferable reasoning procedure. "
    "Do NOT include the final answer or instance-specific numerical result.\n\n"
    "Problem: {problem}\n\nSolution: {reference_solution}"
)

SKILL_FROM_TRAJECTORIES_PROMPT = (
    "Summarize useful strategies from these rollouts. Do NOT include final answers.\n\n"
    "Problem: {problem}\n\nRollouts:\n{rollouts}"
)


def serialize_problem_space_card(data: dict[str, Any]) -> str:
    """Serialize problem-space structure to text."""
    return json.dumps(data, ensure_ascii=False, indent=2)


def build_context_card_prompt(problem: str, reference_solution: str) -> str:
    return CONTEXT_CARD_PROMPT.format(problem=problem, reference_solution=reference_solution)


def build_problem_space_prompt(problem: str, reference_solution: str) -> str:
    return PROBLEM_SPACE_PROMPT.format(problem=problem, reference_solution=reference_solution)


def build_skill_card_prompt(problem: str, reference_solution: str) -> str:
    return SKILL_CARD_PROMPT.format(problem=problem, reference_solution=reference_solution)


def build_trajectory_skill_prompt(problem: str, rollouts: list[str]) -> str:
    joined = "\n---\n".join(rollouts)
    return SKILL_FROM_TRAJECTORIES_PROMPT.format(problem=problem, rollouts=joined)


def heuristic_context_card(problem: str, reference_solution: str) -> str:
    """Fallback heuristic extractor when no LLM available."""
    return (
        "Useful strategy: identify key constraints, set up equations systematically, "
        "verify domain constraints before accepting roots. "
        f"Problem type hint from: {problem[:200]}"
    )


def heuristic_problem_space_card(problem: str) -> str:
    return serialize_problem_space_card({
        "initial_state": problem[:300],
        "goal": "solve for the unknown",
        "constraints": ["mathematical validity", "domain restrictions"],
        "selected_transition_path": ["parse problem", "derive equations", "solve", "verify"],
    })


def heuristic_skill_card(problem: str) -> str:
    return (
        "Skill: When expressions show symmetry or polynomial structure, "
        "introduce substitutions to reduce degree. Always verify constraints.\n"
        f"Pattern context: {problem[:150]}"
    )
