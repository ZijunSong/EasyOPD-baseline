"""Student prompt must not contain privileged information."""

from easyopd.methods.self_distill_common.prompt_builders import build_student_prompt


def test_student_prompt_no_pi():
    sample = {
        "problem": "Find x if 2x=4",
        "reference_solution": "x=2 secret",
        "reference_answer": "2",
        "context_card": "strategy card",
        "skill_card": "skill card",
    }
    prompt = build_student_prompt(sample)
    assert "secret" not in prompt
    assert "strategy card" not in prompt
    assert "skill card" not in prompt
    assert "2x=4" in prompt
