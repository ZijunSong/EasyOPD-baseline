"""Teacher context tests per method."""

from easyopd.methods.self_distill_common.prompt_builders import build_teacher_context


SAMPLE = {
    "problem": "Solve 2x=4",
    "reference_solution": "x=2",
    "reference_answer": "2",
    "context_card": "use algebra",
    "problem_space_card": '{"goal":"solve"}',
    "skill_card": "substitution skill",
}


def test_opsd_teacher_has_solution():
    ctx = build_teacher_context(SAMPLE, "opsd")
    assert "x=2" in ctx
    assert "Solve 2x=4" in ctx


def test_opcd_teacher_has_context():
    ctx = build_teacher_context(SAMPLE, "opcd")
    assert "use algebra" in ctx


def test_skald_teacher_has_skill():
    ctx = build_teacher_context(SAMPLE, "skald")
    assert "substitution skill" in ctx


def test_ps_opsd_teacher_has_structure():
    ctx = build_teacher_context(SAMPLE, "ps_opsd")
    assert "goal" in ctx
