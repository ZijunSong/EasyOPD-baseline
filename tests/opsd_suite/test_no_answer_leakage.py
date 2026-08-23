"""Answer leakage filter tests."""

from easyopd.opsd_suite.pi_filters import has_answer_leakage, filter_card


def test_detects_boxed_answer():
    assert has_answer_leakage("The answer is \\boxed{42}", "42")


def test_clean_skill_passes():
    card, ok = filter_card(
        "Use substitution when expressions are symmetric.",
        "7",
        "long solution without seven",
    )
    assert ok
    assert card


def test_leaked_skill_rejected():
    card, ok = filter_card("final answer is 7", "7")
    assert not ok
    assert card == ""
