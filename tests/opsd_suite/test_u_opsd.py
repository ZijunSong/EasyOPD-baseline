"""U-OPSD tests."""

from easyopd.methods.u_opsd.core import prepare_u_opsd_state


def test_no_consensus_skip():
    rollouts = ["answer 1", "answer 2", "answer 3"]
    state, ok = prepare_u_opsd_state(rollouts, "5", confidence_threshold=0.9)
    assert not ok


def test_consensus_accept():
    rollouts = ["\\boxed{5}", "result 5", "x=5"]
    state, ok = prepare_u_opsd_state(rollouts, "5", confidence_threshold=0.5)
    assert ok
    assert state is not None
