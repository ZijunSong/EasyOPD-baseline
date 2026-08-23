"""Registry tests for 10 OPSD suite methods."""

import pytest

SUITE_METHODS = [
    "opsd", "opcd", "sdpo", "skill_sd", "ophsd",
    "ps_opsd", "u_opsd", "sds", "sr_opsd", "skald",
]

BASELINE_METHODS = ["top_16"]
ALL_METHODS = BASELINE_METHODS + SUITE_METHODS


@pytest.fixture(autouse=True)
def ensure_methods_loaded():
    from easyopd.registry import ensure_discovered
    ensure_discovered()


def test_all_suite_methods_registered():
    from easyopd import EasyOPD
    registered = set(EasyOPD.list_methods())
    for m in ALL_METHODS:
        assert m in registered, f"Method {m} not in registry"


def test_top_16_alias():
    from easyopd.registry import resolve_method_name
    assert resolve_method_name("top-16") == "top_16"


def test_suite_method_count():
    from easyopd import EasyOPD
    registered = set(EasyOPD.list_methods())
    assert all(m in registered for m in SUITE_METHODS)
