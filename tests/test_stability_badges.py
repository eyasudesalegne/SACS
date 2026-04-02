from __future__ import annotations

from brain_sim.science.stability import sign_consistency_badge


def test_badge_logic_pass_warn_fail():
    # PASS: 5/5 match expected sign
    b = sign_consistency_badge([1, 2, 3, 4, 5], expected_sign=+1)
    assert b["status"] == "PASS"

    # WARN: 3/5 match expected sign
    b = sign_consistency_badge([1, 1, 1, -1, -1], expected_sign=+1)
    assert b["status"] in {"WARN", "FAIL"}

    # FAIL: 0/5 match expected sign
    b = sign_consistency_badge([-1, -2, -3, -4, -5], expected_sign=+1)
    assert b["status"] == "FAIL"
