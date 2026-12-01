"""Boundary and eligibility checks for the calendar far selector."""

from unittest.mock import patch

import pandas as pd

from roll_exam import quarter_gap as study


def quotes():
    """Use known and distinct August, September, December and March expiries."""
    return pd.DataFrame({
        "expiry": pd.to_datetime(["2026-08-21", "2026-09-18", "2026-12-18", "2027-03-19"]),
        "close": [8207.0, 8127.4, 7900.0, 7700.0],
    }, index=["IM2608", "IM2609", "IM2612", "IM2703"])


def test_threshold_is_strict():
    """Exactly 40 sessions skips; 41 retains the first quarterly contract."""
    for gap, required in ((40, "IM2612"), (41, "IM2609")):
        with patch("carry_hedge_workflow.far_selection.trading_days_between", return_value=gap):
            selected = study.select_far("IM2608", quotes(), [])
        assert selected["selected_far"] == required
        assert selected["selected_quoted"]


def test_missing_selection_does_not_fall_back():
    """An unquoted December requirement cannot use the shorter or later listed leg."""
    selected = study.select_far("IM2608", quotes().drop(index="IM2612"), [])
    assert selected["first_gap_sessions"] == 20
    assert selected["selected_far"] == "IM2612"
    assert not selected["selected_quoted"]
