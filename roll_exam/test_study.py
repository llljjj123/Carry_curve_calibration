"""Check cash boundaries and the units of signal-close exposure."""

import pandas as pd

from roll_exam import study


def test_holding_period_reassigns_only_the_next_roll_overnight():
    """Every overnight move belongs to one spell, with final mark at close."""
    dates = pd.date_range("2026-07-01", periods=9)
    roll_dates = [dates[0], dates[6]]
    rolls = pd.DataFrame({"roll_date": roll_dates, "size_group": [study.GROUPS[-1]] * 2})
    daily = pd.DataFrame([
        {
            "strategy": name, "execution_date": day, "overnight_pnl_rmb": {0: 7, 6: 11}.get(i, 0) if actual else 0,
            "intraday_pnl_rmb": 0, "cost_rmb": 0, "net_pnl_rmb": 20 if actual else 0,
        }
        for name in (*study.POLICIES, "entry_locked")
        for actual in [name != "entry_locked"]
        for i, day in enumerate(dates)
    ])
    windows = study.windows(rolls, daily).query('strategy == "hedged"')
    holding = windows.query('horizon == "Roll holding period"')
    totals = holding.groupby("roll_date").net_difference_postfill_rmb.sum()
    assert totals.tolist() == [124, 49] and holding.net_difference_postfill_rmb.sum() == 9 * 20 - 7
    first_five = windows.query('horizon == "First 5 executions" and roll_date == @roll_dates[0]')
    assert first_five.net_difference_postfill_rmb.sum() == 93 and not first_five.ends_at_roll_open.any()
    boundary = holding.loc[holding.ends_at_roll_open].iloc[0]
    assert boundary.execution_date == dates[5] and boundary.cash_mark_date == dates[6]
    assert holding.loc[holding.right_censored, "roll_date"].unique().tolist() == [roll_dates[1]]


def test_gross_overlay_and_near_shock_units():
    """A ten-point near decline applies to the signed near holding alone."""
    r = study.exposure({"N": 200, "F": -110}, {
        "near_contract": "N", "far_contract": "F", "near_signal_close": 5000,
        "far_signal_close": 4800, "near_loading_years": .04, "far_loading_years": .08,
    })
    assert r["near_overlay_lots"] == 100 and r["far_overlay_lots"] == -110
    assert r["gross_notional_multiple"] == 3.056
    assert r["near_down_10_rmb"] == -400000 and r["near_down_10_vs_naked_rmb"] == -200000
    assert r["common_plus_1pp_rmb"] == 4480
