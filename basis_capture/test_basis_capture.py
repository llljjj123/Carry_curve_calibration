"""Regression coverage for the signal/fill boundary and expiry reconciliation."""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from basis_capture import study


def example(entry_near=100., entry_far=95., settlement=110.):
    signal, entry, expiry = [date(2024, 6, day) for day in (19, 20, 21)]
    contracts = ("IM2406", "IM2409", "IM2412")
    expiries = (expiry, date(2024, 9, 20), date(2024, 12, 20))
    listings = {}
    for day, opens, closes in (
        (signal, [99., 97., 94.], [101., 99., 95.]),
        (entry, [entry_near, 98., entry_far], [102., 100., 97.]),
        (expiry, [106., 103., 98.], [107., 104., 99.]),
    ):
        listings[day] = pd.DataFrame({"open": opens, "close": closes, "low": 80., "high": 120.}, index=contracts)
    spot = pd.DataFrame({"open": [103., 104., 108.], "close": [104., 106., 111.]}, index=[signal, entry, expiry])
    params = study.OUParams(2., .07, .35, .02)

    def fit(day):
        assert day < expiry
        return params, .08, .001, 100, 0.

    return study.run_trade(
        signal, [entry, expiry], contracts, expiries, study.MODES[1], spot, listings,
        fit, lambda first, last: (last - first).days / 244, .014, .2, settlement,
    )


def test_entry_open_locks_benchmark_after_precommitted_orders():
    first, orders, intervals, _ = example()
    shifted, shifted_orders, _, _ = example(entry_near=103., entry_far=96.)
    for key in ("target_hedge", "target_far", "static_trade_far", "sizing_carry", "sizing_benchmark_short"):
        assert orders[0][key] == shifted_orders[0][key]
    assert first["benchmark_short"] == pytest.approx(100 / 95)
    assert shifted["benchmark_short"] == pytest.approx(103 / 96)
    assert first["far_carry"] != shifted["far_carry"]
    assert orders[0]["synthetic_fill_mark"] == pytest.approx(95.)
    assert abs(orders[0]["postfill_spot_mismatch"]) > 0.
    assert orders[1]["sizing_carry"] == first["far_carry"]
    assert orders[1]["sizing_benchmark_short"] == first["benchmark_short"]
    assert orders[1]["target_far"] != shifted_orders[1]["target_far"]
    assert [row["period"] for row in intervals] == ["open_to_close", "close_to_open", "open_to_close"]
    assert intervals[1]["held_far"] == orders[0]["target_far"]
    assert intervals[2]["held_far"] == orders[1]["target_far"]


def test_settlement_only_changes_common_leg_and_execution_fees_reconcile():
    official, orders, intervals, _ = example()
    proxy, _, _, _ = example(settlement=None)
    assert np.isnan(proxy["dynamic_gross"])
    assert official["dynamic_gross"] - proxy["dynamic_gross_marked"] == pytest.approx(3 * study.MULTIPLIER)
    assert official["dynamic_terminal_error"] == pytest.approx(proxy["dynamic_terminal_error"])
    assert official["static_terminal_error"] == pytest.approx(proxy["static_terminal_error"])
    assert official["dynamic_cost"] == pytest.approx(sum(row["dynamic_cost"] for row in orders))
    assert official["static_cost"] == pytest.approx(sum(row["static_cost"] for row in orders))
    assert intervals[-1]["dynamic_cumulative_net_marked"] == pytest.approx(official["dynamic_net"])
    assert orders[-1]["target_hedge"] == orders[-1]["target_far"] == 0.


def test_frozen_carry_formula_and_replication():
    result = study.formula_checks(.014)
    assert result["frozen_equal_notional_gross_yuan"] > 0
    assert result["frozen_static_max_error_yuan"] < 1e-8


def test_order_matches_spot_and_cancels_shared_carry_at_signal():
    prices, tau = np.array([103., 100.]), np.array([.21, .43])
    quantities, loadings, benchmark = study.target(106., prices, tau, 3., .08, 1.02, .014)
    signed_notionals = quantities * prices
    assert signed_notionals.sum() == pytest.approx(-benchmark)
    assert loadings @ signed_notionals == pytest.approx(0.)
