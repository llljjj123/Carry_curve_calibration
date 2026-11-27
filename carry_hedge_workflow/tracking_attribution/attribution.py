"""Cash attribution of actual IM portfolios versus their entry-locked benchmark."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from carry_hedge_workflow.backtest_next_open import MULTIPLIER, OUTPUT as BASELINE, history, market
from carry_hedge_workflow.PnL_optimize.risk_band_backtest import OUTPUT as RISK, STRATEGIES
from im_ou_carry.calendar import trading_days_between
from im_ou_carry.kalman import maturity_loading

OUTPUT = Path(__file__).resolve().parent / "outputs"
PHASES = {"overnight": "old_holdings", "intraday": "new_holdings"}
COMPONENTS = ("spot", "time", "common", "near_residual", "far_residual", "cost")
METHODS = ("all_quotes", "held_out")


def ladder(s0, s1, f0, tau0, tau1, kappa, theta, carry, rate):
    """Anchor at the observed start; update spot then maturity with signal state frozen."""
    q0 = rate - np.log(f0 / s0) / tau0
    h0, h1 = maturity_loading(kappa, tau0), maturity_loading(kappa, tau1)
    spot_mark = f0 * s1 / s0
    time_mark = s1 * np.exp((rate - q0 - (carry - theta) * (h1 - h0)) * tau1)
    return spot_mark, time_mark, h1 * tau1


def projection(end, time_mark, loading):
    """Estimate the descriptive common state move through the origin in log-price space."""
    log_move = np.log(end / time_mark)
    return -float(loading @ log_move / (loading @ loading))


def cross_section(start, end, s0, s1, dates, row, config):
    """Build a synchronized two-mark panel, retaining contracts with positive maturity."""
    panel = start[["price", "expiry"]].join(end[["price"]], how="inner", rsuffix="_end")
    calendar = config["calendar"]
    clock = [
        np.array([trading_days_between(day, expiry, calendar["special_exchange_closures"]) for expiry in panel.expiry])
        / calendar["periods_per_year"]
        for day in dates
    ]
    valid = (clock[0] > 0) & (clock[1] > 0) & np.isfinite(panel.price) & np.isfinite(panel.price_end)
    valid &= (panel.price > 0) & (panel.price_end > 0)
    panel = panel.loc[valid].copy()
    panel["spot_mark"], panel["time_mark"], panel["loading"] = ladder(
        s0, s1, panel.price.to_numpy(), clock[0][valid], clock[1][valid],
        row.kappa, row.theta, row.filtered_carry, config["data"]["risk_free_rate"],
    )
    return panel


def benchmark_moves(audit, phase, holdings):
    """Use the saved entry-locked marks; spot is applied before time."""
    active = audit.loc[audit[holdings].ne(0)]
    start, end, spot0, spot1 = (
        ("signal_synthetic_close", "execution_synthetic_open", "signal_spot_close", "execution_spot_open")
        if phase == "overnight" else
        ("execution_synthetic_open", "execution_synthetic_close", "execution_spot_open", "execution_spot_close")
    )
    scale = active[holdings] * MULTIPLIER
    repriced = active[start] * active[spot1] / active[spot0]
    return ((repriced - active[start]) * scale).sum(), ((active[end] - repriced) * scale).sum()


def phase_bridge(positions, panel, near, far, shift, phase, holdings, benchmark):
    """Apply the price ladder to actual holdings and classify the exact residual by leg."""
    active = positions.loc[positions[holdings].ne(0)].set_index("contract")
    if not set(active.index).issubset({near, far}):
        raise ValueError("Active contract fails the phase's near/far role mapping.")
    marks = panel.loc[active.index]
    source_fields = ("signal_close", "fill_open") if phase == "overnight" else ("fill_open", "execution_close")
    np.testing.assert_allclose(marks[["price", "price_end"]], active[list(source_fields)], rtol=0, atol=1e-10)
    after_common = marks.time_mark * np.exp(-marks.loading * shift)
    scale = active[holdings] * MULTIPLIER
    residual = (marks.price_end - after_common) * scale
    return {
        "spot": ((marks.spot_mark - marks.price) * scale).sum() - benchmark[0],
        "time": ((marks.time_mark - marks.spot_mark) * scale).sum() - benchmark[1],
        "common": ((after_common - marks.time_mark) * scale).sum(),
        "near_residual": residual.get(near, 0.0), "far_residual": residual.get(far, 0.0),
        "cost": 0.0,
    }


def bridge(signals, actual, locked, spot, futures, config):
    """Calculate two timing phases and a separate cost row for each matched date."""
    positions = dict(tuple(actual.groupby("execution_date")))
    synthetic = dict(tuple(locked.groupby("execution_date")))
    bars = {day.date(): frame.set_index("contract") for day, frame in futures.groupby("date")}
    spot = spot.assign(date=spot.date.dt.date).set_index("date")
    ledger, projections = [], []
    previous_pair = (None, None)
    for row in signals.itertuples(index=False):
        day = row.execution_date
        pair = row.near_contract, row.far_contract
        if day not in synthetic:
            previous_pair = pair
            continue
        night = bars[row.signal_date].rename(columns={"close": "price"})
        opening = bars[day].rename(columns={"open": "price"})
        close = bars[day].rename(columns={"close": "price"})
        s0, so, sc = spot.at[row.signal_date, "close"], spot.at[day, "open"], spot.at[day, "close"]
        intervals = {
            "overnight": (night, opening, s0, so, (row.signal_date, day), previous_pair),
            "intraday": (opening, close, so, sc, (day, day), pair),
        }
        phase_results = {method: [] for method in METHODS}
        for phase, holdings in PHASES.items():
            start, end, a, b, dates, roles = intervals[phase]
            panel = cross_section(start, end, a, b, dates, row, config)
            used = set(positions[day].loc[positions[day][holdings].ne(0), "contract"])
            bench = benchmark_moves(synthetic[day], phase, holdings)
            for method, eligible in (("all_quotes", panel), ("held_out", panel.loc[~panel.index.isin(used)])):
                shift = projection(eligible.price_end, eligible.time_mark, eligible.loading) if len(eligible) >= 2 else np.nan
                projections.append({
                    "signal_date": row.signal_date, "execution_date": day, "phase": phase, "method": method,
                    "kappa": row.kappa, "theta": row.theta, "signal_filtered_carry": row.filtered_carry,
                    "quotes": len(eligible), "contracts_used": ", ".join(sorted(eligible.index)),
                    "contracts_held": ", ".join(sorted(used)), "projected_state_move": shift,
                })
                if not np.isfinite(shift):
                    continue
                market_pnl = f"{phase}_pnl_rmb"
                for strategy, holding in positions[day].groupby("strategy"):
                    values = phase_bridge(holding, panel, *roles, shift, phase, holdings, bench)
                    expected = holding[market_pnl].sum() - synthetic[day][market_pnl].sum()
                    phase_results[method].append({
                        "strategy": strategy, "execution_date": day, "method": method, "phase": phase,
                        **values, "total": expected,
                    })
        for method, phases in phase_results.items():
            if len(phases) != len(PHASES) * len(STRATEGIES):
                continue
            ledger.extend(phases)
            for strategy, held in positions[day].groupby("strategy"):
                cost = synthetic[day].cost_rmb.sum() - held.cost_rmb.sum()
                ledger.append({
                    "strategy": strategy, "execution_date": day, "method": method, "phase": "cost",
                    **dict.fromkeys(COMPONENTS, 0.0), "cost": cost, "total": cost,
                })
        previous_pair = pair
    phases = pd.DataFrame(ledger)
    np.testing.assert_allclose(phases[list(COMPONENTS)].sum(axis=1), phases.total, atol=1e-6, rtol=0)
    daily = phases.groupby(["method", "strategy", "execution_date"])[[*COMPONENTS, "total"]].sum().reset_index()
    return phases, daily, pd.DataFrame(projections)


def component_statistics(values, total):
    """Keep signed P&L totals and variance attribution in distinct columns."""
    variance = total.var(ddof=1)
    return pd.DataFrame({
        "signed_total_rmb": values.sum(), "daily_sd_rmb": values.std(ddof=1),
        "daily_mean_abs_rmb": values.abs().mean(),
        "variance_share_pct": 100 * values.apply(lambda series: series.cov(total) / variance),
    }).rename_axis("component").reset_index()


def summarize(phases, daily):
    """Report full baseline coverage and side-by-side estimates on common dates."""
    shared_dates = daily.loc[daily.method.eq("held_out"), "execution_date"].unique()
    groups, phase_groups, tracking = [], [], []
    for name, method, dates in (
        ("full", "all_quotes", None), ("matched", "all_quotes", shared_dates), ("matched", "held_out", shared_dates),
    ):
        subset = daily.loc[daily.method.eq(method)]
        if dates is not None:
            subset = subset.loc[subset.execution_date.isin(dates)]
        for strategy, rows in subset.groupby("strategy"):
            rows = rows.set_index("execution_date")
            keys = {"sample": name, "method": method, "strategy": strategy, "sessions": len(rows)}
            groups.append(component_statistics(rows[list(COMPONENTS)], rows.total).assign(**keys))
            timing = phases.loc[
                phases.method.eq(method) & phases.strategy.eq(strategy) & phases.execution_date.isin(rows.index)
            ].pivot(index="execution_date", columns="phase", values=[*COMPONENTS, "total"])
            for phase in (*PHASES, "cost"):
                pane = timing.xs(phase, axis=1, level="phase")
                contributions = pane.loc[:, (pane != 0).any() | pane.columns.isin(["total"])]
                phase_groups.append(component_statistics(contributions, rows.total).assign(phase=phase, **keys))
            tracking.append({**keys, "net_difference_rmb": rows.total.sum(), "tracking_error_rmb": rows.total.std(ddof=1)})
    return pd.concat(groups), pd.concat(phase_groups), pd.DataFrame(tracking)


def run(output=OUTPUT):
    """Read existing artifacts without rewriting either upstream workflow."""
    signals = pd.read_csv(BASELINE / "daily_ledger.csv", float_precision="round_trip")
    expected = pd.read_csv(RISK / "daily_ledger.csv", float_precision="round_trip")
    actual = pd.read_csv(RISK / "contract_ledger.csv", float_precision="round_trip")
    locked = pd.read_csv(BASELINE / "entry_locked_marks.csv", float_precision="round_trip")
    for frame in (signals, expected, actual, locked):
        for column in ("execution_date", "signal_date"):
            frame[column] = pd.to_datetime(frame[column]).dt.date
    actual = actual.loc[actual.strategy.isin(STRATEGIES)]
    config = history.state.load_config(market.RESEARCH / "config.yaml")
    spot, futures = history.state.read_raw(market.WORKFLOW / "data")
    phases, daily, projection_audit = bridge(signals, actual, locked, spot, futures, config)
    benchmark = expected.loc[expected.strategy.eq("entry_locked")].set_index("execution_date")["net_pnl_rmb"]
    reconcile = daily.loc[daily.method.eq("all_quotes")].merge(
        expected[["strategy", "execution_date", "net_pnl_rmb"]], on=["strategy", "execution_date"], validate="one_to_one",
    )
    if len(reconcile) != len(benchmark) * len(STRATEGIES):
        raise ValueError("Primary attribution coverage differs from the matched strategy ledger.")
    np.testing.assert_allclose(
        reconcile.total, reconcile.net_pnl_rmb - reconcile.execution_date.map(benchmark), atol=1e-6, rtol=0,
    )
    components, timing, tracking = summarize(phases, daily)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {
        "daily_attribution": daily, "phase_attribution": phases, "projection_audit": projection_audit,
        "component_summary": components, "phase_summary": timing, "tracking_summary": tracking,
    }.items():
        market.write_csv(table, output / f"{name}.csv")
    return components, timing, tracking, daily, projection_audit


if __name__ == "__main__":
    _, _, tracking, _, _ = run()
    print(tracking.to_string(index=False))
