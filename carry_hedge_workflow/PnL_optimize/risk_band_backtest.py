"""Replay saved point-in-time fits with two risk-band policies."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from carry_hedge_workflow import backtest_next_open as baseline
from carry_hedge_workflow.PnL_optimize.risk_bands import Bands, integer_target, measure
from im_ou_carry.kalman import maturity_loading

market = baseline.market
OUTPUT = Path(__file__).resolve().parent / "outputs"
STRATEGIES = ("naked", "hedged", "band", "capped")
LABELS = {"naked": "Naked near", "hedged": "Daily full", "band": "Common band", "capped": "Common band + far cap"}
PERFORMANCE = ("overnight_pnl_rmb", "intraday_pnl_rmb", "gross_pnl_rmb", "net_pnl_rmb", "cost_rmb", "turnover_lots")
CONSTRAINTS = ("spot", "common", "far")


def quote_risks(quotes, codes, execution, kappa, calendar):
    """Use the execution-session clock for new and outgoing contract exposures."""
    maturities = {
        code: baseline.trading_days_between(execution, quotes.loc[code, "expiry"], calendar["special_exchange_closures"])
        / calendar["periods_per_year"]
        for code in sorted(codes)
    }
    tau = np.array(list(maturities.values()))
    loadings = dict(zip(maturities, maturity_loading(kappa, tau) * tau, strict=True))
    return maturities, loadings


def exposure_columns(prefix, exposure, bands, capped):
    """Export stress magnitudes and named compliance flags at one valuation basis."""
    values = asdict(exposure)
    values.update(dict(zip((f"{name}_breach" for name in CONSTRAINTS), exposure.breaches(bands, capped), strict=True)))
    return {f"{prefix}_{name}": value for name, value in values.items()}


def decide_orders(row, order, previous, previous_pair, prices, loadings, maturities, bands):
    """Decide from closing data alone; reuse old lots on eligible hold sessions."""
    pair = order.near, order.far
    old_far = previous_pair[1] if previous_pair else order.far
    forced = "entry" if previous_pair is None else "roll" if previous_pair != pair else ""
    decisions, desired = [], {}
    for name in STRATEGIES:
        capped = name == "capped"
        old = previous[name]
        pretrade = measure(old, prices, loadings, maturities, order.near, old_far)
        conflict = False
        if name in order.targets:
            targets, action = order.targets[name], forced or "daily_target"
        elif not forced and not any(pretrade.breaches(bands, capped)):
            targets, action = old, "hold"
        else:
            targets, conflict = integer_target(order, maturities[order.near], maturities[order.far], bands, capped)
            action = forced or ("breach" if old != targets else "breach_no_trade")
        desired[name] = targets
        planned = measure(targets, prices, loadings, maturities, *pair)
        decisions.append({
            "signal_date": row.signal_date, "execution_date": row.execution_date, "strategy": name,
            "near_contract": order.near, "far_contract": order.far, "old_far_contract": old_far,
            "signal_kappa": row.kappa, "near_signal_close": order.closes[0], "far_signal_close": order.closes[1],
            "near_years_to_expiry": maturities[order.near], "far_years_to_expiry": maturities[order.far],
            "decision": action, "structural_conflict": conflict,
            "target_near_lots": targets.get(order.near, 0), "target_far_lots": targets.get(order.far, 0),
            **exposure_columns("pretrade", pretrade, bands, capped),
            **exposure_columns("planned", planned, bands, capped),
        })
    return desired, decisions


def replay(saved, futures, config, bands, cost):
    """Follow the baseline dates, fixing orders before looking at execution opens."""
    bars = {day.date(): frame.set_index("contract") for day, frame in futures.groupby("date")}
    previous = {strategy: {} for strategy in STRATEGIES}
    previous_pair = None
    day_rows, contract_rows = [], []
    for row in saved.itertuples(index=False):
        close = bars[row.signal_date]
        order = baseline.signal_order(close, row.execution_date, row.kappa, config)
        pair = order.near, order.far
        if pair != (row.near_contract, row.far_contract) or order.closes != (row.near_signal_close, row.far_signal_close):
            raise ValueError(f"Saved signal orders do not match local closes on {row.signal_date}.")
        old_codes = {code for positions in previous.values() for code, qty in positions.items() if qty}
        codes = old_codes | set(pair)
        if not codes.issubset(close.index):
            raise ValueError(f"Missing signal closes on {row.signal_date}: {sorted(codes - set(close.index))}.")
        close_prices = close["close"].to_dict()
        maturities, loadings = quote_risks(close, codes, row.execution_date, row.kappa, config["calendar"])
        desired, decisions = decide_orders(row, order, previous, previous_pair, close_prices, loadings, maturities, bands)

        fills = bars[row.execution_date]
        if problem := baseline.execution_prices(close, fills, codes):
            raise ValueError(f"Execution bars unavailable on {row.execution_date}: {problem}.")
        if tuple(fills.loc[list(pair), "open"]) != (row.near_execution_open, row.far_execution_open):
            raise ValueError(f"Saved fills do not match local opening bars on {row.execution_date}.")
        open_prices = fills["open"].to_dict()
        for decision in decisions:
            name = decision["strategy"]
            exposure = measure(desired[name], open_prices, loadings, maturities, *pair)
            open_flags = exposure_columns("fill", exposure, bands, name == "capped")
            decision.update(open_flags)
            for kind in CONSTRAINTS:
                decision[f"open_only_{kind}_breach"] = open_flags[f"fill_{kind}_breach"] and not decision[f"planned_{kind}_breach"]
        day_rows.extend(decisions)
        contract_rows.extend(baseline.attribute_day(row.signal_date, row.execution_date, previous, desired, close, fills, cost))
        previous, previous_pair = desired, pair
    contracts = pd.DataFrame(contract_rows)
    totals = contracts.groupby(["execution_date", "strategy"])[list(PERFORMANCE)].sum().reset_index()
    daily = pd.DataFrame(day_rows).merge(totals, on=["execution_date", "strategy"], validate="one_to_one")
    naked = daily.loc[daily.strategy.eq("naked")].set_index("execution_date")["net_pnl_rmb"]
    full = daily.loc[daily.strategy.eq("hedged")].set_index("execution_date")["net_pnl_rmb"]
    daily["net_vs_naked_rmb"] = daily["net_pnl_rmb"] - daily["execution_date"].map(naked)
    daily["net_vs_full_rmb"] = daily["net_pnl_rmb"] - daily["execution_date"].map(full)
    for name in ("net_pnl_rmb", "net_vs_naked_rmb", "net_vs_full_rmb"):
        daily[f"cumulative_{name}"] = daily.groupby("strategy")[name].cumsum()
    return daily, contracts


def confirm_baselines(daily, saved):
    """Reject any source or accounting drift versus both established benchmark ledgers."""
    for strategy in ("naked", "hedged"):
        values = daily.loc[daily.strategy.eq(strategy)]
        for field in PERFORMANCE:
            np.testing.assert_allclose(values[field], saved[f"{strategy}_{field}"], rtol=0, atol=1e-8)
        np.testing.assert_allclose(
            values["fill_common_stress_rmb"], saved[f"{strategy}_carry_plus_1pp_rmb"], rtol=0, atol=1e-8,
        )
        if strategy == "hedged":
            np.testing.assert_array_equal(values["target_near_lots"], saved["hedged_near_target"])
            np.testing.assert_array_equal(values["target_far_lots"], saved["hedged_far_target"])


def far_diagnostic(saved, spot, futures, config):
    """Relate a close-only far yield residual to next-open spot-neutral short P&L."""
    comparable = ~saved["near_roll"] & ~saved["far_roll"] & saved["far_contract"].eq(saved["far_contract"].shift())
    sample = saved.loc[comparable, ["signal_date", "execution_date", "far_contract", "kappa", "theta", "filtered_carry"]].copy()
    spot = spot.assign(date=spot["date"].dt.date).set_index("date")
    futures = futures.assign(date=futures["date"].dt.date).set_index(["date", "contract"])
    cfg = config["calendar"]
    rate = config["data"]["risk_free_rate"]
    rows = []
    for row in sample.itertuples(index=False):
        far0 = futures.loc[(row.signal_date, row.far_contract)]
        far1 = futures.loc[(row.execution_date, row.far_contract)]
        spot0, spot1 = spot.loc[row.signal_date], spot.loc[row.execution_date]
        if not np.isfinite(spot1.open) or spot1.open <= 0:
            continue
        tau0 = baseline.trading_days_between(row.signal_date, far0.expiry, cfg["special_exchange_closures"]) / cfg["periods_per_year"]
        tau1 = baseline.trading_days_between(row.execution_date, far1.expiry, cfg["special_exchange_closures"]) / cfg["periods_per_year"]
        implied = rate - np.log(far0.close / spot0.close) / tau0
        fitted = row.theta + (row.filtered_carry - row.theta) * float(maturity_loading(row.kappa, tau0))
        forward = np.log(spot1.close / spot1.open) - np.log(far1.close / far1.open)
        rows.append({
            "signal_date": row.signal_date, "execution_date": row.execution_date, "far_contract": row.far_contract,
            "signal_spot_close": spot0.close, "signal_far_close": far0.close, "signal_far_maturity": tau0,
            "execution_spot_open": spot1.open, "execution_far_open": far1.open,
            "execution_spot_close": spot1.close, "execution_far_close": far1.close, "execution_far_maturity": tau1,
            "signal_implied_far_yield": implied, "signal_fitted_far_yield": fitted, "signal_richness": implied - fitted,
            "next_open_to_close_spot_neutral_short_log_return": forward, "next_open_to_close_far_yield_change": forward / tau1,
        })
    diagnostic = pd.DataFrame(rows)
    response = "next_open_to_close_spot_neutral_short_log_return"
    if diagnostic.empty:
        return diagnostic, pd.DataFrame()
    groups = diagnostic.assign(group=np.where(diagnostic.signal_richness > 0, "Rich yield", "Other yield"))
    summary = pd.DataFrame([
        {
            "sample": label, "observations": len(frame), "mean_short_response_bp": frame[response].mean() * 10_000,
            "short_loss_pct": 100 * frame[response].lt(0).mean(),
            "richness_response_pearson_r": frame.signal_richness.corr(frame[response]),
            "richness_yield_change_pearson_r": frame.signal_richness.corr(frame.next_open_to_close_far_yield_change),
        }
        for label, frame in [("All comparable", diagnostic), *groups.groupby("group")]
    ])
    return diagnostic, summary


def summarize(daily):
    """Compare P&L, transaction activity, risk usage and planned/fill breaches."""
    rows = []
    for name, frame in daily.groupby("strategy", sort=False):
        flags = [f"{stage}_{kind}_breach" for stage in ("pretrade", "planned", "fill", "open_only") for kind in CONSTRAINTS]
        rows.append({
            "strategy": name, "sessions": len(frame), **frame[list(PERFORMANCE)].sum().to_dict(),
            "spot_tracking_mae_pct": frame.fill_spot_error_fraction.abs().mean() * 100,
            "mean_abs_common_stress_rmb": frame.fill_common_stress_rmb.abs().mean(),
            "mean_far_stress_loss_rmb": frame.fill_far_stress_loss_rmb.mean(),
            "max_far_stress_pct_of_near": frame.fill_far_fraction.max() * 100,
            "hold_sessions": frame.decision.eq("hold").sum(),
            "breach_retarget_sessions": frame.decision.eq("breach").sum(),
            "breach_no_trade_sessions": frame.decision.eq("breach_no_trade").sum(),
            "structural_conflicts": frame.structural_conflict.sum(), **frame[flags].sum().to_dict(),
        })
    table = pd.DataFrame(rows).set_index("strategy")
    full = table.loc["hedged"]
    table["turnover_reduction_vs_full_pct"] = 100 * (1 - table.turnover_lots / full.turnover_lots)
    table["cost_reduction_vs_full_pct"] = 100 * (1 - table.cost_rmb / full.cost_rmb) if full.cost_rmb else np.nan
    table["net_difference_vs_full_rmb"] = table.net_pnl_rmb - full.net_pnl_rmb
    return table


def write_figure(daily, output):
    """Chart marked net P&L and the incremental net result versus daily full hedging."""
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7.2), layout="constrained")
    for name, frame in daily.groupby("strategy", sort=False):
        dates = pd.to_datetime(frame.execution_date)
        for axis, field in zip(axes, ("cumulative_net_pnl_rmb", "cumulative_net_vs_full_rmb"), strict=True):
            axis.plot(dates, frame[field] / 1_000_000, label=LABELS[name], linewidth=1.3)
    for axis in axes:
        axis.axhline(0, color="gray", linewidth=0.6)
        axis.set_ylabel("RMB million")
        axis.grid(alpha=0.25)
    axes[0].set_title("Cumulative net P&L")
    axes[0].legend(ncol=2)
    axes[1].set(title="Cumulative net P&L difference versus daily full hedge", xlabel="Execution session")
    fig.savefig(output / "risk_band_pnl.png", dpi=150)
    plt.close(fig)


def run(bands=Bands(), *, output=OUTPUT, baseline_dir=baseline.OUTPUT, data_dir=market.WORKFLOW / "data"):
    """Read a stable local snapshot and export everything under the risk-band folder."""
    with market.update_lock(baseline_dir):
        saved = pd.read_csv(baseline_dir / "daily_ledger.csv", float_precision="round_trip")
        base_summary = pd.read_csv(baseline_dir / "summary.csv").set_index("Metric")
    for key in ("signal_date", "execution_date"):
        saved[key] = saved[key].map(date.fromisoformat)
    if not saved["execution_date"].is_unique or saved["signal_date"].iloc[1:].tolist() != saved["execution_date"].iloc[:-1].tolist():
        raise ValueError("Baseline dates must be a consecutive, unique chain of close-to-open intervals.")
    cost = float(base_summary.loc["One-way cost (index points / lot)", "naked"])
    config = baseline.history.state.load_config(market.RESEARCH / "config.yaml")
    closures = tuple(pd.Timestamp(d).date() for d in config["calendar"]["special_exchange_closures"])
    if any(
        not baseline.history.state.is_trading_session(execution, closures)
        or baseline.trading_days_between(signal, execution, closures) != 1
        for signal, execution in zip(saved["signal_date"], saved["execution_date"], strict=True)
    ):
        raise ValueError("Every baseline interval must end on the next exchange session.")
    with market.update_lock(data_dir):
        spot, futures = baseline.history.state.read_raw(data_dir)
    daily, contracts = replay(saved, futures, config, bands, cost)
    confirm_baselines(daily, saved)
    summary = summarize(daily)
    diagnostic, diagnostic_summary = far_diagnostic(saved, spot, futures, config)
    conflicts = daily.loc[daily.structural_conflict | daily.filter(regex="^open_only_.*_breach$").any(axis=1)]
    settings = pd.Series({**asdict(bands), "one_way_cost_points": cost}, name="value")
    output.mkdir(parents=True, exist_ok=True)
    with market.update_lock(output):
        for name, table in {
            "settings": settings.rename_axis("setting").reset_index(), "summary": summary.reset_index(),
            "daily_ledger": daily, "contract_ledger": contracts, "constraint_events": conflicts,
            "far_yield_diagnostic": diagnostic, "far_yield_summary": diagnostic_summary,
        }.items():
            market.write_csv(table, output / f"{name}.csv")
        write_figure(daily, output)
    print(f"Reproduced both baselines across {len(saved)} sessions from {saved.execution_date.iloc[0]} to {saved.execution_date.iloc[-1]}.")
    return summary, diagnostic_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--common-band", type=float, default=0.10)
    parser.add_argument("--far-cap", type=float, default=0.0025)
    parser.add_argument("--spot-tolerance", type=float, default=0.01)
    args = parser.parse_args()
    result, diagnostic = run(Bands(args.common_band, args.far_cap, args.spot_tolerance))
    print(result.to_string())
    print(diagnostic.to_string(index=False))
