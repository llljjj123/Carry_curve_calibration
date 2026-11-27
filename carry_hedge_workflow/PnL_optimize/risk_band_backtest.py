"""Replay saved point-in-time fits with two risk-band policies."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from plotly.subplots import make_subplots

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from carry_hedge_workflow import backtest_next_open as baseline
from carry_hedge_workflow import backtest_plotly, fixed_carry_benchmark
from carry_hedge_workflow.PnL_optimize.risk_bands import Bands, integer_target, measure
from im_ou_carry.kalman import maturity_loading

market = baseline.market
OUTPUT = Path(__file__).resolve().parent / "outputs"
STRATEGIES = ("naked", "hedged", "band", "capped")
LABELS = {"naked": "Naked near", "hedged": "Daily full", "band": "Common band", "capped": "Common band + far cap"}
RISK_FIGURE = "risk_band_pnl.html"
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


def add_fixed_carry(saved, base_summary, daily, contracts, spot, futures, config, comparator="synthetic"):
    """Join a passive counterfactual, with risk-policy statistics left inapplicable."""
    carry = (
        float(base_summary.at["Fixed carry (%)", "synthetic"]) / 100
        if "synthetic" in base_summary and "Fixed carry (%)" in base_summary.index
        else fixed_carry_benchmark.DEFAULT_CARRY
    )
    if comparator == "entry_locked":
        carry = None
    audit, totals, issues = fixed_carry_benchmark.mark_benchmark(contracts, spot, futures, config, carry, baseline.MULTIPLIER)
    if f"{comparator}_net_pnl_rmb" in saved:
        fields = [f"{comparator}_{field}" for field in PERFORMANCE]
        expected = saved.set_index("execution_date")[fields].dropna()
        available = totals.set_index("execution_date")
        shared = available.index.intersection(expected.index)
        np.testing.assert_allclose(available.loc[shared, fields], expected.loc[shared, fields], rtol=0, atol=1e-8)
        totals = totals.loc[totals.execution_date.isin(shared)]
        audit = audit.loc[audit.execution_date.isin(shared)]
    synthetic = totals.rename(columns=lambda column: column.removeprefix(f"{comparator}_"))
    reference = daily.set_index(["strategy", "execution_date"])
    naked = reference.loc["naked", "net_pnl_rmb"]
    full = reference.loc["hedged"].reindex(synthetic.execution_date)
    held = audit.loc[audit.new_holdings.gt(0)].set_index("execution_date")
    synthetic = synthetic.assign(
        strategy=comparator, fixed_carry_pct=100 * carry if carry is not None else np.nan,
        decision="passive_benchmark",
        signal_date=synthetic.execution_date.map(held.signal_date), near_contract=synthetic.execution_date.map(held.contract),
        target_near_lots=synthetic.execution_date.map(held.new_holdings),
        net_vs_naked_rmb=synthetic.net_pnl_rmb - synthetic.execution_date.map(naked),
        net_vs_full_rmb=synthetic.net_pnl_rmb - synthetic.execution_date.map(full.net_pnl_rmb),
    )
    for field in ("net_pnl_rmb", "net_vs_naked_rmb", "net_vs_full_rmb"):
        synthetic[f"cumulative_{field}"] = synthetic[field].cumsum()
    synthetic_contracts = audit.rename(columns={
        "signal_synthetic_close": "signal_close", "execution_synthetic_open": "fill_open",
        "execution_synthetic_close": "execution_close",
    }).assign(strategy=comparator)
    stats = {"sessions": len(synthetic), "fixed_carry_pct": 100 * carry if carry is not None else np.nan}
    if not synthetic.empty:
        stats.update(synthetic[list(PERFORMANCE)].sum().to_dict())
        stats["net_difference_vs_full_rmb"] = synthetic.net_vs_full_rmb.sum()
        if full.turnover_lots.sum():
            stats["turnover_reduction_vs_full_pct"] = 100 * (1 - synthetic.turnover_lots.sum() / full.turnover_lots.sum())
        if full.cost_rmb.sum():
            stats["cost_reduction_vs_full_pct"] = 100 * (1 - synthetic.cost_rmb.sum() / full.cost_rmb.sum())
    return synthetic, synthetic_contracts[contracts.columns], stats, carry, issues


def write_figure(daily, output, carry):
    """Chart marked net P&L and the incremental net result versus daily full hedging."""
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=(
        "Cumulative net P&L", "Cumulative net P&L difference versus daily full hedge",
    ))
    labels = {**LABELS, "synthetic": f"Fixed-carry naked near ({100 * carry:g}%)",
              "entry_locked": "Entry-locked naked near"}
    colors = dict(zip(labels, ("#245997", "#db7c14", "#18865b", "#c34649", "#7557a4", "#138087"), strict=True))
    for name, frame in daily.groupby("strategy", sort=False):
        dates = pd.to_datetime(frame.execution_date)
        for row, field in enumerate(("cumulative_net_pnl_rmb", "cumulative_net_vs_full_rmb"), start=1):
            figure.add_scatter(
                x=dates, y=frame[field] / 1_000_000, name=labels[name], mode="lines",
                legendgroup=name, showlegend=row == 1, line_color=colors[name],
                hovertemplate="%{y:,.3f} RMB million<extra>%{fullData.name}</extra>", row=row, col=1,
            )
    figure.update_yaxes(title_text="RMB million")
    figure.update_xaxes(title_text="Execution session", row=2, col=1)
    backtest_plotly.format_figure(figure, height=690)
    backtest_plotly.export(figure, output / RISK_FIGURE)
    return figure


def run(bands=Bands(), *, output=OUTPUT, baseline_dir=baseline.OUTPUT, data_dir=market.WORKFLOW / "data", figures=None):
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
    synthetic, synthetic_contracts, benchmark_stats, carry, mark_issues = add_fixed_carry(
        saved, base_summary, daily, contracts, spot, futures, config,
    )
    locked, locked_contracts, locked_stats, _, locked_issues = add_fixed_carry(
        saved, base_summary, daily, contracts, spot, futures, config, "entry_locked",
    )
    benchmark_summary = pd.DataFrame.from_dict(
        {"synthetic": benchmark_stats, "entry_locked": locked_stats}, orient="index",
    ).rename_axis("strategy")
    summary = pd.concat([summary, benchmark_summary])
    combined = pd.concat([daily, synthetic, locked], ignore_index=True)
    returns = combined.pivot(index="execution_date", columns="strategy", values="net_pnl_rmb")
    tracking = fixed_carry_benchmark.tracking_table(returns, STRATEGIES)
    diagnostic, diagnostic_summary = far_diagnostic(saved, spot, futures, config)
    conflicts = daily.loc[daily.structural_conflict | daily.filter(regex="^open_only_.*_breach$").any(axis=1)]
    settings = pd.Series({**asdict(bands), "one_way_cost_points": cost, "fixed_carry": carry}, name="value")
    output.mkdir(parents=True, exist_ok=True)
    with market.update_lock(output):
        for name, table in {
            "settings": settings.rename_axis("setting").reset_index(), "summary": summary.reset_index(),
            "daily_ledger": combined, "tracking_error": tracking,
            "contract_ledger": pd.concat([contracts, synthetic_contracts, locked_contracts], ignore_index=True),
            "constraint_events": conflicts,
            "far_yield_diagnostic": diagnostic, "far_yield_summary": diagnostic_summary,
        }.items():
            market.write_csv(table, output / f"{name}.csv")
        figure = write_figure(combined, output, carry)
        if figures is not None:
            figures[RISK_FIGURE] = figure
    print(f"Reproduced both baselines across {len(saved)} sessions from {saved.execution_date.iloc[0]} to {saved.execution_date.iloc[-1]}.")
    print(f"Fixed-carry benchmark ({100 * carry:g}% annualized) covers {len(synthetic)}/{len(saved)} matched sessions.")
    if "synthetic_net_pnl_rmb" not in saved:
        print("Saved baseline has no fixed-carry records; computed the benchmark from the local spot bars.")
    if mark_issues:
        print(f"First unavailable synthetic mark: {mark_issues[0]['date']} ({mark_issues[0]['detail']}).")
    elif len(synthetic) < len(saved):
        print("Comparisons use the dates covered by the saved fixed-carry series.")
    print(f"Entry-locked carry benchmark covers {len(locked)}/{len(saved)} matched sessions.")
    if locked_issues:
        print(f"First unavailable entry-locked mark: {locked_issues[0]['date']} ({locked_issues[0]['detail']}).")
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
