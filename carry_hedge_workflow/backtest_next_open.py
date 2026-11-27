"""Compare naked and carry-hedged IM positions from signal close to next-open fills."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
from math import isfinite, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

if __package__:
    from . import backtest_calibration as history
    from . import size_hedge
else:
    import backtest_calibration as history
    import size_hedge

from im_ou_carry.calendar import trading_days_between
from im_ou_carry.kalman import maturity_loading

if __package__:
    from . import backtest_plotly, fixed_carry_benchmark
else:
    import backtest_plotly
    import fixed_carry_benchmark

market = history.market
OUTPUT = market.WORKFLOW / "outputs" / "next_open_backtest"
MULTIPLIER = 200
ORIGINAL_LOTS = 100
ROLL_SESSIONS = 5
NEAR_CARRY_FIGURE = "near_implied_carry_and_net_difference.html"


@dataclass(frozen=True)
class Order:
    """Targets fixed at the previous close, on the following session's clock."""

    near: str
    far: str
    closes: tuple[float, float]
    maturities: tuple[int, int]
    loadings: tuple[float, float]
    theoretical: tuple[float, float]
    targets: dict[str, dict[str, int]]


def signal_order(signal_quotes, execution, kappa, config):
    """Select contracts known at the signal close and size before seeing opens."""
    closures = config["calendar"]["special_exchange_closures"]
    periods = config["calendar"]["periods_per_year"]
    listed = signal_quotes.sort_values("expiry")
    remaining = {
        code: trading_days_between(execution, expiry, closures)
        for code, expiry in listed["expiry"].items()
    }
    near = next((code for code in listed.index if remaining[code] > ROLL_SESSIONS), None)
    if near is None:
        raise ValueError("No listed near contract remains past the five-session roll threshold.")
    far = next((
        code for code in listed.index
        if code[-2:] in {"03", "06", "09", "12"} and remaining[code] > remaining[near]
    ), None)
    if far is None:
        raise ValueError(f"No listed quarterly expiry follows the selected near contract {near}.")
    legs = [near, far]
    closes = tuple(listed.loc[legs, "close"])
    maturities = tuple(remaining[code] for code in legs)
    tau = np.asarray(maturities, dtype=float) / periods
    loadings = tuple(maturity_loading(kappa, tau) * tau)
    positions, _ = size_hedge.exposure_tables(closes, loadings, ORIGINAL_LOTS, (0, 0))
    return Order(
        near, far, closes, maturities, loadings, tuple(positions["Theoretical target"]),
        {"naked": {near: ORIGINAL_LOTS}, "hedged": dict(zip(legs, positions["Whole-lot target"]))},
    )


def open_problem(bar):
    """Flag an unavailable open or an open outside its observed daily range."""
    if not isfinite(bar.open) or bar.open <= 0.0:
        return "missing_or_nonpositive_open"
    if (isfinite(bar.low) and bar.open < bar.low) or (isfinite(bar.high) and bar.open > bar.high):
        return "open_outside_bar_range"
    return ""


def execution_prices(signal, bars, contracts):
    """Validate one execution interval before updating either strategy."""
    for code in sorted(contracts):
        if code not in signal.index or code not in bars.index:
            return f"{code}: missing signal close or execution bar"
        if not all(isfinite(price) and price > 0 for price in (signal.loc[code, "close"], bars.loc[code, "close"])):
            return f"{code}: invalid signal close or execution close"
        problem = open_problem(bars.loc[code])
        if problem:
            return f"{code}: {problem}"
    return ""


def attribute_day(signal, execution, prior, desired, signal_quotes, fills, cost_points):
    """Mark old holdings overnight and new holdings intraday, by contract."""
    rows = []
    for strategy, targets in desired.items():
        old = prior[strategy]
        for code in sorted(set(old) | set(targets)):
            previous, target = old.get(code, 0), targets.get(code, 0)
            if previous == target == 0:
                continue
            close0 = signal_quotes.loc[code, "close"]
            opening = fills.loc[code, "open"]
            close1 = fills.loc[code, "close"]
            change = target - previous
            overnight = previous * (opening - close0) * MULTIPLIER
            intraday = target * (close1 - opening) * MULTIPLIER
            cost = abs(change) * cost_points * MULTIPLIER
            rows.append({
                "signal_date": signal, "execution_date": execution, "strategy": strategy, "contract": code,
                "old_holdings": previous, "new_holdings": target, "trade_lots": change, "turnover_lots": abs(change),
                "signal_close": close0, "fill_open": opening, "execution_close": close1,
                "overnight_pnl_rmb": overnight, "intraday_pnl_rmb": intraday, "gross_pnl_rmb": overnight + intraday,
                "cost_rmb": cost, "net_pnl_rmb": overnight + intraday - cost,
            })
    return rows


def compare_exposures(order, fills):
    """Evaluate post-trade exposure at actual opens, with carry bumped by +1pp."""
    result = {}
    prices = fills.loc[[order.near, order.far], "open"].to_numpy()
    for strategy, targets in order.targets.items():
        lots_at_fill = np.array([targets.get(code, 0) for code in (order.near, order.far)]) * prices
        spot = float(lots_at_fill.sum()) * MULTIPLIER
        carry = -float(np.dot(lots_at_fill, order.loadings)) * MULTIPLIER * 0.01
        result[f"{strategy}_spot_exposure_rmb"] = spot
        result[f"{strategy}_carry_plus_1pp_rmb"] = carry
    result["spot_tracking_error_rmb"] = result["hedged_spot_exposure_rmb"] - result["naked_spot_exposure_rmb"]
    result["spot_tracking_error_pct"] = 100.0 * result["spot_tracking_error_rmb"] / result["naked_spot_exposure_rmb"]
    return result


def run_ledger(futures, sessions, calibrations, config, cost_points):
    """Run consecutive execution intervals; stop at an interval with an unusable mark."""
    bars = {day.date(): frame.set_index("contract") for day, frame in futures.groupby("date")}
    next_session = dict(zip(sessions[:-1], sessions[1:]))
    prior = {"naked": {}, "hedged": {}}
    previous_far = None
    daily_rows, contract_rows, issues = [], [], []
    for fit in calibrations.to_dict("records"):
        signal = fit["signal_date"]
        execution = next_session[signal]
        try:
            order = signal_order(bars[signal], execution, fit["kappa"], config)
        except ValueError as error:
            issues.append({"date": execution, "kind": "unavailable_signal", "detail": str(error)})
            break
        contracts = {code for positions in prior.values() for code, quantity in positions.items() if quantity}
        contracts.update((order.near, order.far))
        problem = execution_prices(bars[signal], bars[execution], contracts)
        if problem:
            issues.append({"date": execution, "kind": "unavailable_execution", "detail": problem})
            break
        fills = bars[execution]
        contract_rows.extend(attribute_day(signal, execution, prior, order.targets, bars[signal], fills, cost_points))
        daily_rows.append({
            **fit, "execution_date": execution, "near_contract": order.near, "far_contract": order.far,
            "near_signal_close": order.closes[0], "far_signal_close": order.closes[1],
            "near_execution_open": fills.loc[order.near, "open"], "far_execution_open": fills.loc[order.far, "open"],
            "near_sessions_to_expiry": order.maturities[0], "far_sessions_to_expiry": order.maturities[1],
            "near_loading": order.loadings[0], "far_loading": order.loadings[1],
            "hedged_near_theoretical": order.theoretical[0], "hedged_far_theoretical": order.theoretical[1],
            "hedged_near_target": order.targets["hedged"][order.near],
            "hedged_far_target": order.targets["hedged"][order.far],
            "near_roll": bool(prior["naked"] and order.near not in prior["naked"]),
            "far_roll": previous_far is not None and order.far != previous_far,
            **compare_exposures(order, fills),
        })
        prior = order.targets
        previous_far = order.far
    daily = pd.DataFrame(daily_rows)
    contracts = pd.DataFrame(contract_rows)
    if daily.empty:
        return daily, contracts, issues
    totals = contracts.groupby(["execution_date", "strategy"])[
        ["turnover_lots", "overnight_pnl_rmb", "intraday_pnl_rmb", "gross_pnl_rmb", "cost_rmb", "net_pnl_rmb"]
    ].sum().unstack("strategy")
    totals.columns = [f"{strategy}_{field}" for field, strategy in totals.columns]
    daily = daily.merge(totals, on="execution_date", validate="one_to_one")
    daily["gross_difference_rmb"] = daily["hedged_gross_pnl_rmb"] - daily["naked_gross_pnl_rmb"]
    daily["net_difference_rmb"] = daily["hedged_net_pnl_rmb"] - daily["naked_net_pnl_rmb"]
    for name in ("naked_net_pnl_rmb", "hedged_net_pnl_rmb", "net_difference_rmb"):
        daily[f"cumulative_{name}"] = daily[name].cumsum()
    return daily, contracts, issues


def coverage_issues(spot, futures, pending):
    """Report every pending calendar date and every suspect stored opening bar."""
    rows = []
    spot_days = set(spot["date"].dt.date)
    observed = market.contracts_by_session(futures)
    for day in pending:
        missing = [] if day in spot_days else ["CSI 1000"]
        missing += sorted(set(market.expected_contracts(day)) - observed.get(day, set()))
        rows.append({
            "date": day, "kind": "incomplete_raw_session" if missing else "blocked_by_earlier_gap",
            "detail": ", ".join(missing) if missing else f"Opening raw gap is {pending[0]}",
        })
    for bar in futures.itertuples(index=False):
        if problem := open_problem(bar):
            rows.append({"date": bar.date.date(), "kind": problem, "detail": bar.contract})
    return rows


def summarize(daily, cost_points):
    """Summarize financial performance and executed exposure across the sample."""
    strategies = {}
    for name in ("naked", "hedged"):
        strategies[name] = {
            "First execution": str(daily["execution_date"].iloc[0]), "Last execution": str(daily["execution_date"].iloc[-1]),
            "Execution sessions": len(daily), "One-way cost (index points / lot)": cost_points,
            "Near rolls": int(daily["near_roll"].sum()), "Far rolls": int(daily["far_roll"].sum()) if name == "hedged" else 0,
            "Turnover (lots)": daily[f"{name}_turnover_lots"].sum(),
            "Gross P&L (RMB)": daily[f"{name}_gross_pnl_rmb"].sum(), "Cost (RMB)": daily[f"{name}_cost_rmb"].sum(),
            "Net P&L (RMB)": daily[f"{name}_net_pnl_rmb"].sum(),
            "Mean absolute +1pp carry exposure (RMB)": daily[f"{name}_carry_plus_1pp_rmb"].abs().mean(),
            "Mean absolute spot tracking error (%)": daily["spot_tracking_error_pct"].abs().mean() if name == "hedged" else 0.0,
            "RMS spot tracking error (%)": sqrt((daily["spot_tracking_error_pct"] ** 2).mean()) if name == "hedged" else 0.0,
        }
    table = pd.DataFrame(strategies).rename_axis("Metric")
    excess = {
        "Gross P&L difference (hedged minus naked, RMB)": daily["gross_difference_rmb"].sum(),
        "Net P&L difference (hedged minus naked, RMB)": daily["net_difference_rmb"].sum(),
        "Mean absolute +1pp carry exposure reduction (%)": 100 * (
            1 - strategies["hedged"]["Mean absolute +1pp carry exposure (RMB)"]
            / strategies["naked"]["Mean absolute +1pp carry exposure (RMB)"]
        ),
    }
    return pd.concat([table, pd.Series(excess, name="comparison")], axis=1).rename_axis("Metric")


def write_charts(daily, output, fixed_carry=fixed_carry_benchmark.DEFAULT_CARRY):
    """Plot cumulative gross and net P&L and pairwise differences."""
    import plotly.graph_objects as go

    dates = pd.to_datetime(daily["execution_date"])
    charts = {}
    benchmark = f"Fixed-carry naked near ({100 * fixed_carry:g}%)"
    for basis in ("gross", "net"):
        for filename, title, series in (
            (f"cumulative_{basis}_pnl.html", f"Cumulative {basis} P&L by portfolio", {
                "Actual naked near": f"cumulative_naked_{basis}_pnl_rmb",
                "Carry hedged": f"cumulative_hedged_{basis}_pnl_rmb",
                benchmark: f"cumulative_synthetic_{basis}_pnl_rmb",
                "Entry-locked naked near": f"cumulative_entry_locked_{basis}_pnl_rmb",
            }),
            (f"cumulative_{basis}_difference.html", f"Cumulative {basis} P&L differences", {
                "Hedged minus actual naked": f"cumulative_{basis}_difference_rmb",
                "Fixed carry minus actual naked": f"cumulative_synthetic_{basis}_difference_rmb",
                "Hedged minus fixed carry": f"cumulative_hedged_vs_synthetic_{basis}_difference_rmb",
                "Entry-locked minus actual naked": f"cumulative_entry_locked_{basis}_difference_rmb",
                "Hedged minus entry-locked": f"cumulative_hedged_vs_entry_locked_{basis}_difference_rmb",
            }),
        ):
            figure = go.Figure()
            for label, values in series.items():
                if daily[values].notna().any():
                    figure.add_scatter(x=dates, y=daily[values] / 1_000_000, name=label, mode="lines",
                                       hovertemplate="%{y:,.3f} RMB million<extra>%{fullData.name}</extra>")
            figure.update_xaxes(title_text="Execution session")
            figure.update_yaxes(title_text="RMB million")
            charts[filename] = backtest_plotly.format_figure(figure, title)
            backtest_plotly.export(figure, output / filename)
    return charts


def near_carry_analysis(daily, spot, futures, config):
    """Match the held near contract and spot on execution close, then measure co-movement."""
    dates = daily.assign(execution_date=pd.to_datetime(daily["execution_date"]))
    spot_marks = spot[["date", "close"]].rename(columns={"date": "execution_date", "close": "spot_close"})
    near_marks = futures[["date", "contract", "expiry", "close"]].rename(
        columns={"date": "execution_date", "contract": "near_contract", "close": "near_close"}
    )
    matched = dates.merge(spot_marks, on="execution_date", how="left", validate="one_to_one")
    matched = matched.merge(near_marks, on=["execution_date", "near_contract"], how="left", validate="one_to_one")
    if matched[["spot_close", "near_close", "expiry"]].isna().any().any():
        raise ValueError("An executed session lacks a same-date spot or held near closing mark.")
    calendar = config["calendar"]
    remaining = np.array([
        trading_days_between(day, expiry, calendar["special_exchange_closures"])
        for day, expiry in zip(matched["execution_date"], matched["expiry"], strict=True)
    ])
    if not np.array_equal(remaining, matched["near_sessions_to_expiry"]) or (remaining <= 0).any():
        raise ValueError("Held near maturities differ from the execution ledger or have reached expiry.")
    tau = remaining / calendar["periods_per_year"]
    financing = config["data"]["risk_free_rate"]
    matched["implied_near_carry"] = financing - np.log(matched["near_close"] / matched["spot_close"]) / tau

    q = matched["implied_near_carry"]
    consecutive = matched["execution_date"].shift().eq(pd.to_datetime(matched["signal_date"]))
    same_near = matched["near_contract"].eq(matched["near_contract"].shift())
    comparison_days = consecutive & same_near & ~matched["near_roll"] & ~matched["far_roll"]
    stats = pd.Series({
        "Near carry vs cumulative net difference (Pearson r)": q.corr(matched["cumulative_net_difference_rmb"]),
        "Near carry vs cumulative net difference (observations)": len(q),
        "Same-contract near carry change vs daily net difference (Pearson r)": (
            q.diff()[comparison_days].corr(matched.loc[comparison_days, "net_difference_rmb"])
        ),
        "Same-contract carry change vs daily net difference (observations)": int(comparison_days.sum()),
    }, name="comparison")
    return matched, stats


def write_near_carry_figure(matched, output):
    """Plot near implied average carry and cumulative net differences on one date axis."""
    from plotly.subplots import make_subplots

    dates = matched["execution_date"]
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True, subplot_titles=(
        "Implied average carry of the held near IM contract", "Cumulative net P&L difference (hedged minus actual naked)",
    ))
    figure.add_scatter(x=dates, y=matched["implied_near_carry"] * 100, mode="lines", name="Near carry",
                       customdata=matched["near_contract"], line_color="#167d77",
                       hovertemplate="%{customdata} · %{y:.2f}% annualized<extra></extra>", row=1, col=1)
    figure.add_scatter(x=dates, y=matched["cumulative_net_difference_rmb"] / 1_000_000, mode="lines",
                       name="Net difference", line_color="#245997",
                       hovertemplate="%{y:,.3f} RMB million<extra></extra>", row=2, col=1)
    figure.update_yaxes(title_text="Annualized carry (%)", row=1, col=1)
    figure.update_yaxes(title_text="RMB million", row=2, col=1)
    figure.update_xaxes(title_text="Execution session", row=2, col=1)
    backtest_plotly.format_figure(figure, height=650)
    backtest_plotly.export(figure, output / NEAR_CARRY_FIGURE)
    return figure


def run(warmup=244, cost_points=0.2, *, data_dir=market.WORKFLOW / "data", output=OUTPUT, through=None,
        fixed_carry=fixed_carry_benchmark.DEFAULT_CARRY, figures=None):
    """Run from local history, storing outputs separately from the live workflow."""
    if warmup < 20 or not isfinite(cost_points) or cost_points < 0 or not isfinite(fixed_carry):
        raise ValueError("Use at least 20 warmup sessions, a finite nonnegative cost, and a finite fixed carry.")
    config = history.state.load_config(market.RESEARCH / "config.yaml")
    spot, futures, complete, pending, latest_raw = history.backtest_snapshot(data_dir, config, through)
    cutoff = (pending or complete)
    scoped = futures.loc[futures["date"] <= pd.Timestamp(cutoff[-1])] if cutoff else futures.iloc[:0]
    issues = coverage_issues(spot, scoped, pending)
    output.mkdir(parents=True, exist_ok=True)
    with market.update_lock(output):
        if len(complete) <= warmup:
            coverage = pd.DataFrame(issues, columns=["date", "kind", "detail"])
            market.write_csv(coverage, output / "coverage_issues.csv")
            raise ValueError(f"Insufficient complete sessions. Inspect {output / 'coverage_issues.csv'}.")
        calibrations = history.fit_history(spot, futures, complete, config, warmup, output / "calibrations.csv")
        daily, contracts, execution_issues = run_ledger(futures, complete, calibrations, config, cost_points)
        if not daily.empty:
            synthetic, totals, mark_issues = fixed_carry_benchmark.mark_benchmark(
                contracts, spot, futures, config, fixed_carry, MULTIPLIER,
            )
            daily = fixed_carry_benchmark.append_performance(daily, totals)
            execution_issues += mark_issues
            locked, locked_totals, locked_issues = fixed_carry_benchmark.mark_benchmark(
                contracts, spot, futures, config, None, MULTIPLIER,
            )
            daily = fixed_carry_benchmark.append_performance(daily, locked_totals, "entry_locked")
            execution_issues += locked_issues
        coverage = pd.DataFrame(issues + execution_issues, columns=["date", "kind", "detail"])
        market.write_csv(coverage, output / "coverage_issues.csv")
        if daily.empty:
            raise ValueError(f"No executable intervals. Inspect {output / 'coverage_issues.csv'}.")
        matched, carry_stats = near_carry_analysis(daily, spot, futures, config)
        summary = pd.concat([summarize(daily, cost_points), carry_stats.to_frame()]).rename_axis("Metric")
        for name, carry in (("synthetic", fixed_carry), ("entry_locked", None)):
            benchmark = fixed_carry_benchmark.summarize(daily, cost_points, carry, name)
            summary = summary.reindex(summary.index.union(benchmark.index, sort=False)).rename_axis("Metric")
            summary[name] = benchmark[name]
            summary["comparison"] = summary["comparison"].combine_first(benchmark["comparison"])
        returns = daily.set_index("execution_date").filter(regex=r"^(naked|hedged|synthetic|entry_locked)_net_pnl_rmb$")
        returns = returns.rename(columns=lambda column: column.removesuffix("_net_pnl_rmb"))
        tracking = fixed_carry_benchmark.tracking_table(returns, ("naked", "hedged"))
        market.write_csv(daily, output / "daily_ledger.csv")
        market.write_csv(contracts, output / "contract_ledger.csv")
        market.write_csv(synthetic, output / "synthetic_marks.csv")
        market.write_csv(locked, output / "entry_locked_marks.csv")
        market.write_csv(tracking, output / "tracking_error.csv")
        market.write_csv(summary.reset_index(), output / "summary.csv")
        charts = write_charts(daily, output, fixed_carry)
        charts[NEAR_CARRY_FIGURE] = write_near_carry_figure(matched, output)
        if figures is not None:
            figures.update(charts)
    print(f"Latest raw observation {latest_raw}; {len(complete)} complete sessions; {len(pending)} pending.")
    print(f"Executed {len(daily)} sessions through {daily['execution_date'].iloc[-1]}; {len(coverage)} input issues.")
    return summary, coverage, daily


def main():
    """Run the same workflow independently from the notebook."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=244, help="Initial number of complete sessions (default 244).")
    parser.add_argument("--cost-points", type=float, default=0.2, help="One-way index-point cost per lot.")
    parser.add_argument("--through", type=date.fromisoformat, help="Optional last execution date.")
    parser.add_argument("--fixed-carry", type=float, default=fixed_carry_benchmark.DEFAULT_CARRY,
                        help="Synthetic benchmark annualized carry as a decimal (default 0.10).")
    args = parser.parse_args()
    summary, _, _ = run(warmup=args.warmup, cost_points=args.cost_points, through=args.through,
                        fixed_carry=args.fixed_carry)
    print(summary.to_string())


if __name__ == "__main__":
    main()
