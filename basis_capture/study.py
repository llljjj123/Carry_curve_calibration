"""Backtest an entry-locked synthetic far short hedged with two listed IM futures."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
import pandas as pd

from carry_hedge_workflow import calibrate_daily as daily
from carry_hedge_workflow.backtest_next_open import MULTIPLIER, open_problem
from im_ou_carry.calendar import is_trading_session
from im_ou_carry.kalman import OUParams, maturity_loading, transition_moments

HERE = Path(__file__).resolve().parent
state = daily.state
market = state.market
MODES = ("one_near_one_far", "equal_entry_notionals")


def implied_carry(spot, price, tau, rate):
    """Recover an annualized carry from a synchronized price pair."""
    return rate - np.log(price / spot) / tau


def synthetic(spot, carry, tau, rate):
    """Mark the entry-locked carry curve at the current spot and maturity."""
    return spot * np.exp((rate - carry) * tau)


def target(spot, prices, tau, kappa, carry, quantity, rate):
    """Match the short benchmark notional and offset the common carry shock."""
    loadings = tau * maturity_loading(kappa, tau)
    benchmark = quantity * synthetic(spot, carry, tau[-1], rate)
    loading_gap = loadings[1] - loadings[0]
    if loading_gap <= np.finfo(float).eps * loadings[1]:
        raise ValueError("Deferred carry loadings coincide at execution maturity")
    near_deferred = -benchmark * loadings[1] / loading_gap
    notionals = np.array([near_deferred, -benchmark - near_deferred])
    quantities = notionals / prices
    if not np.isfinite(quantities).all():
        raise ValueError("Non-finite deferred order quantities")
    return quantities, loadings, benchmark


def records_by_day(futures):
    """Keep observed listings separate from the calendar used to schedule fills."""
    return {
        day.date(): rows.set_index("contract").sort_values("expiry")
        for day, rows in futures.groupby("date")
    }


def marks(day, field, contracts, spot, listings, settlement=None):
    """Require synchronized daily quote fields and allow an official expiry override."""
    rows = listings.get(day, pd.DataFrame()).reindex(contracts)
    prices = np.array([
        settlement if index == 0 and settlement is not None
        else rows[field].iloc[index] if field in rows else np.nan
        for index in range(len(contracts))
    ], dtype=float)
    index_price = spot[field].get(day, np.nan)
    good = np.isfinite(prices) & (prices > 0)
    if field == "open" and good.all():
        good = np.array([not open_problem(row) for row in rows.itertuples()])
    missing = [code for code, valid in zip(contracts, good) if not valid]
    if not np.isfinite(index_price) or index_price <= 0:
        missing.append("CSI 1000")
    if missing:
        raise ValueError(f"{day} {field}: missing or invalid synchronized marks for {', '.join(missing)}")
    return float(index_price), prices


def read_settlements(path):
    """Index documented official near expiry settlements when supplied."""
    if not path.exists():
        return {}
    table = pd.read_csv(path, parse_dates=["expiry"]).assign(
        contract=lambda frame: frame["contract"].str.strip().str.upper()
    )
    table["expiry"] = table["expiry"].dt.date
    if (
        not np.isfinite(table["settlement"]).all()
        or not table["settlement"].gt(0).all()
        or not table["source"].fillna("").str.strip().ne("").all()
    ):
        raise ValueError(f"Invalid settlement price or missing source in {path}")
    return table.set_index(["contract", "expiry"], verify_integrity=True)[["settlement", "source"]].to_dict("index")


def training_panel(spot, futures, sessions, config):
    """Apply the research quality rules, then retain the two listed deferred ranks."""
    roles = pd.DataFrame(
        [(pd.Timestamp(day), code) for day in sessions for code in market.expected_contracts(day)[-2:]],
        columns=["date", "contract"],
    )
    return state.accepted_observations(spot, futures, sessions, config).merge(
        roles, on=["date", "contract"], validate="one_to_one"
    ).sort_values(["date", "tau"])


def calibration(panel, day, gap, settings):
    """Fit the project model using only the expanding prefix through this close."""
    cutoff = pd.Timestamp(day)
    sample = panel.loc[panel["date"].le(cutoff)]
    fit, mean, variance = daily.fit_result(sample, day, gap, settings)
    a, q = transition_moments(fit.params, gap(sample["date"].max(), cutoff))
    predicted_mean = fit.params.theta + a * (mean - fit.params.theta)
    return fit.params, predicted_mean, a * a * variance + q, len(sample), fit.log_likelihood


def forecast(previous, old_day, day, expiries, prices, spot, gap, rate):
    """Decompose next-close carry surprises into a shared-loading and a relative part."""
    params, mean, variance, *_ = previous
    a, q = transition_moments(params, gap(old_day, day))
    next_mean = params.theta + a * (mean - params.theta)
    next_variance = a * a * variance + q
    tau = np.array([gap(day, expiry) for expiry in expiries])
    loadings = maturity_loading(params.kappa, tau)
    innovations = implied_carry(spot, prices, tau, rate) - (params.theta + (next_mean - params.theta) * loadings)
    shared = loadings * ((loadings @ innovations) / (loadings @ loadings))
    relative = innovations - shared
    share = loadings**2 * next_variance / (loadings**2 * next_variance + params.sigma_epsilon**2)
    return {
        "date": day, "forecast_signal": old_day,
        "hedge_innovation": innovations[0], "far_innovation": innovations[1],
        "hedge_relative_residual": relative[0], "far_relative_residual": relative[1],
        "hedge_model_shared_share": share[0], "far_model_shared_share": share[1],
        "realized_orthogonal_energy": float(relative @ relative),
        "innovation_energy": float(innovations @ innovations),
    }


def pnl_interval(start, end, held, static, quantity):
    """Accrue actual and synthetic cash P&L over one mark-to-mark interval."""
    near, hedge, far, fixed = np.array(end) - np.array(start)
    basket = held @ np.array([hedge, far])
    dynamic, baseline, benchmark = MULTIPLIER * np.array([near + basket, near - static * far, near - quantity * fixed])
    dynamic_error = MULTIPLIER * (basket + quantity * fixed)
    static_error = MULTIPLIER * (-static * far + quantity * fixed)
    np.testing.assert_allclose([dynamic - benchmark, baseline - benchmark], [dynamic_error, static_error], atol=1e-9)
    return dynamic, baseline, benchmark, dynamic_error, static_error


def run_trade(signal, days, contracts, expiries, mode, spot, listings, get_fit, gap, rate, cost, settlement):
    """Freeze every next-open order at the prior close, then carry the same legs to expiry."""
    signal_spot, signal_close = marks(signal, "close", contracts, spot, listings)
    def future_tau(day):
        return np.array([gap(day, expiry) for expiry in expiries[1:]])

    carry = implied_carry(signal_spot, signal_close[-1], future_tau(signal)[-1], rate)
    provisional = signal_close[0] / signal_close[-1] if mode == MODES[1] else 1.0
    quantity = static = provisional
    holdings = np.zeros(2)
    prior_mark = None
    orders, intervals, diagnostics = [], [], []
    meta = dict(signal=signal, entry=days[0], expiry=expiries[0], mode=mode,
                near=contracts[0], hedge=contracts[1], far=contracts[2])
    cash = np.zeros(3)
    cum_error = np.zeros(2)
    fees = np.zeros(2)

    def accrue(day, period, first, last):
        dynamic, baseline, benchmark, error, static_error = pnl_interval(first, last, holdings, static, quantity)
        cash[:] += [dynamic, baseline, benchmark]
        cum_error[:] += [error, static_error]
        intervals.append({
            **meta, "date": day, "period": period, "held_hedge": holdings[0], "held_far": holdings[1],
            "static_short": static, "benchmark_short": quantity,
            **{f"{label}_{when}": value for when, prices in (("start", first), ("end", last))
               for label, value in zip(("near", "hedge", "far", "synthetic"), prices)},
            "dynamic_gross": dynamic, "static_gross": baseline, "benchmark_gross": benchmark,
            "dynamic_error": error, "static_error": static_error,
            "dynamic_cumulative_error": cum_error[0], "static_cumulative_error": cum_error[1],
            "dynamic_cumulative_gross_marked": cash[0], "static_cumulative_gross_marked": cash[1],
            "benchmark_cumulative_gross_marked": cash[2],
            "dynamic_cumulative_net_marked": cash[0] - fees[0], "static_cumulative_net_marked": cash[1] - fees[1],
        })

    for index, day in enumerate(days):
        sizing_carry, sizing_quantity = carry, quantity
        fit = get_fit(signal)
        params = fit[0]
        tau = future_tau(day)
        desired, loadings, signal_benchmark = target(
            signal_spot, signal_close[1:], tau, params.kappa, carry, quantity, rate
        )
        # A mark at the open is observed only after the order has been determined.
        open_spot, opening = marks(day, "open", contracts, spot, listings)
        if index == 0:
            carry = implied_carry(open_spot, opening[-1], tau[-1], rate)
            quantity = opening[0] / opening[-1] if mode == MODES[1] else 1.0
            near_carry = implied_carry(open_spot, opening[0], gap(day, expiries[0]), rate)
            frozen = MULTIPLIER * opening[0] * (
                np.exp((near_carry - rate) * gap(day, expiries[0]))
                - np.exp((carry - rate) * gap(day, expiries[0]))
            )
            entry = dict(
                near_carry=near_carry, far_carry=carry, carry_spread=near_carry - carry,
                benchmark_short=quantity, static_short=static, static_quantity_mismatch=static - quantity,
                static_open_notional_mismatch=(quantity - static) * opening[-1],
                entry_spot=open_spot, entry_near_price=opening[0], entry_far_price=opening[-1],
                frozen_equal_notional_gross_at_flat_spot=frozen,
            )
        synthetic_open = synthetic(open_spot, carry, tau[-1], rate)
        open_mark = np.r_[opening, synthetic_open]
        if index == 0:
            np.testing.assert_allclose(synthetic_open, opening[-1], rtol=1e-13, atol=0)
        else:
            accrue(day, "close_to_open", prior_mark, open_mark)

        changes = desired - holdings
        holdings = desired
        notionals = opening[1:] * holdings
        lots = np.array([np.abs(changes).sum() + (index == 0), 1 + static if index == 0 else 0])
        trade_fees = MULTIPLIER * cost * lots
        fees += trade_fees
        orders.append({
            **meta, "order_signal": signal, "fill_date": day, "event": "entry" if index == 0 else "rebalance",
            **asdict(params), "training_observations": fit[3],
            "signal_spot": signal_spot, "signal_near": signal_close[0],
            "signal_hedge": signal_close[1], "signal_far": signal_close[2],
            "fill_spot": open_spot, "fill_near": opening[0], "fill_hedge": opening[1], "fill_far": opening[2],
            "target_hedge": holdings[0], "target_far": holdings[1],
            "trade_near": int(index == 0), "trade_hedge": changes[0], "trade_far": changes[1],
            "static_trade_far": -static if index == 0 else 0,
            "hedge_tau": tau[0], "far_tau": tau[1], "hedge_loading": loadings[0], "far_loading": loadings[1],
            "sizing_carry": sizing_carry, "sizing_benchmark_short": sizing_quantity,
            "synthetic_fill_mark": synthetic_open,
            "signal_signed_notional": -signal_benchmark,
            "signal_gross_exposure": MULTIPLIER * np.abs(holdings * signal_close[1:]).sum(),
            "postfill_spot_notional": notionals.sum(), "benchmark_spot_notional": -quantity * synthetic_open,
            "postfill_spot_mismatch": notionals.sum() + quantity * synthetic_open,
            "postfill_spot_delta": notionals.sum() / open_spot,
            "benchmark_spot_delta": -quantity * synthetic_open / open_spot,
            "postfill_carry_sensitivity": -(loadings @ notionals),
            "postfill_gross_exposure": MULTIPLIER * np.abs(notionals).sum(),
            "dynamic_turnover_lots": lots[0], "static_turnover_lots": lots[1],
            "dynamic_cost": trade_fees[0], "static_cost": trade_fees[1],
        })

        last_day = day == expiries[0]
        close_spot, closing = marks(
            day, "close", contracts, spot, listings, settlement if last_day else None
        )
        fixed_close = synthetic(close_spot, carry, tau[-1], rate)
        prior_mark = np.r_[closing, fixed_close]
        accrue(day, "open_to_close", open_mark, prior_mark)
        diagnostics.append({
            **meta, **forecast(fit, signal, day, expiries[1:], closing[1:], close_spot, gap, rate)
        })
        signal, signal_spot, signal_close = day, close_spot, closing

    # The near settles in cash; deferred orders use the selected expiry-day close.
    lots = np.array([np.abs(holdings).sum() + 1, static + 1])
    trade_fees = MULTIPLIER * cost * lots
    fees += trade_fees
    intervals[-1].update(
        dynamic_cumulative_net_marked=cash[0] - fees[0],
        static_cumulative_net_marked=cash[1] - fees[1],
        official_near_settlement=settlement is not None,
    )
    orders.append({
        **meta, "order_signal": days[-2] if len(days) > 1 else meta["signal"], "fill_date": days[-1],
        "event": "expiry_close", "fill_spot": signal_spot, "fill_near": signal_close[0],
        "fill_hedge": signal_close[1], "fill_far": signal_close[2],
        "target_hedge": 0., "target_far": 0., "trade_near": -1, "trade_hedge": -holdings[0],
        "trade_far": -holdings[1], "static_trade_far": static, "postfill_spot_notional": 0.,
        "postfill_gross_exposure": 0., "postfill_carry_sensitivity": 0.,
        "dynamic_turnover_lots": lots[0], "static_turnover_lots": lots[1],
        "dynamic_cost": trade_fees[0], "static_cost": trade_fees[1],
    })
    daily_error = pd.DataFrame(intervals).groupby("date")[["dynamic_error", "static_error"]].sum()
    dynamic_std, static_std = daily_error.std(ddof=0)
    result = {
        **meta, **entry, "opening_spot_mismatch": orders[0]["postfill_spot_mismatch"],
        "opening_carry_sensitivity": orders[0]["postfill_carry_sensitivity"],
        "intervals": len(intervals), "holding_sessions": len(days),
        "near_exit_mark": signal_close[0], "far_exit_mark": signal_close[-1], "spot_exit_mark": signal_spot,
        "dynamic_gross_marked": cash[0], "static_gross_marked": cash[1], "benchmark_gross_marked": cash[2],
        "dynamic_net_marked": cash[0] - fees[0], "static_net_marked": cash[1] - fees[1],
        "dynamic_terminal_error": cum_error[0], "static_terminal_error": cum_error[1],
        "dynamic_daily_error_std": dynamic_std, "static_daily_error_std": static_std,
        "dynamic_turnover_lots": sum(row["dynamic_turnover_lots"] for row in orders),
        "static_turnover_lots": sum(row["static_turnover_lots"] for row in orders),
        "dynamic_cost": fees[0], "static_cost": fees[1],
        "dynamic_gross": cash[0] if settlement is not None else np.nan,
        "static_gross": cash[1] if settlement is not None else np.nan,
        "benchmark_gross": cash[2] if settlement is not None else np.nan,
        "dynamic_net": cash[0] - fees[0] if settlement is not None else np.nan,
        "static_net": cash[1] - fees[1] if settlement is not None else np.nan,
        "settlement_available": settlement is not None,
    }
    return result, orders, intervals, diagnostics

def summarize(trades, intervals, diagnostics):
    """Compare terminal errors on paired cohorts and quantify daily carry innovations."""
    summary = {}
    for mode, group in trades.groupby("mode"):
        errors = group[["dynamic_terminal_error", "static_terminal_error"]]
        daily_errors = intervals.loc[intervals["mode"].eq(mode)].groupby(
            ["entry", "date"]
        )[["dynamic_error", "static_error"]].sum()
        diag = diagnostics.loc[diagnostics["mode"].eq(mode)]
        summary[mode] = {
            "cohorts": len(group), "official_settlements": int(group["settlement_available"].sum()),
            "gross_terminal_rmse_yuan": errors.pow(2).mean().pow(0.5).to_dict(),
            "gross_terminal_mae_yuan": errors.abs().mean().to_dict(),
            "daily_error_std_yuan": daily_errors.std(ddof=0).to_dict(),
            "daily_hedge_closer_count": int(errors.iloc[:, 0].abs().lt(errors.iloc[:, 1].abs()).sum()),
            "mean_total_turnover_lots": group[["dynamic_turnover_lots", "static_turnover_lots"]].mean().to_dict(),
            "mean_total_cost_yuan": group[["dynamic_cost", "static_cost"]].mean().to_dict(),
            "mean_open_spot_mismatch_abs_points": group["opening_spot_mismatch"].abs().mean(),
            "mean_static_open_quantity_mismatch_abs": group["static_quantity_mismatch"].abs().mean(),
            "mean_model_shared_variance_fraction": diag[
                ["hedge_model_shared_share", "far_model_shared_share"]
            ].mean().to_dict(),
            "realized_projected_shared_innovation_fraction": (
                1 - diag["realized_orthogonal_energy"].sum() / diag["innovation_energy"].sum()
                if diag["innovation_energy"].sum() > 0 else None
            ),
            "innovation_correlation": (
                diag["hedge_innovation"].corr(diag["far_innovation"])
                if diag[["hedge_innovation", "far_innovation"]].nunique().gt(1).all() else None
            ),
            "relative_carry_residual_rmse_bp": (
                10_000 * diag[["hedge_relative_residual", "far_relative_residual"]].pow(2).mean().pow(0.5)
            ).to_dict(),
        }
    return summary


def formula_checks(rate):
    """Verify the frozen-yield sign and identical-quantity static replication."""
    initial_spot = 6200.
    near_carry, far_carry, horizon, far_tau = 0.15, 0.05, 0.08, 0.50
    initial_near = synthetic(initial_spot, near_carry, horizon, rate)
    initial_far = synthetic(initial_spot, far_carry, far_tau, rate)
    quantity = initial_near / initial_far
    spot = np.array([initial_spot, 6280., 6120.])
    time = np.array([0., horizon / 2, horizon])
    near = spot * np.exp((rate - near_carry) * (horizon - time))
    far = spot * np.exp((rate - far_carry) * (far_tau - time))
    fixed = synthetic(spot, implied_carry(initial_spot, initial_far, far_tau, rate), far_tau - time, rate)
    marks = np.column_stack((near, far, far, fixed))
    comparison = [pnl_interval(a, b, np.array([0., -quantity]), quantity, quantity)
                  for a, b in zip(marks[:-1], marks[1:])]
    errors = np.array(comparison)[:, 3:]
    np.testing.assert_allclose(errors, 0., atol=1e-8)
    benchmark = np.array(comparison)[:, 2].sum()
    closed_form = MULTIPLIER * initial_near * spot[-1] / initial_spot * (
        np.exp((near_carry - rate) * horizon) - np.exp((far_carry - rate) * horizon)
    )
    np.testing.assert_allclose(benchmark, closed_form, atol=1e-8)
    if benchmark <= 0:
        raise AssertionError("Frozen equal-notional carry spread must produce positive gross P&L")
    return {"frozen_equal_notional_gross_yuan": benchmark, "frozen_static_max_error_yuan": np.abs(errors).max()}


def run(data_dir, settlement_path, output, warmup=244, cost=0.2, through=None):
    """Run the two conventions over the same expiry cohorts and write an audit trail."""
    if warmup < 20 or not np.isfinite(cost) or cost < 0:
        raise ValueError("Use at least 20 warmup sessions and a finite nonnegative execution cost.")
    config = state.load_config(market.RESEARCH / "config.yaml")
    if state.is_holiday is None:
        raise RuntimeError("Install chinesecalendar to use the project's exchange calendar.")
    gap = lru_cache(maxsize=None)(state.session_gap(config))
    rate = config["data"]["risk_free_rate"]
    closures = tuple(pd.Timestamp(day).date() for day in config["calendar"]["special_exchange_closures"])
    with market.update_lock(data_dir):
        spot_raw, futures = state.read_raw(data_dir)
    last_raw = max(spot_raw["date"].max(), futures["date"].max()).date()
    end = last_raw if through is None else min(last_raw, through)
    sessions = [day.date() for day in pd.date_range(market.START, end)
                if is_trading_session(day.date(), closures)]
    panel_dates = sessions
    if config["quality"].get("exclude_stale", False) or futures.groupby("contract")["expiry"].nunique().gt(1).any():
        panel_dates = None  # Prospective quality decisions must be rebuilt inside each prefix.
    panel = training_panel(spot_raw, futures, panel_dates, config) if panel_dates else None
    spot = spot_raw.assign(date=lambda frame: frame["date"].dt.date).set_index("date")
    listings = records_by_day(futures)
    settlements = read_settlements(settlement_path)

    @lru_cache(maxsize=None)
    def fit(day):
        sample = panel if panel is not None else training_panel(
            spot_raw, futures.loc[futures["date"].le(pd.Timestamp(day))],
            [session for session in sessions if session <= day], config,
        )
        return calibration(sample, day, gap, config["estimation"])

    trades, orders, intervals, diagnostics, issues = [], [], [], [], []
    for i in range(max(warmup - 1, 1), len(sessions)):
        signal = sessions[i]
        expected = market.expected_contracts(signal)
        if expected[0] == market.expected_contracts(sessions[i - 1])[0]:
            continue
        expiry = market.expiry(expected[0])
        issue = {"signal": signal, "near": expected[0], "expiry": expiry}
        if expiry > end:
            issues.append({**issue, "status": "incomplete_cohort", "reason": "History ends before expiry"})
            continue
        listed = listings.get(signal, pd.DataFrame())
        observed = listed.index.tolist() if "expiry" in listed else []
        if not set(expected).issubset(observed):
            issues.append({**issue, "status": "skipped", "reason": "Incomplete signal-close listings"})
            continue
        eligible = listed.loc[listed["expiry"].ge(pd.Timestamp(signal))]
        contracts = (eligible.index[0], *eligible.index[-2:])
        expiries = tuple(day.date() for day in eligible.loc[list(contracts), "expiry"])
        days = [day for day in sessions[i + 1:] if day <= expiries[0]]
        if len(set(contracts)) != 3 or not days or days[0] >= expiries[0]:
            issues.append({**issue, "status": "skipped", "reason": "No valid pre-expiry entry for three distinct contracts"})
            continue
        settlement = settlements.get((contracts[0], expiries[0]), {})
        if not settlement:
            issues.append({**issue, "status": "settlement_proxy", "reason": "Official near settlement missing"})
        try:
            cohort = [
                run_trade(signal, days, contracts, expiries, mode, spot, listings, fit, gap, rate, cost,
                          settlement.get("settlement"))
                for mode in MODES
            ]
        except (ValueError, RuntimeError) as error:
            issues.append({**issue, "status": "skipped", "reason": str(error)})
            continue
        for trade, trade_orders, trade_intervals, trade_diagnostics in cohort:
            trades.append({**trade, "settlement_source": settlement.get("source", "near daily close proxy")})
            orders.extend(trade_orders)
            intervals.extend(trade_intervals)
            diagnostics.extend(trade_diagnostics)

    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(issues, columns=["signal", "near", "expiry", "status", "reason"]).to_csv(
        output / "issues.csv", index=False
    )
    if not trades:
        raise ValueError(f"No paired expiry cohorts completed. See {output / 'issues.csv'}.")
    trades, orders, intervals, diagnostics = map(pd.DataFrame, (trades, orders, intervals, diagnostics))
    for name, frame in (("trades", trades), ("orders", orders), ("intervals", intervals),
                        ("carry_diagnostics", diagnostics)):
        frame.to_csv(output / f"{name}.csv", index=False)
    summary = {
        "through": str(end), "warmup_sessions": warmup, "execution_cost_points": cost,
        "formula_checks": formula_checks(rate), "comparisons": summarize(trades, intervals, diagnostics),
        "issue_counts": pd.Series([issue["status"] for issue in issues]).value_counts().to_dict(),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main():
    """Use the local market snapshot by default without fetching data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=market.WORKFLOW / "data")
    parser.add_argument("--settlements", type=Path, default=HERE / "data" / "expiry_settlements.csv")
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    parser.add_argument("--warmup", type=int, default=244)
    parser.add_argument("--cost-points", type=float, default=0.2)
    parser.add_argument("--through", type=pd.Timestamp)
    args = parser.parse_args()
    through = args.through.date() if args.through is not None else None
    print(json.dumps(run(args.data_dir, args.settlements, args.output, args.warmup, args.cost_points, through), indent=2))


if __name__ == "__main__":
    main()
