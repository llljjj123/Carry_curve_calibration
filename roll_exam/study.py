"""Audit historical IM near rolls using the saved next-open and risk-band ledgers."""

from pathlib import Path

import numpy as np
import pandas as pd

from carry_hedge_workflow import backtest_next_open as baseline
from carry_hedge_workflow.PnL_optimize import risk_band_backtest as risks
from im_ou_carry.kalman import maturity_loading

OUTPUT = Path(__file__).resolve().parent / "outputs"
POLICIES = ("naked", "hedged", "capped")
GROUPS = ("Under 2×", "2× to under 3×", "At least 3×")
FIELDS = ("overnight_pnl_rmb", "intraday_pnl_rmb", "cost_rmb", "net_pnl_rmb")
MULTIPLIER = baseline.MULTIPLIER
ORIGINAL = baseline.ORIGINAL_LOTS


def group_size(lots):
    """Classify ex-ante near leverage using economically interpretable fixed thresholds."""
    return GROUPS[0 if lots < 2 * ORIGINAL else 1 if lots < 3 * ORIGINAL else 2]


def pair_details(pair, bars, execution, kappa, calendar):
    """Compute both theoretical lots on the same signal close and execution maturity clock."""
    prices = bars.loc[list(pair), "close"].to_numpy()
    expiries = bars.loc[list(pair), "expiry"].tolist()
    sessions = [baseline.trading_days_between(execution, d, calendar["special_exchange_closures"]) for d in expiries]
    tau = np.array(sessions) / calendar["periods_per_year"]
    loadings = maturity_loading(kappa, tau) * tau
    theoretical, _ = baseline.size_hedge.exposure_tables(prices, loadings, ORIGINAL, (0, 0))
    return {
        f"{leg}_{field}": value for i, leg in enumerate(("near", "far")) for field, value in {
            "contract": pair[i], "expiry": expiries[i].date(), "remaining_sessions": sessions[i],
            "signal_close": prices[i], "loading_years": loadings[i], "full_theoretical_lots": theoretical.iloc[i]["Theoretical target"],
        }.items()
    }


def exposure(holdings, pair):
    """Evaluate signed old or new lots at the signal close, using execution-date loadings."""
    near, far = (holdings.get(pair[f"{leg}_contract"], 0) for leg in ("near", "far"))
    fn, ff = pair["near_signal_close"], pair["far_signal_close"]
    bn, bf = pair["near_loading_years"], pair["far_loading_years"]
    return {
        "near_lots": near, "far_lots": far, "near_overlay_lots": near - ORIGINAL, "far_overlay_lots": far,
        "gross_notional_multiple": (abs(near * fn) + abs(far * ff)) / (ORIGINAL * fn),
        "near_down_10_rmb": -10 * near * MULTIPLIER,
        "near_down_10_vs_naked_rmb": -10 * (near - ORIGINAL) * MULTIPLIER,
        "common_plus_1pp_rmb": -0.01 * MULTIPLIER * (near * fn * bn + far * ff * bf),
    }


def roll_audit(signals, contracts, marks, config):
    """Build a contract-selection audit and roll-day position, stress and P&L rows."""
    quotes = {dt: frame.set_index("contract") for dt, frame in marks.groupby("date")}
    fills = dict(tuple(contracts.groupby("execution_date")))
    dates = signals["execution_date"]
    rolls, positions, details = [], [], []
    for i in np.flatnonzero(signals.near_roll):
        row, prior = signals.iloc[i], signals.iloc[i - 1]
        day = row.execution_date
        old_codes = (prior.near_contract, prior.far_contract)
        new_codes = (row.near_contract, row.far_contract)
        calendar = config["calendar"]
        if baseline.trading_days_between(row.signal_date, day, calendar["special_exchange_closures"]) != 1:
            raise ValueError(f"Roll on {day.date()} does not follow its signal by one exchange session.")
        old = pair_details(old_codes, quotes[row.signal_date], day, row.kappa, calendar)
        new = pair_details(new_codes, quotes[row.signal_date], day, row.kappa, calendar)
        np.testing.assert_allclose(
            [new["near_loading_years"], new["far_loading_years"], new["near_full_theoretical_lots"], new["far_full_theoretical_lots"]],
            [row.near_loading, row.far_loading, row.hedged_near_theoretical, row.hedged_far_theoretical], rtol=0, atol=1e-10,
        )
        if old["near_remaining_sessions"] != baseline.ROLL_SESSIONS or old_codes[0] == new_codes[0]:
            raise ValueError(f"Saved near roll timing mismatch on {day.date()}.")
        group = group_size(new["near_full_theoretical_lots"])
        rolls.append({
            "roll_date": day, "signal_date": row.signal_date, "prior_position_signal_date": prior.signal_date,
            "signal_kappa": row.kappa, "size_group": group,
            "new_full_near_multiple": new["near_full_theoretical_lots"] / ORIGINAL,
            **{f"old_{key}": value for key, value in old.items()},
            **{f"new_{key}": value for key, value in new.items()},
        })
        roll_fills = fills[day]
        naked = roll_fills.loc[roll_fills.strategy.eq("naked"), list(FIELDS)].sum()
        for strategy in POLICIES:
            frame = roll_fills.loc[roll_fills.strategy.eq(strategy)].set_index("contract")
            previous = fills[dates.iloc[i - 1]].loc[lambda f: f.strategy.eq(strategy)].set_index("contract")
            held_prior = previous.new_holdings[previous.new_holdings.ne(0)].to_dict()
            held_old = frame.old_holdings[frame.old_holdings.ne(0)].to_dict()
            held_new = frame.new_holdings[frame.new_holdings.ne(0)].to_dict()
            if held_old != held_prior or set(held_old) - set(old_codes) or set(held_new) - set(new_codes):
                raise ValueError(f"Holdings fail the roll bridge for {strategy} on {day.date()}.")
            cash = frame[list(FIELDS)].sum()
            delta = cash - naked
            np.testing.assert_allclose(delta.net_pnl_rmb, delta.overnight_pnl_rmb + delta.intraday_pnl_rmb - delta.cost_rmb,
                                       atol=1e-6, rtol=0)
            positions.append({
                "roll_date": day, "signal_date": row.signal_date, "size_group": group, "strategy": strategy,
                **{f"pre_{key}": value for key, value in exposure(held_old, old).items()},
                **{f"post_{key}": value for key, value in exposure(held_new, new).items()},
                **{f"roll_{key}": value for key, value in cash.items()},
                **{f"vs_naked_{key}": value for key, value in delta.items()},
            })
            details.append(frame.reset_index().assign(
                old_role=frame.index.map(dict(zip(old_codes, ("near", "far")))),
                new_role=frame.index.map(dict(zip(new_codes, ("near", "far")))),
            ))
    return pd.DataFrame(rolls), pd.DataFrame(positions), pd.concat(details, ignore_index=True)


def windows(rolls, daily):
    """Use disjoint roll intervals and split full-day from post-fill P&L measures."""
    data = daily.pivot(index="execution_date", columns="strategy", values=list(FIELDS)).sort_index()
    benchmark = data["net_pnl_rmb"]["entry_locked"]
    rows = []
    dates = rolls.roll_date.tolist()
    for i, roll in enumerate(rolls.itertuples(index=False)):
        stop = dates[i + 1] if i + 1 < len(dates) else None
        spell = data.loc[data.index >= roll.roll_date]
        if stop is not None:
            spell = spell.loc[spell.index < stop]
        for name, pane in (("Roll day", spell.iloc[:1]), ("First 5 executions", spell.iloc[:5]), ("Roll holding period", spell)):
            matched = pane.loc[pane["net_pnl_rmb"][[*POLICIES, "entry_locked"]].notna().all(axis=1)]
            for strategy in POLICIES:
                relative = matched["net_pnl_rmb"][strategy] - benchmark.reindex(matched.index)
                postfill = relative.copy()
                if roll.roll_date in postfill.index:
                    postfill.at[roll.roll_date] -= (
                        matched["overnight_pnl_rmb"][strategy].at[roll.roll_date]
                        - matched["overnight_pnl_rmb"]["entry_locked"].at[roll.roll_date]
                    )
                # The outgoing spell owns the overnight move to the following roll open.
                terminal = name == "Roll holding period" and stop is not None and pd.notna(benchmark.at[stop])
                if terminal and not postfill.empty:
                    terminal_move = data["overnight_pnl_rmb"][strategy].at[stop] - data["overnight_pnl_rmb"]["entry_locked"].at[stop]
                    postfill.iloc[-1] += terminal_move
                else:
                    terminal_move = 0.0
                for dt, amount in relative.items():
                    end_of_spell = terminal and dt == postfill.index[-1]
                    rows.append({
                        "roll_date": roll.roll_date, "execution_date": dt, "strategy": strategy, "size_group": roll.size_group,
                        "horizon": name, "observed_horizon_sessions": len(pane), "matched_horizon_sessions": len(matched),
                        "cash_mark_date": stop if end_of_spell else dt,
                        "ends_at_roll_open": bool(end_of_spell),
                        "terminal_overnight_difference_rmb": terminal_move if end_of_spell else 0.0,
                        "right_censored": (name == "Roll holding period" and not terminal) or (
                            name == "First 5 executions" and len(pane) < 5
                        ),
                        "net_difference_full_day_rmb": amount, "net_difference_postfill_rmb": postfill.at[dt],
                        "incremental_cost_rmb": matched["cost_rmb"][strategy].at[dt] - matched["cost_rmb"]["entry_locked"].at[dt],
                    })
    result = pd.DataFrame(rows)
    if result.loc[result.horizon.eq("Roll holding period"), ["strategy", "execution_date"]].duplicated().any():
        raise ValueError("Roll holding periods overlap.")
    return result


def summarize(window_rows, positions):
    """Report horizons individually and pool comparable daily tracking errors by roll-size group."""
    horizons = []
    groups = []
    for name, frame in (("full_day", window_rows), ("postfill", window_rows)):
        selected = frame.loc[frame.horizon.eq("Roll day")] if name == "full_day" else frame.loc[~frame.horizon.eq("Roll day")]
        for field, outputs, keys in (
            (f"net_difference_{name}_rmb", horizons, ["horizon", "size_group", "strategy", "roll_date"]),
            (f"net_difference_{name}_rmb", groups, ["horizon", "size_group", "strategy"]),
        ):
            for key, rows in selected.groupby(keys, sort=False):
                exposure_rows = positions.loc[
                    positions.strategy.eq(key[2]) & positions.roll_date.isin(rows.roll_date)
                ]
                outputs.append({
                    **dict(zip(keys, key)), "timing_basis": name, "rolls": rows.roll_date.nunique(),
                    "sessions": len(rows), "right_censored_rolls": rows.loc[rows.right_censored, "roll_date"].nunique(),
                    "net_difference_rmb": rows[field].sum(), "daily_tracking_error_rmb": rows[field].std(ddof=1),
                    "worst_daily_difference_rmb": rows[field].min(),
                    "worst_horizon_difference_rmb": rows.groupby("roll_date")[field].sum().min(),
                    "incremental_cost_rmb": rows.incremental_cost_rmb.sum(),
                    "mean_post_gross_multiple": exposure_rows.post_gross_notional_multiple.mean(),
                    "worst_post_near_shock_vs_naked_rmb": exposure_rows.post_near_down_10_vs_naked_rmb.min(),
                    "mean_abs_post_common_rmb": exposure_rows.post_common_plus_1pp_rmb.abs().mean(),
                })
    return pd.DataFrame(horizons), pd.DataFrame(groups)


def run(output=OUTPUT):
    """Read saved inputs and write only the new roll examination artifacts."""
    signals = pd.read_csv(baseline.OUTPUT / "daily_ledger.csv", parse_dates=["execution_date", "signal_date"], float_precision="round_trip")
    daily = pd.read_csv(risks.OUTPUT / "daily_ledger.csv", parse_dates=["execution_date"], float_precision="round_trip")
    contracts = pd.read_csv(risks.OUTPUT / "contract_ledger.csv", parse_dates=["execution_date"], float_precision="round_trip")
    daily = daily.loc[daily.strategy.isin((*POLICIES, "entry_locked"))]
    contracts = contracts.loc[contracts.strategy.isin(POLICIES)]
    expected = pd.Index(signals.execution_date)
    for _, frame in daily.loc[daily.strategy.isin(POLICIES)].groupby("strategy"):
        if not frame.execution_date.reset_index(drop=True).equals(expected.to_series(index=range(len(expected)))):
            raise ValueError("The policy and next-open ledgers have different execution calendars.")
    _, futures = baseline.history.state.read_raw(baseline.market.WORKFLOW / "data")
    config = baseline.history.state.load_config(baseline.market.RESEARCH / "config.yaml")
    rolls, positions, details = roll_audit(signals, contracts, futures, config)
    window_rows = windows(rolls, daily)
    horizons, groups = summarize(window_rows, positions)
    output.mkdir(parents=True, exist_ok=True)
    tables = {"rolls": rolls, "roll_policy": positions, "roll_contracts": details, "window_daily": window_rows,
              "horizon_summary": horizons, "group_summary": groups}
    for name, table in tables.items():
        baseline.market.write_csv(table, output / f"{name}.csv")
    return tables
