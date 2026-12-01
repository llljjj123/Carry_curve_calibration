"""Replay the saved next-open policies with a minimum first-quarter expiry gap."""

from pathlib import Path

import numpy as np
import pandas as pd
from plotly.subplots import make_subplots

from carry_hedge_workflow import backtest_plotly
from roll_exam import july_delay, study
from carry_hedge_workflow.far_selection import select_far

BASE, RISK = study.baseline, study.risks
OUTPUT = study.OUTPUT / "quarter_gap"
LABELS = {**RISK.LABELS, "entry_locked": "Entry-locked naked near"}


def choices(signals, bars, config):
    """Audit every requested choice from its signal-close quote panel alone."""
    closures = config["calendar"]["special_exchange_closures"]
    return pd.DataFrame([
        {
            "signal_date": row.signal_date, "execution_date": row.execution_date,
            "near_contract": row.near_contract, "original_far": row.far_contract, "signal_kappa": row.kappa,
            "near_roll": row.near_roll, **select_far(row.near_contract, bars[row.signal_date], closures),
        }
        for row in signals.itertuples(index=False)
    ])


def replay(signals, bars, config, bands, cost, selected=None):
    """Set orders at the signal close and stop before a missing required interval."""
    previous = {name: {} for name in RISK.STRATEGIES}
    prior_pair = None
    decisions, fills_ledger, issues = [], [], []
    for row in signals.itertuples(index=False):
        close = bars[row.signal_date]
        day = row.execution_date
        if selected is None:
            order = BASE.signal_order(close, day, row.kappa, config)
        else:
            choice = selected.loc[day]
            if not choice.selected_quoted:
                issues.append({"signal_date": row.signal_date, "execution_date": day,
                               "reason": f"Required selected far {choice.selected_far} has no valid signal close."})
                break
            order = july_delay.build_order(close, (row.near_contract, choice.selected_far), row, config["calendar"])
        pair = order.near, order.far
        old_codes = {code for lots in previous.values() for code, quantity in lots.items() if quantity}
        codes = old_codes | set(pair)
        if not codes.issubset(close.index):
            issues.append({"signal_date": row.signal_date, "execution_date": day,
                           "reason": f"Missing required signal closes for {sorted(codes - set(close.index))}."})
            break
        maturities, loadings = RISK.quote_risks(close, codes, day, row.kappa, config["calendar"])
        orders, day_rows = RISK.decide_orders(row, order, previous, prior_pair, close.close.to_dict(), loadings, maturities, bands)
        fills = bars.get(day)
        problem = "Missing execution session." if fills is None else BASE.execution_prices(close, fills, codes)
        if problem:
            issues.append({"signal_date": row.signal_date, "execution_date": day, "reason": problem})
            break
        open_prices = fills.open.to_dict()
        fn = order.closes[0]
        for decision in day_rows:
            name = decision["strategy"]
            exposure = RISK.measure(orders[name], open_prices, loadings, maturities, *pair)
            decision.update(RISK.exposure_columns("fill", exposure, bands, name == "capped"))
            for kind in RISK.CONSTRAINTS:
                decision[f"open_only_{kind}_breach"] = decision[f"fill_{kind}_breach"] and not decision[f"planned_{kind}_breach"]
            decision["planned_gross_multiple"] = sum(abs(q * close.at[code, "close"]) for code, q in orders[name].items()) / (study.ORIGINAL * fn)
            decision["fill_gross_multiple"] = sum(abs(q * open_prices[code]) for code, q in orders[name].items()) / (study.ORIGINAL * open_prices[order.near])
            decision["near_roll"] = prior_pair is not None and prior_pair[0] != order.near
            decision["far_roll"] = name != "naked" and prior_pair is not None and prior_pair[1] != order.far
        decisions.extend(day_rows)
        fills_ledger.extend(BASE.attribute_day(row.signal_date, day, previous, orders, close, fills, cost))
        previous, prior_pair = orders, pair
    coverage = pd.DataFrame(issues, columns=["signal_date", "execution_date", "reason"])
    if not decisions:
        return pd.DataFrame(), pd.DataFrame(), coverage
    ledger = pd.DataFrame(fills_ledger)
    keys = ["execution_date", "strategy"]
    daily = pd.DataFrame(decisions).merge(ledger.groupby(keys)[list(RISK.PERFORMANCE)].sum().reset_index(),
                                         on=keys, validate="one_to_one")
    return daily, ledger, coverage


def check_original(daily, contracts, saved_daily, saved_contracts):
    """Compare the old-selector replay against every saved policy decision and fill."""
    key = ["execution_date", "strategy"]
    fields = [field for field in daily if field in saved_daily]
    pd.testing.assert_frame_equal(
        daily[fields].sort_values(key).reset_index(drop=True),
        saved_daily[fields].sort_values(key).reset_index(drop=True), check_dtype=False, atol=1e-8, rtol=0,
    )
    key += ["contract"]
    pd.testing.assert_frame_equal(
        contracts.sort_values(key).reset_index(drop=True),
        saved_contracts[list(contracts)].sort_values(key).reset_index(drop=True), check_dtype=False, check_exact=True,
    )


def performance(old, new, locked):
    """Report paired financial and risk results on one matched execution horizon."""
    dates = sorted(set(new.execution_date) & set(locked.execution_date))
    results = []
    paired = []
    locked = locked.loc[locked.execution_date.isin(dates)]
    by_date = locked.set_index("execution_date").net_pnl_rmb
    for label, source in (("original", old), ("gap_rule", new)):
        live = source.loc[source.execution_date.isin(dates)]
        frame = pd.concat([live, locked], ignore_index=True)
        frame["net_vs_locked_rmb"] = frame.net_pnl_rmb - frame.execution_date.map(by_date)
        for field in ("net_pnl_rmb", "net_vs_locked_rmb"):
            frame[f"cumulative_{field}"] = frame.groupby("strategy")[field].cumsum()
        paired.append(frame.assign(selector=label))
        for strategy, rows in frame.groupby("strategy"):
            reference = strategy == "entry_locked"
            rolls = rows.loc[rows.near_roll.eq(True)] if not reference else rows.iloc[:0]
            results.append({
                "selector": label, "strategy": strategy, "sessions": len(rows),
                **rows[list(RISK.PERFORMANCE)].sum().to_dict(),
                "net_vs_locked_rmb": rows.net_vs_locked_rmb.sum(),
                "tracking_error_rmb": rows.net_vs_locked_rmb.std(ddof=1) if not reference else np.nan,
                "worst_daily_vs_locked_rmb": rows.net_vs_locked_rmb.min() if not reference else np.nan,
                "near_rolls": len(rolls) if not reference else int(rows.near_contract.ne(rows.near_contract.shift()).sum() - 1),
                "far_rolls": rows.far_roll.sum() if not reference else np.nan,
                "mean_abs_common_at_roll_rmb": rolls.planned_common_stress_rmb.abs().mean(),
                "mean_far_stress_at_roll_rmb": rolls.planned_far_stress_loss_rmb.mean(),
                "mean_gross_multiple_at_roll": rolls.planned_gross_multiple.mean(),
                "max_gross_multiple_at_roll": rolls.planned_gross_multiple.max(),
                "mean_abs_fill_spot_error_pct": rows.fill_spot_error_fraction.abs().mean() * 100,
                "planned_common_breaches": rows.planned_common_breach.sum() if not reference else np.nan,
                "fill_common_breaches": rows.fill_common_breach.sum() if not reference else np.nan,
                "open_only_far_breaches": rows.open_only_far_breach.sum() if not reference else np.nan,
            })
    audit = pd.concat(paired, ignore_index=True)
    original_net = audit.loc[audit.selector.eq("original")].set_index(["strategy", "execution_date"]).net_pnl_rmb
    audit["net_vs_original_rule_rmb"] = audit.net_pnl_rmb - pd.MultiIndex.from_frame(
        audit[["strategy", "execution_date"]]
    ).map(original_net)
    table = pd.DataFrame(results)
    metrics = table.select_dtypes(include="number").columns
    original, gap = (table.loc[table.selector.eq(name)].set_index("strategy") for name in ("original", "gap_rule"))
    return audit, table, (gap[metrics] - original[metrics]).reset_index()


def chart(daily, selector="gap_rule"):
    """Show net P&L and matched differences against entry-locked naked near."""
    subset = daily.loc[daily.selector.eq(selector)]
    figure = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           subplot_titles=("Cumulative net P&L", "Net P&L difference versus entry-locked"))
    for (strategy, rows), color in zip(subset.groupby("strategy", sort=False),
                                       ("#245997", "#db7c14", "#18865b", "#c34649", "#7557a4"), strict=True):
        for row, field in enumerate(("cumulative_net_pnl_rmb", "cumulative_net_vs_locked_rmb"), 1):
            figure.add_scatter(x=pd.to_datetime(rows.execution_date), y=rows[field] / 1e6, mode="lines",
                               name=LABELS[strategy], legendgroup=strategy, showlegend=row == 1, line_color=color,
                               hovertemplate="%{y:.3f} RMB million<extra>%{fullData.name}</extra>", row=row, col=1)
    figure.update_yaxes(title_text="RMB million")
    figure.update_xaxes(title_text="Execution session", row=2, col=1)
    return backtest_plotly.format_figure(figure, height=690)


def run(output=OUTPUT):
    """Read saved quotes and ledgers, replay both rules, and save matched comparisons."""
    output.mkdir(parents=True, exist_ok=True)
    options = {"parse_dates": ["signal_date", "execution_date"], "float_precision": "round_trip"}
    signals = pd.read_csv(BASE.OUTPUT / "daily_ledger.csv", **options)
    saved_daily = pd.read_csv(RISK.OUTPUT / "daily_ledger.csv", **options)
    saved_contracts = pd.read_csv(RISK.OUTPUT / "contract_ledger.csv", **options)
    for frame in (signals, saved_daily, saved_contracts):
        for field in ("signal_date", "execution_date"):
            frame[field] = frame[field].dt.date
    settings = pd.read_csv(RISK.OUTPUT / "settings.csv").set_index("setting").value
    bands = RISK.Bands(*(settings[name] for name in ("common", "far", "spot")))
    config = BASE.history.state.load_config(BASE.market.RESEARCH / "config.yaml")
    spot, futures = BASE.history.state.read_raw(BASE.market.WORKFLOW / "data")
    bars = {day.date(): rows.set_index("contract") for day, rows in futures.groupby("date")}
    selection = choices(signals, bars, config)
    old, old_contracts, old_issue = replay(signals, bars, config, bands, settings["one_way_cost_points"])
    if not old_issue.empty:
        raise ValueError("Cannot replay the saved original strategy sample.")
    check_original(old, old_contracts, saved_daily.loc[saved_daily.strategy.isin(RISK.STRATEGIES)],
                   saved_contracts.loc[saved_contracts.strategy.isin(RISK.STRATEGIES)])
    new, new_contracts, coverage = replay(signals, bars, config, bands, settings["one_way_cost_points"],
                                          selection.set_index("execution_date"))
    if new.empty:
        for name, table in {"selection": selection, "coverage_issues": coverage}.items():
            BASE.market.write_csv(table, output / f"{name}.csv")
        raise ValueError("No matched executions. See selection.csv and coverage_issues.csv.")
    locked, locked_contracts, _, _, mark_issues = RISK.add_fixed_carry(
        signals, pd.DataFrame(), new, new_contracts, spot, futures, config, "entry_locked",
    )
    dates = set(new.execution_date) & set(locked.execution_date)
    if not dates:
        BASE.market.write_csv(selection, output / "selection.csv")
        BASE.market.write_csv(pd.concat([coverage, pd.DataFrame(mark_issues)], ignore_index=True), output / "coverage_issues.csv")
        raise ValueError("No executions matched the entry-locked benchmark.")
    for actual, replayed in (
        (saved_contracts, new_contracts.loc[new_contracts.strategy.eq("naked")]),
        (saved_contracts, locked_contracts),
    ):
        comparator = replayed.strategy.iloc[0]
        reference = actual.loc[actual.strategy.eq(comparator) & actual.execution_date.isin(replayed.execution_date)]
        pd.testing.assert_frame_equal(replayed.reset_index(drop=True), reference[list(replayed)].reset_index(drop=True),
                                      check_dtype=False, check_exact=True)
    daily, summary, paired = performance(old, new, locked)
    hedge = new.loc[new.strategy.eq("hedged") & new.execution_date.isin(dates)]
    diagnostic_input = signals.drop(columns=["far_contract", "near_roll", "far_roll"]).merge(
        hedge[["execution_date", "far_contract", "near_roll", "far_roll"]], on="execution_date", validate="one_to_one",
    )
    diagnostic, diagnostic_summary = RISK.far_diagnostic(diagnostic_input, spot, futures, config)
    combined_contracts = pd.concat([
        pd.concat([frame.loc[frame.execution_date.isin(dates)], locked_contracts], ignore_index=True).assign(selector=name)
        for name, frame in (("original", old_contracts), ("gap_rule", new_contracts))
    ], ignore_index=True)
    tables = {
        "selection": selection.assign(matched=selection.execution_date.isin(dates)), "daily_ledger": daily,
        "contract_ledger": combined_contracts, "summary": summary, "paired_summary": paired,
        "coverage_issues": pd.concat([coverage, pd.DataFrame(mark_issues)], ignore_index=True),
        "far_yield_diagnostic": diagnostic, "far_yield_summary": diagnostic_summary,
    }
    for name, table in tables.items():
        BASE.market.write_csv(table, output / f"{name}.csv")
    return tables
