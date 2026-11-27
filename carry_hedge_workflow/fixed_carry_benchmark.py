"""Mark the actual naked IM positions at a fixed hypothetical carry."""

import numpy as np
import pandas as pd

from im_ou_carry.calendar import trading_days_between

DEFAULT_CARRY = 0.10
PNL_FIELDS = ("overnight_pnl_rmb", "intraday_pnl_rmb", "gross_pnl_rmb", "cost_rmb", "net_pnl_rmb", "turnover_lots")


def price(spot, sessions, financing, carry, periods):
    """Mark the spot-linked synthetic contract at its own remaining maturity."""
    return spot * np.exp((financing - carry) * sessions / periods)


def mark_benchmark(contracts, spot, futures, config, carry, multiplier):
    """Reuse each actual naked contract row and stop at the first unavailable mark."""
    audit = contracts.loc[contracts["strategy"].eq("naked"), [
        "signal_date", "execution_date", "contract", "old_holdings", "new_holdings",
        "trade_lots", "turnover_lots", "cost_rmb",
    ]].copy()
    locked = carry is None
    if locked:
        audit["actual_execution_open"] = contracts.loc[audit.index, "fill_open"]
        entry = audit.old_holdings.eq(0) & audit.new_holdings.gt(0)
    marks = spot.assign(date=spot["date"].dt.date).set_index("date")
    for name, dates, field in (
        ("signal_spot_close", "signal_date", "close"),
        ("execution_spot_open", "execution_date", "open"),
        ("execution_spot_close", "execution_date", "close"),
    ):
        audit[name] = audit[dates].map(marks[field])
    issues = []
    for name in ("signal_spot_close", "execution_spot_open", "execution_spot_close"):
        required = True
        if locked and name == "signal_spot_close":
            required = audit.old_holdings.gt(0)
        if locked and name == "execution_spot_close":
            required = audit.new_holdings.gt(0)
        invalid = audit.loc[required & (~np.isfinite(audit[name]) | audit[name].le(0)), "execution_date"].unique()
        kind = "entry_locked_missing_index_mark" if locked else "synthetic_missing_index_mark"
        issues.extend({"date": day, "kind": kind, "detail": name} for day in invalid)

    expiries = futures.assign(date=futures["date"].dt.date).set_index(["date", "contract"])["expiry"]
    for day in ("signal_date", "execution_date"):
        keys = pd.MultiIndex.from_frame(audit[[day, "contract"]])
        audit[f"{day}_expiry"] = expiries.reindex(keys).to_numpy()
    if audit["execution_date_expiry"].isna().any() or not audit["execution_date_expiry"].equals(audit["signal_date_expiry"]):
        raise ValueError("Synthetic audit could not match the actual naked contract expiry on both mark dates.")
    audit = audit.rename(columns={"execution_date_expiry": "expiry"}).drop(columns="signal_date_expiry")
    calendar = config["calendar"]
    for name in ("signal", "execution"):
        audit[f"{name}_sessions_to_expiry"] = [
            trading_days_between(day, expiry, calendar["special_exchange_closures"])
            for day, expiry in zip(audit[f"{name}_date"], audit["expiry"], strict=True)
        ]
    financing = config["data"]["risk_free_rate"]
    audit["financing_rate"] = financing
    if locked:
        valid = audit.actual_execution_open.gt(0) & np.isfinite(audit.actual_execution_open) & audit.execution_sessions_to_expiry.gt(0)
        issues.extend({"date": day, "kind": "entry_locked_invalid_entry", "detail": "Futures open or remaining maturity"}
                      for day in audit.loc[entry & ~valid, "execution_date"].unique())
    if issues:
        audit = audit.loc[audit.execution_date < min(row["date"] for row in issues)].copy()
    if locked:
        entry = entry.reindex(audit.index)
        for field, value in {
            "entry_date": audit.execution_date, "entry_futures_open": audit.actual_execution_open,
            "entry_spot_open": audit.execution_spot_open, "entry_sessions_to_expiry": audit.execution_sessions_to_expiry,
        }.items():
            audit[field] = value.where(entry).groupby(audit.contract).ffill()
        audit["entry_carry"] = financing - np.log(audit.entry_futures_open / audit.entry_spot_open) / (
            audit.entry_sessions_to_expiry / calendar["periods_per_year"]
        )
        if audit.entry_carry.isna().any():
            raise ValueError("An entry-locked holding has no observed entry in the naked ledger.")
        carry = audit.entry_carry
    else:
        audit["fixed_carry"] = carry
    for name, maturity in (("signal_spot_close", "signal"), ("execution_spot_open", "execution"), ("execution_spot_close", "execution")):
        audit[name.replace("spot", "synthetic")] = price(
            audit[name], audit[f"{maturity}_sessions_to_expiry"], financing, carry, calendar["periods_per_year"],
        )
    if locked:
        audit["signal_synthetic_close"] = audit.signal_synthetic_close.where(audit.old_holdings.gt(0))
        audit["execution_synthetic_open"] = audit.execution_synthetic_open.mask(entry, audit.actual_execution_open)
        audit["execution_synthetic_close"] = audit.execution_synthetic_close.where(audit.new_holdings.gt(0))
    audit["overnight_pnl_rmb"] = (audit["old_holdings"] * (
        audit["execution_synthetic_open"] - audit["signal_synthetic_close"]
    ) * multiplier).where(audit.old_holdings.ne(0), 0.0)
    audit["intraday_pnl_rmb"] = (audit["new_holdings"] * (
        audit["execution_synthetic_close"] - audit["execution_synthetic_open"]
    ) * multiplier).where(audit.new_holdings.ne(0), 0.0)
    audit["gross_pnl_rmb"] = audit["overnight_pnl_rmb"] + audit["intraday_pnl_rmb"]
    audit["net_pnl_rmb"] = audit["gross_pnl_rmb"] - audit["cost_rmb"]
    name = "entry_locked" if locked else "synthetic"
    totals = audit.groupby("execution_date")[list(PNL_FIELDS)].sum().add_prefix(f"{name}_").reset_index()
    return audit, totals, issues


def append_performance(daily, totals, comparator="synthetic"):
    """Add synthetic results and aligned cumulative gaps without altering existing columns."""
    daily = daily.merge(totals, on="execution_date", how="left", validate="one_to_one")
    for basis in ("gross", "net"):
        key = f"{basis}_pnl_rmb"
        for name in ("naked", "hedged", comparator):
            daily[f"cumulative_{name}_{key}"] = daily[f"{name}_{key}"].cumsum()
        for name, left, right in ((comparator, comparator, "naked"), (f"hedged_vs_{comparator}", "hedged", comparator)):
            diff = f"{name}_{basis}_difference_rmb"
            daily[diff] = daily[f"{left}_{key}"] - daily[f"{right}_{key}"]
            daily[f"cumulative_{diff}"] = daily[diff].cumsum()
        daily[f"cumulative_{basis}_difference_rmb"] = daily[f"{basis}_difference_rmb"].cumsum()
    return daily


def summarize(daily, cost_points, carry, comparator="synthetic"):
    """Compare synthetic totals with actual portfolios on the same available dates."""
    matched = daily.loc[daily[f"{comparator}_net_pnl_rmb"].notna()]
    synthetic = {
        "Execution sessions": len(matched), "One-way cost (index points / lot)": cost_points,
        "Far rolls": 0,
    }
    if carry is not None:
        synthetic["Fixed carry (%)"] = 100 * carry
    comparisons = {}
    if not matched.empty:
        synthetic.update({
            "First execution": str(matched["execution_date"].iloc[0]), "Last execution": str(matched["execution_date"].iloc[-1]),
            "Near rolls": int(matched["near_roll"].sum()), "Turnover (lots)": matched[f"{comparator}_turnover_lots"].sum(),
            "Gross P&L (RMB)": matched[f"{comparator}_gross_pnl_rmb"].sum(), "Cost (RMB)": matched[f"{comparator}_cost_rmb"].sum(),
            "Net P&L (RMB)": matched[f"{comparator}_net_pnl_rmb"].sum(),
        })
        for basis in ("gross", "net"):
            labels = ("Synthetic minus naked", "Hedged minus synthetic") if carry is not None else (
                "Entry-locked minus naked", "Hedged minus entry-locked",
            )
            for label, name in zip(labels, (comparator, f"hedged_vs_{comparator}"), strict=True):
                comparisons[f"{label} {basis} P&L difference (RMB)"] = matched[f"{name}_{basis}_difference_rmb"].sum()
    return pd.DataFrame({comparator: synthetic, "comparison": comparisons})


def tracking_table(returns, strategies, comparators=("naked", "synthetic", "entry_locked")):
    """Use a common date sample and sample SD for daily net tracking errors."""
    matched = returns.reindex(columns=list(dict.fromkeys([*strategies, *comparators]))).dropna()
    rows = []
    for strategy in strategies:
        for comparator in comparators:
            if strategy == comparator:
                continue
            difference = matched[strategy] - matched[comparator]
            rows.append({
                "strategy": strategy, "comparator": comparator, "matched_sessions": len(matched),
                "net_difference_rmb": difference.sum(min_count=1), "daily_tracking_error_rmb": difference.std(ddof=1),
            })
    return pd.DataFrame(rows)
