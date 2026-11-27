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
    marks = spot.assign(date=spot["date"].dt.date).set_index("date")
    for name, dates, field in (
        ("signal_spot_close", "signal_date", "close"),
        ("execution_spot_open", "execution_date", "open"),
        ("execution_spot_close", "execution_date", "close"),
    ):
        audit[name] = audit[dates].map(marks[field])
    issues = []
    for name in ("signal_spot_close", "execution_spot_open", "execution_spot_close"):
        invalid = audit.loc[~np.isfinite(audit[name]) | audit[name].le(0), "execution_date"].unique()
        issues.extend({"date": day, "kind": "synthetic_missing_index_mark", "detail": name} for day in invalid)
    if issues:
        stop = min(row["date"] for row in issues)
        audit = audit.loc[audit["execution_date"] < stop].copy()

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
    audit["fixed_carry"] = carry
    for name, maturity in (("signal_spot_close", "signal"), ("execution_spot_open", "execution"), ("execution_spot_close", "execution")):
        audit[name.replace("spot", "synthetic")] = price(
            audit[name], audit[f"{maturity}_sessions_to_expiry"], financing, carry, calendar["periods_per_year"],
        )
    audit["overnight_pnl_rmb"] = audit["old_holdings"] * (
        audit["execution_synthetic_open"] - audit["signal_synthetic_close"]
    ) * multiplier
    audit["intraday_pnl_rmb"] = audit["new_holdings"] * (
        audit["execution_synthetic_close"] - audit["execution_synthetic_open"]
    ) * multiplier
    audit["gross_pnl_rmb"] = audit["overnight_pnl_rmb"] + audit["intraday_pnl_rmb"]
    audit["net_pnl_rmb"] = audit["gross_pnl_rmb"] - audit["cost_rmb"]
    totals = audit.groupby("execution_date")[list(PNL_FIELDS)].sum().add_prefix("synthetic_").reset_index()
    return audit, totals, issues


def append_performance(daily, totals):
    """Add synthetic results and aligned cumulative gaps without altering existing columns."""
    daily = daily.merge(totals, on="execution_date", how="left", validate="one_to_one")
    for basis in ("gross", "net"):
        key = f"{basis}_pnl_rmb"
        for name in ("naked", "hedged", "synthetic"):
            daily[f"cumulative_{name}_{key}"] = daily[f"{name}_{key}"].cumsum()
        for name, left, right in (("synthetic", "synthetic", "naked"), ("hedged_vs_synthetic", "hedged", "synthetic")):
            diff = f"{name}_{basis}_difference_rmb"
            daily[diff] = daily[f"{left}_{key}"] - daily[f"{right}_{key}"]
            daily[f"cumulative_{diff}"] = daily[diff].cumsum()
        daily[f"cumulative_{basis}_difference_rmb"] = daily[f"{basis}_difference_rmb"].cumsum()
    return daily


def summarize(daily, cost_points, carry):
    """Compare synthetic totals with actual portfolios on the same available dates."""
    matched = daily.loc[daily["synthetic_net_pnl_rmb"].notna()]
    synthetic = {
        "Execution sessions": len(matched), "One-way cost (index points / lot)": cost_points,
        "Fixed carry (%)": 100 * carry, "Far rolls": 0,
    }
    comparisons = {}
    if not matched.empty:
        synthetic.update({
            "First execution": str(matched["execution_date"].iloc[0]), "Last execution": str(matched["execution_date"].iloc[-1]),
            "Near rolls": int(matched["near_roll"].sum()), "Turnover (lots)": matched["synthetic_turnover_lots"].sum(),
            "Gross P&L (RMB)": matched["synthetic_gross_pnl_rmb"].sum(), "Cost (RMB)": matched["synthetic_cost_rmb"].sum(),
            "Net P&L (RMB)": matched["synthetic_net_pnl_rmb"].sum(),
        })
        for basis in ("gross", "net"):
            for label, name in (("Synthetic minus naked", "synthetic"), ("Hedged minus synthetic", "hedged_vs_synthetic")):
                comparisons[f"{label} {basis} P&L difference (RMB)"] = matched[f"{name}_{basis}_difference_rmb"].sum()
    return pd.DataFrame({"synthetic": synthetic, "comparison": comparisons})
