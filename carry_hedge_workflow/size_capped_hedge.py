"""Apply the backtested capped risk-band policy to an explicitly held basket."""

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
import sys

import pandas as pd

if __package__:
    from . import size_hedge
else:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import size_hedge

from carry_hedge_workflow.backtest_next_open import MULTIPLIER, Order
from carry_hedge_workflow.PnL_optimize.risk_bands import Bands, integer_target, measure
from im_ou_carry.calendar import trading_days_between
from im_ou_carry.kalman import maturity_loading


@dataclass(frozen=True)
class CappedPlan:
    """Dated action, positions and risks for the capped policy."""

    status: str
    details: pd.Series
    trades: pd.DataFrame
    risks: pd.DataFrame
    limits: pd.DataFrame


def risk_row(exposure, notional, bands):
    """Render a signed exposure and its failed constraints for one valuation."""
    breaches = exposure.breaches(bands, capped=True)
    labels = ("Spot tolerance", "Common carry band", "Far-only loss cap")
    return {
        "Spot notional error (RMB)": exposure.spot_error_fraction * notional,
        "Spot error (%)": 100 * exposure.spot_error_fraction,
        "Common +1pp P&L (RMB)": exposure.common_stress_rmb,
        "Absolute common risk / naked (%)": 100 * exposure.common_fraction,
        "Far-only −1pp loss (RMB)": exposure.far_stress_loss_rmb,
        "Far loss / naked notional (%)": 100 * exposure.far_fraction,
        "Breaches": ", ".join(label for label, breached in zip(labels, breaches, strict=True) if breached) or "None",
    }


def plan(
    states, *, near, far, original, current_near, current_far, bands=Bands(),
    force_roll=False, outgoing_holdings=None, previous_far=None, **quote_options,
):
    """Validate fresh inputs, fix close-based lots, and optionally revalue at the open."""
    base = size_hedge.plan(
        states, near=near, far=far, original=original,
        current_near=current_near, current_far=current_far, **quote_options,
    )
    positions = base.positions
    near, far = positions["Contract"]
    selected = {near: current_near, far: current_far}
    supplied = {} if outgoing_holdings is None else outgoing_holdings
    if not isinstance(supplied, Mapping):
        raise ValueError("Enter outgoing positions as a mapping from contract code to signed lots.")
    outgoing = {str(code).strip().upper(): qty for code, qty in supplied.items()}
    if len(outgoing) != len(supplied) or selected.keys() & outgoing.keys() or not all(
        size_hedge.market.CONTRACT.fullmatch(code) and isinstance(qty, Integral) and not isinstance(qty, bool)
        for code, qty in outgoing.items()
    ):
        raise ValueError("Outgoing positions must be signed whole lots in contracts outside the selected pair.")
    actual = selected | {code: qty for code, qty in outgoing.items() if qty}
    old_far = previous_far.strip().upper() if previous_far else far
    if old_far not in actual:
        raise ValueError("The previous far must be a selected contract or appear in outgoing holdings.")

    hedge_date = pd.Timestamp(base.inputs["Intended hedge session"]).date()
    kappa = base.inputs["κ (1 / model year)"]
    closes = base.closing_quotes
    absent = set(actual) - set(closes.index)
    if absent:
        raise ValueError(f"Missing signal-close quotes for outgoing holdings: {', '.join(sorted(absent))}.")
    calendar = base.calendar
    sessions = {
        code: trading_days_between(hedge_date, closes.loc[code, "expiry"], calendar["special_exchange_closures"])
        for code in actual
    }
    if min(sessions.values()) < 0:
        raise ValueError("An outgoing holding expired before the intended hedge session.")
    tau = {code: count / calendar["periods_per_year"] for code, count in sessions.items()}
    loadings = {code: float(maturity_loading(kappa, years)) * years for code, years in tau.items()}
    prices = closes["close"].to_dict()
    full, _ = size_hedge.exposure_tables((prices[near], prices[far]), (loadings[near], loadings[far]), original, (0, 0))
    order = Order(
        near, far, (prices[near], prices[far]), (sessions[near], sessions[far]), (loadings[near], loadings[far]),
        tuple(full["Theoretical target"]), {"hedged": dict(zip((near, far), full["Whole-lot target"], strict=True))},
    )
    pretrade = measure(actual, prices, loadings, tau, near, old_far, original)
    notional = original * prices[near] * MULTIPLIER
    pretrade_risk = risk_row(pretrade, notional, bands)
    triggered = (
        "Initialization" if not any(actual.values()) else
        "Forced roll" if force_roll or old_far != far or actual.keys() - selected.keys() else
        pretrade_risk["Breaches"]
    )
    conflict = False
    if triggered == "None":
        targets, action, triggered = selected, "Hold", "All close-based risks are within limits"
    else:
        targets, conflict = integer_target(order, tau[near], tau[far], bands, capped=True, original=original)
        action = "Retarget" if any(targets.get(code, 0) != qty for code, qty in actual.items()) else "No trade"

    trades = pd.DataFrame([
        {
            "Contract": code, "Role": "Near" if code == near else "Far" if code == far else "Outgoing",
            "Signal close": prices[code], "Sessions to expiry": sessions[code],
            "Current signed lots": qty, "Target signed lots": targets.get(code, 0),
            "Signed trade lots": targets.get(code, 0) - qty,
        }
        for code, qty in actual.items()
    ]).set_index("Contract")
    planned = measure(targets, prices, loadings, tau, near, far, original)
    risks = {
        "Pretrade at close": pretrade_risk,
        "Target at close": risk_row(planned, notional, bands),
    }
    notionals = {"Signal close": notional}
    opening = quote_options.get("opening_session")
    if opening is not None:
        open_prices = positions.set_index("Contract")["Sizing price"].to_dict()
        trades["Supplied open"] = trades.index.map(open_prices)
        notional_at_open = original * open_prices[near] * MULTIPLIER
        risks["Fixed targets at supplied open"] = risk_row(
            measure(targets, open_prices, loadings, tau, near, far, original), notional_at_open, bands,
        )
        notionals["Supplied open"] = notional_at_open
    fractions = {
        "Spot tolerance": (bands.spot, bands.spot),
        "Common carry band": (bands.common, bands.common * loadings[near] * 0.01),
        "Far-only loss cap": (bands.far, bands.far),
    }
    limits = pd.DataFrame({
        "Limit (%)": {name: 100 * pct for name, (pct, _) in fractions.items()},
        **{f"{when} limit (RMB)": {name: value * factor for name, (_, factor) in fractions.items()}
           for when, value in notionals.items()},
    })
    details = pd.Series({
        "Action": action, "Trigger": triggered,
        "Signal close": base.inputs["Closing-price session"], "Hedge session": str(hedge_date),
        "Calibration through": base.inputs["Calibration through"], "Pretrade far contract": old_far,
        "Integer feasibility": (
            "Conflict: far cap and spot tolerance take priority over the common band." if conflict else "All close-based limits met."
        ),
    }, name="Value")
    if sessions[near] == 0:
        details["Expiry"] = "The near expires on the hedge session, so the common carry budget is zero."
    return CappedPlan(base.status, details, trades, pd.DataFrame.from_dict(risks, orient="index"), limits)
