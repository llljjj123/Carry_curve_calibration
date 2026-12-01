"""Size the two-contract, one-factor carry hedge from matched session inputs."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import copysign, floor, isclose, isfinite
from numbers import Integral
from pathlib import Path

import pandas as pd

if __package__:
    from . import update_carry_state as state
else:
    import update_carry_state as state

from im_ou_carry.calendar import is_trading_session, trading_days_between
from im_ou_carry.kalman import OUParams, maturity_loading

market = state.market


@dataclass
class HedgePlan:
    """Tables for one quote basis and the status of its intended hedge date."""

    status: str
    inputs: pd.Series
    positions: pd.DataFrame
    exposures: pd.DataFrame
    closing_quotes: pd.DataFrame
    calendar: dict


@dataclass(frozen=True)
class QuoteContext:
    """Validated same-session marks and calibration shared by multiple hedge plans."""

    as_of: date
    hedge_date: date
    now: datetime
    pending: list[date]
    params: OUParams
    calibration_end: pd.Timestamp
    calibration_id: str
    closing_quotes: pd.DataFrame
    calendar: dict


def quote_context(states, data_dir=market.WORKFLOW / "data", calibration=market.WORKFLOW / "calibration.csv"):
    """Read the latest valid close independently of the user's selected contracts."""
    if states.empty:
        raise ValueError("Run the calibration cell first to establish a dated filtered state.")
    config = state.load_config(market.RESEARCH / "config.yaml")
    settings = config["calendar"]
    closures = tuple(pd.Timestamp(day).date() for day in settings["special_exchange_closures"])
    now = market.datetime.now(market.SHANGHAI)
    latest_closed = market.latest_closed_session()
    latest_state = states.iloc[-1]
    as_of = pd.Timestamp(latest_state["date"]).date()
    with market.update_lock(data_dir):
        params, _, calibration_end, calibration_id = state.load_calibration(calibration)
        spot, futures = state.read_raw(data_dir)
        complete, pending = state.session_coverage(latest_closed, spot, futures, config)
    if not complete or as_of != complete[-1]:
        raise ValueError("The filtered state is stale or its raw session is incomplete. Rerun the calibration cell.")
    if latest_state["calibration_id"] != calibration_id or calibration_end.date() > as_of:
        raise ValueError("The filtered state and active calibration do not match. Rerun the calibration cell.")

    hedge_date = as_of + timedelta(days=1)
    while not is_trading_session(hedge_date, closures):
        hedge_date += timedelta(days=1)
    available = futures.loc[futures["date"].eq(pd.Timestamp(as_of))].set_index("contract")
    return QuoteContext(as_of, hedge_date, now, pending, params, calibration_end, calibration_id, available, settings)


def sizing_prices(as_of, hedge_date, closing, opening_session, near_open, far_open):
    """Require both opening prices for the same intended date, or use both closes."""
    if opening_session is None and near_open is None and far_open is None:
        return as_of, "Session close", closing
    if opening_session is None or near_open is None or far_open is None:
        raise ValueError("Supply the opening session and both opening prices together.")
    if pd.Timestamp(opening_session).date() != hedge_date:
        raise ValueError(f"Opening quotes must both be for the intended session {hedge_date}.")
    if not all(isfinite(price) and price > 0 for price in (near_open, far_open)):
        raise ValueError("Both opening prices must be positive and finite.")
    return hedge_date, "User-supplied session open", (near_open, far_open)


def whole_lot(quantity: float) -> int:
    """Round to the nearest contract, with ties away from zero."""
    return int(copysign(floor(abs(quantity) + 0.5), quantity))


def exposure_tables(prices, loadings, original, holdings):
    """Solve the spot and common carry constraints and audit whole-lot targets."""
    f_near, f_far = prices
    b_near, b_far = loadings
    spread = b_far - b_near
    if spread <= 1e-10 * b_far:
        raise ValueError("The two carry loadings are too close to size the hedge reliably.")

    near = original * b_far / spread
    far = -original * (f_near / f_far) * b_near / spread
    target_spot = original * f_near
    if not all(isfinite(value) for value in (near, far, target_spot)):
        raise ValueError("The inputs produce non-finite hedge targets or exposures.")

    def exposures(near_contracts, far_contracts):
        near_spot, far_spot = near_contracts * f_near, far_contracts * f_far
        # A rise in annualized carry reduces each futures price by F × B.
        return near_spot + far_spot, -(near_spot * b_near + far_spot * b_far)

    spot, carry = exposures(near, far)
    carry_scale = abs(near * f_near * b_near)
    if not isclose(spot, target_spot, rel_tol=1e-9) or abs(carry) > 1e-9 * carry_scale:
        raise ValueError("The theoretical targets failed the spot or carry exposure check.")

    lot_near, lot_far = whole_lot(near), whole_lot(far)
    rounded_spot, rounded_carry = exposures(lot_near, lot_far)
    positions = pd.DataFrame(
        {
            "Theoretical target": [near, far], "Whole-lot target": [lot_near, lot_far],
            "Current position": holdings, "Trade to target": [lot_near - holdings[0], lot_far - holdings[1]],
        },
        index=["Near", "Far"],
    )
    checks = pd.DataFrame(
        [
            (target_spot, 0.0, 0.0, float("nan")),
            (spot, spot - target_spot, carry, -far / near),
            (rounded_spot, rounded_spot - target_spot, rounded_carry, -lot_far / lot_near),
        ],
        index=["Desired", "Theoretical (verified)", "Whole lots"],
        columns=["Spot exposure", "Spot residual", "Carry sensitivity / residual", "Far short / near long"],
    )
    return positions, checks


def plan(
    states: pd.DataFrame,
    *,
    near: str,
    far: str,
    original: int,
    current_near: int,
    current_far: int,
    opening_session: date | str | None = None,
    near_open: float | None = None,
    far_open: float | None = None,
    data_dir: Path = market.WORKFLOW / "data",
    calibration: Path = market.WORKFLOW / "calibration.csv",
    context: QuoteContext | None = None,
) -> HedgePlan:
    """Build a dated quote scenario using the latest state and same-date closes."""
    codes = (near.strip().upper(), far.strip().upper())
    if codes[0] == codes[1] or not all(market.CONTRACT.fullmatch(code) for code in codes):
        raise ValueError("Select two distinct IM contract codes such as IM2612 and IM2703.")
    holdings = current_near, current_far
    if not all(isinstance(x, Integral) and not isinstance(x, bool) for x in (original, *holdings)) or original <= 0:
        raise ValueError("Original near exposure must be a positive integer and current positions signed integers.")
    context = context or quote_context(states, data_dir, calibration)
    as_of, hedge_date = context.as_of, context.hedge_date
    available = context.closing_quotes
    settings = context.calendar
    closures = settings["special_exchange_closures"]
    now = context.now
    today = now.date()
    params = context.params
    if not set(codes).issubset(available.index):
        listed = ", ".join(available.index)
        raise ValueError(f"Both selected contracts need a close on {as_of}. Available contracts: {listed}.")
    legs = available.loc[list(codes)]
    expiries = legs["expiry"].dt.date.tolist()
    if not hedge_date <= expiries[0] < expiries[1]:
        raise ValueError(f"Select an unexpired near leg and a later far expiry for {hedge_date}.")

    sessions = [trading_days_between(hedge_date, expiry, closures) for expiry in expiries]
    tau = [count / settings["periods_per_year"] for count in sessions]
    loadings = maturity_loading(params.kappa, tau) * tau
    closing = tuple(legs["close"])
    quote_date, quote_basis, prices = sizing_prices(as_of, hedge_date, closing, opening_session, near_open, far_open)
    positions, checks = exposure_tables(prices, loadings, original, holdings)
    positions.insert(0, "Contract", codes)
    positions.insert(1, "Expiry", expiries)
    positions.insert(2, "Sessions to expiry", sessions)
    positions.insert(3, "τ (model years)", tau)
    positions.insert(4, "B (model years)", loadings)
    positions.insert(5, "Sizing price", prices)
    if opening_session is not None:
        positions.insert(5, "Previous close", closing)

    if context.pending or hedge_date < today:
        detail = f"data pending from {context.pending[0]}" if context.pending else f"hedge session {hedge_date} has passed"
        status = f"Historical illustration ({detail})."
    elif opening_session is not None and (hedge_date > today or (now.hour, now.minute) < (9, 30)):
        status = "Next-open price scenario before the intended market open."
    else:
        status = "Hedge calculation for the next session."

    inputs = pd.Series({
        "Closing-price session": str(as_of), "Intended hedge session": str(hedge_date),
        "Sizing quote session": str(quote_date), "Sizing quote basis": quote_basis,
        "Calibration through": str(context.calibration_end.date()), "κ (1 / model year)": params.kappa,
        "Calibration ID": context.calibration_id[:12],
        "Original near lots": original, "Near / far price ratio": prices[0] / prices[1],
        "Rounding": "Nearest whole contract, ties away from zero",
    }, name="Value")
    if sessions[0] == 0:
        inputs["Near expiry"] = "Expires on the hedge session. Near carry loading is zero."
    return HedgePlan(status, inputs, positions, checks, available, settings)
