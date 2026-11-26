"""Close-based risk measurements and integer target selection."""

from dataclasses import dataclass
from math import ceil, expm1, floor, isfinite

from carry_hedge_workflow.backtest_next_open import MULTIPLIER, ORIGINAL_LOTS


@dataclass(frozen=True)
class Bands:
    """Fractions of naked common stress and reference spot notional."""

    common: float = 0.10
    far: float = 0.0025
    spot: float = 0.01

    def __post_init__(self):
        if not all(isfinite(x) and 0 <= x < 1 for x in (self.common, self.far, self.spot)):
            raise ValueError("Risk limits must be finite fractions in [0, 1).")


@dataclass(frozen=True)
class Exposure:
    """Post- or pretrade stresses as measured at one quote basis."""

    spot_error_fraction: float
    common_stress_rmb: float
    common_fraction: float
    far_stress_loss_rmb: float
    far_fraction: float

    def breaches(self, bands, capped):
        """Return the constraints that fail at this quote basis."""
        return (
            abs(self.spot_error_fraction) > bands.spot + 1e-12,
            self.common_fraction > bands.common + 1e-12,
            capped and self.far_fraction > bands.far + 1e-12,
        )


def measure(lots, prices, loadings, maturities, near, far, original=ORIGINAL_LOTS):
    """Measure spot, common carry and exact far-only loss against the naked near."""
    reference = original * prices[near] * MULTIPLIER
    spot = sum(q * prices[code] for code, q in lots.items() if q) * MULTIPLIER
    common = -sum(q * prices[code] * loadings[code] for code, q in lots.items() if q) * MULTIPLIER * 0.01
    short = max(0, -lots.get(far, 0))
    loss = short * prices[far] * MULTIPLIER * expm1(0.01 * maturities[far]) if short else 0.0
    naked = reference * loadings[near] * 0.01
    common_fraction = abs(common) / naked if naked else (float("inf") if common else 0.0)
    return Exposure(spot / reference - 1.0, common, common_fraction, loss, loss / reference)


def integer_target(order, near_tau, far_tau, bands, capped, original=ORIGINAL_LOTS):
    """Find the closest feasible full hedge, or minimize the common risk conflict."""
    fn, ff = order.closes
    bn, bf = order.loadings
    if bn == 0:
        return {order.near: original, order.far: 0}, False
    reference = original * fn
    spot_lo, spot_hi = reference * (1 - bands.spot), reference * (1 + bands.spot)
    carry_limit = bands.common * reference * bn
    stress_per_short = ff * expm1(0.01 * far_tau)
    cap = floor(bands.far * reference / stress_per_short + 1e-10) if capped else None
    # Since carry = spot*Bn - far_notional*(Bf-Bn), this bounds all feasible far shorts.
    common_bound = (spot_hi * bn + carry_limit) / (ff * (bf - bn))
    search_max = ceil(common_bound) if cap is None else min(cap, ceil(common_bound))
    prices = {order.near: fn, order.far: ff}
    loadings = {order.near: bn, order.far: bf}
    maturities = {order.near: near_tau, order.far: far_tau}
    full = order.targets["hedged"]
    if not any(measure(full, prices, loadings, maturities, order.near, order.far, original).breaches(bands, capped)):
        return full.copy(), False

    ideal_short = -order.theoretical[1]
    feasible, fallback = [], []
    for short in range(search_max + 1):
        far_value = short * ff
        low = ceil((spot_lo + far_value) / fn - 1e-10)
        high = floor((spot_hi + far_value) / fn + 1e-10)
        if low > high:
            continue
        # Project near to the carry zero for the fallback, and to the spot target
        # within the joint interval when a common-band solution exists.
        near_carry_zero = far_value * bf / (fn * bn)
        best_near = min(high, max(low, floor(near_carry_zero + 0.5)))
        spot_zero = (reference + far_value) / fn
        fallback.append((abs(best_near * fn * bn - far_value * bf), abs(best_near - spot_zero), best_near, short))
        low = max(low, ceil(near_carry_zero - carry_limit / (fn * bn) - 1e-10))
        high = min(high, floor(near_carry_zero + carry_limit / (fn * bn) + 1e-10))
        if low <= high:
            best_near = min(high, max(low, floor(spot_zero + 0.5)))
            feasible.append((abs(short - ideal_short), abs(best_near - spot_zero), best_near, short))

    _, _, near, short = min(feasible or fallback)
    return {order.near: near, order.far: -short}, not feasible
