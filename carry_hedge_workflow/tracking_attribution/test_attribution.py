"""Analytical checks for the price ladder and exact cash accounting."""

import numpy as np
import pandas as pd

from carry_hedge_workflow.tracking_attribution import attribution as model


def test_spot_only_and_flat_spot_convergence():
    """With carry fixed, spot scales the mark and time pulls a discount toward par."""
    maturity = np.array([0.12, 0.28])
    start = 6000.0 * np.exp((0.014 - 0.10) * maturity)
    spot, time, _ = model.ladder(6000.0, 6100.0, start, maturity, maturity, 7.0, 0.1, 0.1, 0.014)
    np.testing.assert_allclose(spot, start * (6100.0 / 6000.0))
    np.testing.assert_allclose(time, spot)
    shorter = maturity - 1 / 244
    spot, time, _ = model.ladder(6000.0, 6000.0, start, maturity, shorter, 7.0, 0.1, 0.1, 0.014)
    assert (time > spot).all()
    np.testing.assert_allclose(time, 6000.0 * np.exp((0.014 - 0.10) * shorter))


def test_known_common_shock_and_signed_residuals():
    """Recover a pure common move and bridge a near long and far short exactly."""
    index = ["near", "far"]
    loading = np.array([0.06, 0.11])
    base = np.array([5450.0, 5320.0])
    shock = -0.04
    end = base * np.exp(-loading * shock)
    np.testing.assert_allclose(model.projection(end, base, loading), shock, atol=1e-14)
    observed = end + np.array([1.0, -2.0])
    panel = pd.DataFrame({
        "price": base, "price_end": observed, "spot_mark": base, "time_mark": base, "loading": loading,
    }, index=index)
    holdings = pd.DataFrame({"contract": index, "new_holdings": [120, -20], "fill_open": base, "execution_close": observed})
    values = model.phase_bridge(holdings, panel, *index, shock, "intraday", "new_holdings", (0.0, 0.0))
    assert abs(values["near_residual"] - 24_000.0) < 1e-7
    assert abs(values["far_residual"] - 8_000.0) < 1e-7
    np.testing.assert_allclose(sum(values.values()), (observed - base) @ np.array([120, -20]) * 200)


def test_variance_shares_add_but_can_be_negative():
    """An offsetting series has a negative covariance share."""
    components = pd.DataFrame({"a": [2.0, 0.0, -2.0], "b": [-1.0, 0.0, 1.0]})
    results = model.component_statistics(components, components.sum(axis=1)).set_index("component")
    np.testing.assert_array_equal(results.variance_share_pct, [200.0, -100.0])
