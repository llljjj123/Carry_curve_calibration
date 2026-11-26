"""Optional compiled likelihood for the scalar one-factor filter."""

from math import exp, expm1, log, pi

import numpy as np


def _kernel(kappa, theta, eta, sigma, offsets, gaps, tau, carry):
    mean = theta
    stationary_variance = eta**2 / (2.0 * kappa)
    variance = stationary_variance
    noise = sigma**2
    likelihood = 0.0
    for day in range(len(gaps)):
        decay = exp(-kappa * gaps[day])
        mean = theta + decay * (mean - theta)
        variance = decay**2 * variance - stationary_variance * expm1(-2.0 * kappa * gaps[day])

        # The date-level covariance is diagonal observation noise plus rank one.
        b2 = br = residual2 = weighted_y = 0.0
        first, stop = offsets[day], offsets[day + 1]
        for i in range(first, stop):
            x = kappa * tau[i]
            b = -expm1(-x) / x if abs(x) > 1e-10 else 1.0
            residual = carry[i] - (theta + (mean - theta) * b)
            b2 += b * b
            br += b * residual
            residual2 += residual**2
            weighted_y += b * (carry[i] - theta * (1.0 - b))

        denominator = 1.0 + variance * b2 / noise
        logdet = (stop - first) * log(noise) + log(denominator)
        quad = residual2 / noise - variance * br**2 / (noise**2 * denominator)
        likelihood -= 0.5 * ((stop - first) * log(2.0 * pi) + logdet + quad)
        next_variance = 1.0 / (1.0 / variance + b2 / noise)
        mean = next_variance * (mean / variance + weighted_y / noise)
        variance = next_variance
    return likelihood, mean, variance


_compiled = None


def make_fast_evaluator(panel, gap_function):
    """Prepare observations once and return likelihood and terminal moments."""
    global _compiled
    if _compiled is None:
        from numba import njit

        _compiled = njit(cache=False)(_kernel)
    panel = panel.sort_values(["date", "tau"])
    counts = panel.groupby("date", sort=False).size()
    dates = counts.index
    offsets = np.r_[0, counts.to_numpy().cumsum()].astype(np.int64)
    gaps = np.array([0.0, *(gap_function(a, b) for a, b in zip(dates[:-1], dates[1:]))])
    tau = panel["tau"].to_numpy(dtype=float)
    carry = panel["implied_carry"].to_numpy(dtype=float)

    def evaluate(params):
        return _compiled(params.kappa, params.theta, params.eta, params.sigma_epsilon, offsets, gaps, tau, carry)

    return evaluate


def make_fast_log_likelihood(panel, gap_function):
    """Prepare ragged observations and exchange gaps once for the optimizer."""
    evaluate = make_fast_evaluator(panel, gap_function)
    return lambda params: float(evaluate(params)[0])
