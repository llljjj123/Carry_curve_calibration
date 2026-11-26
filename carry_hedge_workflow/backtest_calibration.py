"""Historical expanding calibrations and resume cache for the next-open backtest."""

from __future__ import annotations

from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import scipy

if __package__:
    from . import calibrate_daily as daily
else:
    import calibrate_daily as daily

from im_ou_carry.kalman import transition_moments

state = daily.state
market = state.market


def expanding_samples(spot, futures, sessions, config):
    """Share pointwise quality calculations only when truncation cannot affect them."""
    eligible = futures.loc[futures["date"].isin(pd.DatetimeIndex(sessions))]
    prospective = config["quality"].get("exclude_stale", False) or eligible.groupby("contract")["expiry"].nunique().gt(1).any()
    if prospective:
        return lambda count: state.accepted_observations(spot, futures, sessions[:count], config)
    # With consistent expiry and stale exclusions disabled, hard exclusions only
    # depend on that day's prices, maturity and configured limits.
    accepted = state.accepted_observations(spot, futures, sessions, config)
    return lambda count: accepted.loc[accepted["date"] <= pd.Timestamp(sessions[count - 1])]


def backtest_snapshot(data_dir, config, through=None):
    """Read one immutable local snapshot for all historical decisions and fills."""
    with market.update_lock(data_dir):
        spot, futures = state.read_raw(data_dir)
    latest_raw = max(spot["date"].max(), futures["date"].max()).date()
    last_closed = market.latest_closed_session()
    # Include newer elapsed sessions so entirely absent data are visible as pending.
    target = min(through, last_closed) if through else last_closed
    complete, pending = state.session_coverage(target, spot, futures, config)
    return spot, futures, complete, pending, latest_raw


def cache_signature(config):
    """Invalidate compiled optimizer results when its software or settings change."""
    source = market.RESEARCH / "src" / "im_ou_carry"
    digest = sha256(repr((config["estimation"], np.__version__, scipy.__version__)).encode())
    for path in (Path(daily.__file__), source / "estimation.py", source / "fast_likelihood.py"):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def fit_history(spot, futures, sessions, config, warmup, cache: Path):
    """Fit each eligible signal close and refresh the prefix-keyed resume cache."""
    sample_at = expanding_samples(spot, futures, sessions, config)
    gap = lru_cache(maxsize=None)(state.session_gap(config))
    settings = config["estimation"]
    signature = cache_signature(config)
    entries = {} if not cache.exists() else pd.read_csv(cache, float_precision="round_trip").set_index("signal_date").to_dict("index")
    rows = []
    changes = 0
    cache.parent.mkdir(parents=True, exist_ok=True)

    def checkpoint():
        frame = pd.DataFrame.from_dict(entries, orient="index").rename_axis("signal_date").reset_index()
        market.write_csv(frame, cache)

    for count in range(warmup, len(sessions)):
        cutoff = sessions[count - 1]
        sample = sample_at(count)
        dates = sample["date"].drop_duplicates().sort_values()
        if len(dates) < 20:
            raise ValueError(f"Too few accepted curve dates for calibration through {cutoff}.")
        elapsed = np.array([gap(a, b) for a, b in zip(dates.iloc[:-1], dates.iloc[1:])])
        last = dates.iloc[-1]
        digest = sha256(signature.encode())
        digest.update(pd.util.hash_pandas_object(sample[["date", "contract", "tau", "implied_carry"]], index=False).to_numpy().tobytes())
        digest.update(elapsed.tobytes())
        digest.update(str(cutoff).encode())
        if last.date() < cutoff:
            digest.update(repr(gap(last, cutoff)).encode())
        key = str(cutoff)
        cached = entries.get(key)
        sample_key = digest.hexdigest()
        if cached is None or cached["sample_sha256"] != sample_key:
            fit, mean, variance = daily.fit_result(sample, cutoff, gap, settings)
            if last.date() < cutoff:
                a, q = transition_moments(fit.params, gap(last, cutoff))
                mean = fit.params.theta + a * (mean - fit.params.theta)
                variance = a * a * variance + q
            cached = {
                "sample_sha256": sample_key, **asdict(fit.params), "filtered_carry": mean,
                "filtered_variance": variance, "log_likelihood": fit.log_likelihood,
                "training_sessions": count, "observed_sessions": len(dates), "observations": len(sample),
            }
            entries[key] = cached
            changes += 1
            if changes % 20 == 0:
                checkpoint()
                print(f"Calibrated {changes} new signals through {cutoff}", flush=True)
        rows.append({"signal_date": cutoff, **cached})

    if changes:
        checkpoint()
    return pd.DataFrame(rows)
