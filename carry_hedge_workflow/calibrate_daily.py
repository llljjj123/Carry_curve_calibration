"""Fit and compare expanding one-factor calibrations for two adjacent sessions."""

from __future__ import annotations

from dataclasses import asdict
from datetime import date
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import pandas as pd

if __package__:
    from . import update_carry_state as state
else:
    import update_carry_state as state

from im_ou_carry.estimation import estimate_ou
from im_ou_carry.fast_likelihood import make_fast_evaluator

market = state.market
UNITS = {
    "kappa": "1 / model year",
    "theta": "annualized carry, decimal",
    "eta": "annualized carry per √model year, decimal",
    "sigma_epsilon": "annualized carry, decimal",
}


def fit_result(accepted, end, gap, settings):
    """Fit the research model and return terminal moments from the same likelihood."""
    if accepted["date"].nunique() < 20:
        raise ValueError(f"Too few accepted curve dates for calibration through {end}")
    evaluate = make_fast_evaluator(accepted, gap)
    result = estimate_ou(
        accepted, gap_function=gap, starts=settings["optimizer_starts"],
        maxiter=settings["optimizer_maxiter"], seed=settings["random_seed"],
        compute_standard_errors=False, log_likelihood=lambda params: evaluate(params)[0],
    )
    if not result.converged:
        raise RuntimeError(f"Calibration through {end} failed to converge: {result.message}")
    _, mean, variance = evaluate(result.params)
    return result, mean, variance


def fit_sample(accepted, end, gap, settings):
    """Fit and report the current sample for the daily notebook."""
    result, _, _ = fit_result(accepted, end, gap, settings)
    last_observed = accepted["date"].max().date()
    cutoff = "" if last_observed == end else f"; last accepted curve {last_observed}"
    print(
        f"{end}: {accepted['date'].nunique()} observed sessions, {len(accepted)} observations; "
        f"log likelihood {result.log_likelihood:.6f}{cutoff}"
    )
    return result.params


def calibrate(
    target: date,
    data_dir: Path = market.WORKFLOW / "data",
    output: Path = market.WORKFLOW / "outputs" / "filtered_states.csv",
    calibration: Path = market.WORKFLOW / "calibration.csv",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare fits through adjacent complete sessions and publish the latest state."""
    config = state.load_config(market.RESEARCH / "config.yaml")
    gap = state.session_gap(config)
    with market.update_lock(data_dir):
        spot, futures = state.read_raw(data_dir)
        complete, pending = state.session_coverage(target, spot, futures, config)
        state.report_pending(pending, spot, futures)
        if len(complete) < 2:
            raise ValueError("Need at least two consecutive complete sessions to compare calibrations")
        previous, latest = complete[-2:]
        # Build both snapshots independently so no future rows can affect prior quality decisions.
        previous_sample = state.accepted_observations(spot, futures, complete[:-1], config)
        latest_sample = state.accepted_observations(spot, futures, complete, config)
        earlier_params = asdict(fit_sample(previous_sample, previous, gap, config["estimation"]))
        fitted = fit_sample(latest_sample, latest, gap, config["estimation"])
        current_params = asdict(fitted)
        start, end = latest_sample["date"].min(), pd.Timestamp(latest)
        record = state.calibration_record(fitted, start, end)
        states = state.states_for_calibration(latest_sample, complete, record, gap)
        estimates = pd.DataFrame(
            {"parameter": list(current_params), "estimate": list(current_params.values())}
        ).assign(training_start=start, training_end=end)
        output.parent.mkdir(parents=True, exist_ok=True)
        # Keep the prior state available if replacing the active calibration fails.
        with TemporaryDirectory(dir=output.parent) as temporary:
            prior = Path(temporary) / output.name
            if output.exists():
                copyfile(output, prior)
            market.write_csv(states, output)
            try:
                market.write_csv(estimates, calibration)
            except OSError:
                if prior.exists():
                    prior.replace(output)
                else:
                    output.unlink()
                raise

    comparison = pd.DataFrame(
        {"unit": UNITS, str(previous): earlier_params, str(latest): current_params}
    ).rename_axis("parameter")
    comparison["change"] = comparison[str(latest)] - comparison[str(previous)]
    return comparison, states
