"""Update the daily one-factor IM carry state from the local workflow CSVs."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import date
from functools import partial
from hashlib import sha256
from math import sqrt
from pathlib import Path

import pandas as pd

if __package__:
    from . import update_market_data as market
else:
    import update_market_data as market

from im_ou_carry.calendar import is_holiday, is_trading_session, year_fraction
from im_ou_carry.config import load_config
from im_ou_carry.data import normalized_market_panel
from im_ou_carry.kalman import OUParams, kalman_filter, transition_moments
from im_ou_carry.quality import prepare_implied_carry


STATE_COLUMNS = [
    "date", "delta", "n_contracts", "predicted_state", "predicted_variance",
    "predicted_std", "filtered_state", "filtered_variance", "filtered_std",
]


def load_calibration(path: Path) -> tuple[OUParams, pd.Timestamp, pd.Timestamp, str]:
    """Read the pinned calibration and identify it by its parameters and training dates."""
    table = pd.read_csv(path, float_precision="round_trip")
    params = OUParams(**table.set_index("parameter")["estimate"].to_dict())
    params.validate()
    start, end = (pd.Timestamp(table[column].unique().item()) for column in ("training_start", "training_end"))
    if not pd.Timestamp(market.START) <= start <= end:
        raise ValueError("Invalid calibration training dates")
    return calibration_record(params, start, end)


def calibration_record(params, start, end):
    """Fingerprint the parameter set and its expanding-sample dates."""
    identity = sha256(repr((asdict(params), start.isoformat(), end.isoformat())).encode()).hexdigest()
    return params, start, end, identity


def read_raw(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read local CSVs and take the last valid observation for each raw key."""
    spot = pd.read_csv(data_dir / "spot_raw.csv", float_precision="round_trip")
    futures = pd.read_csv(data_dir / "futures_raw.csv", float_precision="round_trip")
    futures["contract"] = futures["contract"].astype("string").str.strip().str.upper()
    return (
        market.merge(market.clean(spot), [], ["date"]),
        market.merge(market.clean(futures, futures=True), [], ["date", "contract"]),
    )


def filter_history(
    accepted: pd.DataFrame, sessions: list[date], params: OUParams, training_end: pd.Timestamp, gap
) -> pd.DataFrame:
    """Rebuild the calibration state and extend it under the same fixed parameters."""
    training = accepted.loc[accepted["date"] <= training_end]
    extension = accepted.loc[accepted["date"] > training_end]
    blocks = []
    if not training.empty:
        blocks.append(kalman_filter(training, params, gap_function=gap).states)
    if not extension.empty:
        initial = {}
        if blocks:
            last = blocks[-1].iloc[-1]
            initial = {
                "initial_mean": last.filtered_state,
                "initial_variance": last.filtered_variance,
                "initial_date": last.date,
            }
        blocks.append(kalman_filter(extension, params, gap_function=gap, **initial).states)
    states = pd.concat(blocks, ignore_index=True) if blocks else pd.DataFrame(columns=STATE_COLUMNS)

    # The canonical filter reports only observed dates. Fill model-excluded dates
    # with the OU prediction so each complete raw session has a dated state.
    rows = states.set_index("date").to_dict("index")
    previous = None
    mean, variance = params.theta, params.eta**2 / (2.0 * params.kappa)
    for session in sessions:
        day = pd.Timestamp(session)
        delta = float("nan") if previous is None else gap(previous, day)
        if day in rows:
            row = rows[day]
            mean, variance = row["filtered_state"], row["filtered_variance"]
            # The filter jumps over dates without observations. The saved rows
            # include those dates, so delta here is from the previous saved row.
            row["delta"] = delta
        else:
            if previous is not None:
                a, q = transition_moments(params, delta)
                mean, variance = params.theta + a * (mean - params.theta), a * a * variance + q
            rows[day] = {
                "delta": delta, "n_contracts": 0, "predicted_state": mean,
                "predicted_variance": variance, "predicted_std": sqrt(variance),
                "filtered_state": mean, "filtered_variance": variance, "filtered_std": sqrt(variance),
            }
        previous = day

    states = pd.DataFrame.from_dict(rows, orient="index").sort_index()
    return states.rename_axis("date").reset_index().reindex(columns=STATE_COLUMNS)


def session_coverage(target, spot, futures, config):
    """Return consecutive complete sessions and any dates queued behind a raw gap."""
    closures = tuple(pd.Timestamp(day).date() for day in config["calendar"]["special_exchange_closures"])
    sessions = [
        day.date() for day in pd.date_range(market.START, target)
        if is_trading_session(day.date(), closures)
    ]
    missing = market.missing_sessions(sessions, spot, futures)
    split = sessions.index(missing[0]) if missing else len(sessions)
    return sessions[:split], sessions[split:]


def accepted_observations(spot, futures, sessions, config):
    """Apply the research quality rules to an as-of snapshot of complete raw dates."""
    dates = pd.DatetimeIndex(sessions)
    panel = normalized_market_panel(
        spot.loc[spot["date"].isin(dates)], futures.loc[futures["date"].isin(dates)], config
    )
    accepted, _ = prepare_implied_carry(panel, config)
    return accepted


def session_gap(config):
    """Use the research calendar and annualization for state transitions."""
    calendar = config["calendar"]
    return partial(
        year_fraction, periods_per_year=calendar["periods_per_year"],
        special_closures=calendar["special_exchange_closures"],
    )


def states_for_calibration(accepted, complete, record, gap):
    """Attach the active parameters and training window to every filtered date."""
    params, training_start, training_end, calibration_id = record
    return filter_history(accepted, complete, params, training_end, gap).assign(
        calibration_id=calibration_id, calibration_training_start=training_start,
        calibration_training_end=training_end, **asdict(params),
    )


def report_pending(pending, spot, futures):
    """Identify the first pending session and the raw observations it still needs."""
    if pending:
        first = pending[0]
        contracts = market.contracts_by_session(futures).get(first, set())
        missing = [] if first in set(spot["date"].dt.date) else ["CSI 1000"]
        missing += sorted(set(market.expected_contracts(first)) - contracts)
        print(f"Pending: {len(pending)} session(s) from {first}; first missing closes: {', '.join(missing)}")


def update(
    target: date,
    data_dir: Path = market.WORKFLOW / "data",
    output: Path = market.WORKFLOW / "outputs" / "filtered_states.csv",
    calibration: Path = market.WORKFLOW / "calibration.csv",
) -> pd.DataFrame:
    """Filter the continuous prefix of complete local raw sessions through target."""
    config = load_config(market.RESEARCH / "config.yaml")
    with market.update_lock(data_dir):
        record = load_calibration(calibration)
        spot, futures = read_raw(data_dir)
        complete, pending = session_coverage(target, spot, futures, config)
        accepted = accepted_observations(spot, futures, complete, config)
        states = states_for_calibration(accepted, complete, record, session_gap(config))
        output.parent.mkdir(parents=True, exist_ok=True)
        market.write_csv(states, output)

    print(f"Filtered through: {complete[-1] if complete else 'none'} ({len(states)} sessions)")
    if not states.empty:
        last = states.iloc[-1]
        print(f"Filtered carry {last.filtered_state:.10g}, variance {last.filtered_variance:.10g}, "
              f"accepted closes {last.n_contracts}")
    _, _, training_end, calibration_id = record
    print(f"Calibration training end: {training_end.date()} ({calibration_id[:12]})")
    report_pending(pending, spot, futures)
    return states


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if is_holiday is None:
        parser.error("Install chinesecalendar to identify exchange holidays.")
    try:
        update(market.latest_closed_session())
    except (OSError, ValueError) as error:
        parser.exit(1, f"Carry state update failed: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
