"""Update the daily CSI 1000 and IM close history from AkShare's Sina feeds."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

import pandas as pd

WORKFLOW = Path(__file__).resolve().parent
RESEARCH = WORKFLOW.parent / "im_ou_carry"
sys.path.insert(0, str(RESEARCH / "src"))

from im_ou_carry.calendar import contract_expiry, is_holiday, is_trading_session  # noqa: E402
from im_ou_carry.data import FUTURES_COLUMNS, SPOT_COLUMNS, _retry  # noqa: E402

START = date(2022, 7, 22)
SHANGHAI = timezone(timedelta(hours=8))
CONTRACT = re.compile(r"IM[0-9]{2}(?:0[1-9]|1[0-2])")


@lru_cache(maxsize=None)
def expiry(code: str) -> date:
    return contract_expiry(code)


def expected_contracts(day: date) -> list[str]:
    """List two serial months and two quarterly months, through expiry day."""
    months = pd.period_range(day, periods=9, freq="M")
    codes = [f"IM{month.year % 100:02d}{month.month:02d}" for month in months]
    serial = [code for code in codes if expiry(code) >= day][:2]
    quarters = [code for code in codes if code > serial[-1] and int(code[-2:]) % 3 == 0]
    return serial + quarters[:2]


def latest_closed_session() -> date:
    """Select the most recent exchange session at or after the Shanghai close."""
    now = datetime.now(SHANGHAI)
    latest = now.date() if now.hour >= 15 else now.date() - timedelta(days=1)
    while not is_trading_session(latest):
        latest -= timedelta(days=1)
    return latest


def clean(frame: pd.DataFrame, *, futures: bool = False) -> pd.DataFrame:
    """Keep valid closing observations in the research loader's raw schema."""
    if not frame.empty and not {"date", "close"}.issubset(frame.columns):
        raise ValueError("Expected date and close columns")
    columns = FUTURES_COLUMNS + ["contract", "expiry", "expiry_source"] if futures else SPOT_COLUMNS
    frame = frame.reindex(columns=columns).copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    for column in columns[1: len(FUTURES_COLUMNS if futures else SPOT_COLUMNS)]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    valid = (frame["date"] >= pd.Timestamp(START)) & frame["close"].between(0, float("inf"), inclusive="neither")
    if futures:
        frame["expiry"] = pd.to_datetime(frame["expiry"], errors="coerce").dt.normalize()
        valid &= frame["contract"].astype("string").str.fullmatch(CONTRACT, na=False)
        valid &= frame["date"] <= frame["expiry"]
    return frame.loc[valid]


def merge(history: pd.DataFrame, updates: list[pd.DataFrame], keys: list[str]) -> pd.DataFrame:
    """Keep the last valid row per key, with incoming observations taking precedence."""
    frames = [frame for frame in [history, *updates] if not frame.empty]
    result = pd.concat(frames, ignore_index=True) if frames else history
    return result.drop_duplicates(keys, keep="last").sort_values(keys).reset_index(drop=True)


def load_history(data_dir: Path, filename: str, *, futures: bool = False) -> pd.DataFrame:
    """Bootstrap a missing workflow file from the read-only research cache."""
    path = data_dir / filename
    if not path.exists():
        path = RESEARCH / "data" / "raw" / filename
    frame = pd.read_csv(path, float_precision="round_trip") if path.exists() else pd.DataFrame()
    return clean(frame, futures=futures)


@contextmanager
def update_lock(data_dir: Path):
    """Serialize read/merge/write across updater processes; the OS releases the lock."""
    with (data_dir / ".update.lock").open("a+b") as lock:
        if sys.platform == "win32":
            from msvcrt import LK_NBLCK, locking

            lock.seek(0)
            locking(lock.fileno(), LK_NBLCK, 1)
        else:
            from fcntl import LOCK_EX, LOCK_NB, flock

            flock(lock.fileno(), LOCK_EX | LOCK_NB)
        yield


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    """Replace a complete CSV atomically without truncating the existing history."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def fetch(call, first: pd.Timestamp, last: pd.Timestamp, code: str | None = None) -> pd.DataFrame:
    """Fetch one series independently, retaining only the sessions in this update."""
    try:
        frame = _retry(call, retries=2)
        if code:
            frame = frame.assign(contract=code, expiry=expiry(code), expiry_source="contract_code_cffex_rule")
        frame = clean(frame, futures=bool(code))
        frame = frame.loc[frame["date"].between(first, last)]
        print(f"{code or 'CSI 1000'}: {len(frame)} usable rows in update window")
        return frame
    except Exception as error:
        print(f"{code or 'CSI 1000'}: {type(error).__name__}: {error}", file=sys.stderr)
        return pd.DataFrame()


def contracts_by_session(futures: pd.DataFrame) -> dict[date, set[str]]:
    """Index observed contracts by trading date for completeness checks."""
    return {day.date(): set(group["contract"]) for day, group in futures.groupby("date")}


def missing_sessions(sessions, spot: pd.DataFrame, futures: pd.DataFrame) -> list[date]:
    """Find sessions with a missing spot close or missing listed futures closes."""
    spot_days = set(spot["date"].dt.date)
    contracts = contracts_by_session(futures)
    return [
        day for day in sessions
        if day not in spot_days or not set(expected_contracts(day)).issubset(contracts.get(day, set()))
    ]


def requested_prices(target, spot, futures, fresh_spot, fresh_futures, legs) -> bool:
    """Display stored prices and identify observations confirmed in the current run."""
    target = pd.Timestamp(target)
    spot_close = spot.loc[spot["date"] == target, "close"]
    futures_close = futures.loc[futures["date"] == target].set_index("contract").sort_values("expiry")
    fresh_spot_present = not fresh_spot.empty and (fresh_spot["date"] == target).any()
    fresh_codes = {
        frame["contract"].iat[0] for frame in fresh_futures if (frame["date"] == target).any()
    }
    expected = set(expected_contracts(target.date()))
    print(f"Requested session: {target.date()}")
    if spot_close.empty:
        print("  CSI 1000: missing")
    else:
        print(f"  CSI 1000: {spot_close.iloc[0]} ({'refreshed' if fresh_spot_present else 'cached'})")
    for code, row in futures_close.iterrows():
        print(f"  {code}: {row.close}, expires {row.expiry.date()} ({'refreshed' if code in fresh_codes else 'cached'})")
    missing = expected - fresh_codes
    print(f"  Fresh listed contracts: {len(expected & fresh_codes)}/{len(expected)}")
    if missing:
        print(f"  Listed contracts without a fresh close: {', '.join(sorted(missing))}")
    if legs:
        valid_legs = set(legs).issubset(fresh_codes)
        print(f"  Near/far {legs[0]}/{legs[1]}: {'both refreshed' if valid_legs else 'missing fresh close(s)'}")
    else:
        valid_legs = True
    return fresh_spot_present and not missing and valid_legs


def update(target: date, legs: tuple[str, ...], data_dir: Path = WORKFLOW / "data") -> int:
    """Backfill gaps through target, refresh its closes, and report coverage."""
    import akshare as ak

    data_dir.mkdir(parents=True, exist_ok=True)
    with update_lock(data_dir):
        spot = load_history(data_dir, "spot_raw.csv")
        futures = load_history(data_dir, "futures_raw.csv", futures=True)
        sessions = [day.date() for day in pd.date_range(START, target) if is_trading_session(day.date())]
        gaps = missing_sessions(sessions, spot, futures)
        first_day = gaps[0] if gaps else target
        refresh_days = [day for day in sessions if day >= first_day]
        codes = sorted({code for day in refresh_days for code in expected_contracts(day)} | set(legs))
        first, last = pd.Timestamp(first_day), pd.Timestamp(target)
        print(f"Update window: {first_day} through {target} ({len(refresh_days)} sessions)")
        fresh_spot = fetch(lambda: ak.stock_zh_index_daily(symbol="sh000852"), first, last)
        fresh_futures = []
        for code in codes:
            frame = fetch(lambda: ak.futures_zh_daily_sina(symbol=code), first, last, code)
            if not frame.empty:
                fresh_futures.append(frame)
        spot = merge(spot, [fresh_spot], ["date"])
        futures = merge(futures, fresh_futures, ["date", "contract"])
        write_csv(spot, data_dir / "spot_raw.csv")
        write_csv(futures, data_dir / "futures_raw.csv")

    # Common means at least one futures close and a spot close on the same date.
    common = set(spot["date"].dt.date) & set(futures["date"].dt.date)
    latest = max(common, default=None)
    latest_codes = contracts_by_session(futures).get(latest, set())
    print(f"Latest stored common session: {latest or 'none'} ({', '.join(sorted(latest_codes)) or 'none'})")
    remaining = missing_sessions(sessions, spot, futures)
    complete = max(set(sessions) - set(remaining), default=None)
    print(f"Latest stored complete session through request: {complete or 'none'}")
    print(f"Coverage through request: {len(sessions) - len(remaining)}/{len(sessions)} complete sessions")
    if remaining:
        print(f"  Incomplete sessions: {', '.join(map(str, remaining))}")
    fresh = requested_prices(target, spot, futures, fresh_spot, fresh_futures, legs)
    print(f"Requested session refresh: {'complete' if fresh else 'incomplete'}")
    return 0 if fresh and not remaining else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=date.fromisoformat, help="Trading date (YYYY-MM-DD).")
    parser.add_argument("--near", type=str.upper, help="Near contract, paired with --far.")
    parser.add_argument("--far", type=str.upper, help="Far contract, paired with --near.")
    args = parser.parse_args()
    if is_holiday is None:
        parser.error("Install chinesecalendar to identify exchange holidays.")

    latest = latest_closed_session()
    target = args.session or latest
    if not START <= target <= latest or not is_trading_session(target):
        parser.error(f"--session must be an IM trading date between {START} and {latest}")
    legs = tuple(code for code in (args.near, args.far) if code is not None)
    if legs and (
        len(legs) != 2 or not all(CONTRACT.fullmatch(code) for code in legs)
        or not target <= expiry(legs[0]) < expiry(legs[1])
    ):
        parser.error("--near and --far require two IM contracts in increasing expiry order, live on the session")
    try:
        return update(target, legs)
    except OSError as error:
        parser.exit(1, f"Market data update failed: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
