"""Quarterly far-leg candidates from a signal-close quote panel."""

import numpy as np
import pandas as pd

from .update_market_data import contract_expiry
from im_ou_carry.calendar import trading_days_between

GAP = 40


def select_far(near, quotes, closures):
    """Find the two calendar candidates, then apply the strict >40-session rule."""
    near_expiry = quotes.at[near, "expiry"].date()
    candidates = []
    for month in pd.period_range(near_expiry, periods=9, freq="M"):
        if month.month % 3:
            continue
        code = f"IM{month.year % 100:02d}{month.month:02d}"
        expiry = quotes.at[code, "expiry"].date() if code in quotes.index else contract_expiry(code, closures)
        if expiry > near_expiry:
            candidates.append((code, expiry))
        if len(candidates) == 2:
            break
    (first, first_expiry), (second, second_expiry) = candidates
    gap = trading_days_between(near_expiry, first_expiry, closures)
    selected, expiry = (first, first_expiry) if gap > GAP else (second, second_expiry)
    quoted = selected in quotes.index and np.isfinite(quotes.at[selected, "close"]) and quotes.at[selected, "close"] > 0
    return {
        "near_expiry": near_expiry, "first_quarter": first, "first_expiry": first_expiry,
        "first_quarter_quoted": first in quotes.index, "first_gap_sessions": gap, "following_quarter": second,
        "following_expiry": second_expiry, "selected_far": selected, "selected_expiry": expiry,
        "selected_gap_sessions": trading_days_between(near_expiry, expiry, closures),
        "selected_quoted": quoted, "skipped_first": gap <= GAP,
    }
