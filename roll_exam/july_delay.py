"""Delay only the July 2026 near roll, starting from the saved July 9 positions."""

import numpy as np
import pandas as pd

from roll_exam import study

BASE = study.baseline
RISK = study.risks
OUTPUT = study.OUTPUT / "july_delay"
ORIGIN = pd.Timestamp("2026-07-09").date()
STOP = pd.Timestamp("2026-07-31").date()


def build_order(prices, pair, row, calendar):
    """Size the specified pair from signal closes and the execution-date clock."""
    d = study.pair_details(pair, prices, row.execution_date, row.kappa, calendar)
    get = lambda field: tuple(d[f"{leg}_{field}"] for leg in ("near", "far"))
    return BASE.Order(
        *pair, get("signal_close"), get("remaining_sessions"), get("loading_years"), get("full_theoretical_lots"),
        {"naked": {pair[0]: study.ORIGINAL},
         "hedged": dict(zip(pair, map(BASE.size_hedge.whole_lot, get("full_theoretical_lots")), strict=True))},
    )


def incoming_row(order, row, delayed, desired, control):
    """Audit full-hedge sizing and isolate the effect of shortening maturities."""
    lb, sb = order.theoretical
    bn, bf = order.loadings
    near, far = desired["hedged"][order.near], desired["hedged"][order.far]
    fn, ff = order.closes
    capped_near, capped_far = (desired["capped"].get(code, 0) for code in (order.near, order.far))
    return {
        "delay_sessions": delayed, "signal_date": row.signal_date, "roll_date": row.execution_date,
        "near_contract": order.near, "far_contract": order.far, "kappa": row.kappa,
        "near_remaining_sessions": order.maturities[0], "far_remaining_sessions": order.maturities[1],
        "near_loading_years": bn, "far_loading_years": bf, "loading_gap_years": bf - bn,
        "near_signal_close": fn, "far_signal_close": ff, "near_far_price_ratio": fn / ff,
        "full_near_per_100": lb, "full_far_per_100": sb, "absolute_far_over_near": -sb / lb,
        "full_near_lots": near, "full_far_lots": far,
        "full_gross_notional_multiple": (abs(near * fn) + abs(far * ff)) / (study.ORIGINAL * fn),
        "full_near_down_10_rmb": -10 * near * study.MULTIPLIER,
        "full_near_down_10_vs_naked_rmb": -10 * (near - study.ORIGINAL) * study.MULTIPLIER,
        "capped_near_lots": capped_near, "capped_far_lots": capped_far,
        "capped_gross_notional_multiple": (abs(capped_near * fn) + abs(capped_far * ff)) / (study.ORIGINAL * fn),
        "capped_near_down_10_vs_naked_rmb": -10 * (capped_near - study.ORIGINAL) * study.MULTIPLIER,
        **control,
    }


def maturity_control(order, kappa, ratio, periods):
    """Hold July 9 κ and price ratio fixed while advancing the maturity clock."""
    tau = np.array(order.maturities) / periods
    bn, bf = BASE.size_hedge.maturity_loading(kappa, tau) * tau
    return {
        "fixed_kappa_full_near_per_100": study.ORIGINAL * bf / (bf - bn),
        "fixed_kappa_price_ratio_far_over_near": ratio * bn / bf,
    }


def replay(signals, bars, config, opening_holdings, previous_pair, bands, cost):
    """Use the saved pair schedule except for the two eligible July delays."""
    incoming, all_contracts, order_rows = [], [], []
    old_pair = previous_pair
    calendar = config["calendar"]
    first_signal = signals.iloc[0]
    initial_close = bars[first_signal.signal_date]
    reference = initial_close.at[first_signal.near_contract, "close"] / initial_close.at[first_signal.far_contract, "close"]
    for delay in (0, 1, 2):
        previous, prior_pair = opening_holdings, previous_pair
        for i, row in enumerate(signals.itertuples(index=False)):
            close = bars[row.signal_date]
            pair = old_pair if i < delay else (row.near_contract, row.far_contract)
            order = build_order(close, pair, row, calendar)
            old_codes = {code for lots in previous.values() for code, amount in lots.items() if amount}
            union = old_codes | set(pair)
            tau, loadings = RISK.quote_risks(close, union, row.execution_date, row.kappa, calendar)
            desired, decisions = RISK.decide_orders(row, order, previous, prior_pair, close.close.to_dict(), loadings, tau, bands)
            order_rows.extend({**decision, "delay_sessions": delay} for decision in decisions if decision["strategy"] in study.POLICIES)
            if i == delay:
                control = maturity_control(order, first_signal.kappa, reference, calendar["periods_per_year"])
                incoming.append(incoming_row(order, row, delay, desired, control))
            fills = bars[row.execution_date]
            if problem := BASE.execution_prices(close, fills, union):
                raise ValueError(f"{row.execution_date}: {problem}")
            rows = BASE.attribute_day(row.signal_date, row.execution_date, previous, desired, close, fills, cost)
            all_contracts.extend({**entry, "delay_sessions": delay} for entry in rows if entry["strategy"] in study.POLICIES)
            previous, prior_pair = desired, pair
    contracts = pd.DataFrame(all_contracts)
    orders = pd.DataFrame(order_rows)
    keys = ["delay_sessions", "execution_date", "strategy"]
    daily = orders.merge(contracts.groupby(keys)[list(RISK.PERFORMANCE)].sum().reset_index(), on=keys, validate="one_to_one")
    naked = daily.loc[daily.strategy.eq("naked")].set_index(keys[:2])
    for field in (*study.FIELDS, "gross_pnl_rmb"):
        daily[f"vs_naked_{field}"] = daily[field] - pd.MultiIndex.from_frame(daily[keys[:2]]).map(naked[field])
    return pd.DataFrame(incoming), daily, contracts


def run(output=OUTPUT):
    """Load the historical slice, apply unchanged risk settings and verify delay zero."""
    parse = {"parse_dates": ["signal_date", "execution_date"], "float_precision": "round_trip"}
    signals = pd.read_csv(BASE.OUTPUT / "daily_ledger.csv", **parse)
    saved = pd.read_csv(RISK.OUTPUT / "contract_ledger.csv", **parse)
    for frame in (signals, saved):
        for name in ("signal_date", "execution_date"):
            frame[name] = frame[name].dt.date
    prior = signals.loc[signals.execution_date.eq(ORIGIN)].iloc[0]
    slice_ = signals.loc[signals.execution_date.gt(ORIGIN) & signals.execution_date.le(STOP)]
    if slice_.empty or slice_.execution_date.iloc[-1] != STOP or not slice_.near_roll.iloc[0] or slice_.near_roll.sum() != 1:
        raise ValueError("Expected coverage through July 31, with July 10 the only scheduled near roll.")
    holdings = {
        name: group.loc[group.new_holdings.ne(0)].set_index("contract").new_holdings.to_dict()
        for name, group in saved.loc[saved.execution_date.eq(ORIGIN) & saved.strategy.isin(RISK.STRATEGIES)].groupby("strategy")
    }
    if holdings.keys() != set(RISK.STRATEGIES):
        raise ValueError("Expected saved July 9 holdings for every risk policy.")
    settings = pd.read_csv(RISK.OUTPUT / "settings.csv").set_index("setting")["value"]
    bands = RISK.Bands(*(settings[name] for name in ("common", "far", "spot")))
    config = BASE.history.state.load_config(BASE.market.RESEARCH / "config.yaml")
    _, futures = BASE.history.state.read_raw(BASE.market.WORKFLOW / "data")
    bars = {day.date(): values.set_index("contract") for day, values in futures.groupby("date")}
    sizing, daily, contracts = replay(slice_, bars, config, holdings, (prior.near_contract, prior.far_contract),
                                      bands, settings["one_way_cost_points"])
    base_rows = saved.loc[saved.execution_date.isin(slice_.execution_date) & saved.strategy.isin(study.POLICIES)]
    keys = ["execution_date", "strategy", "contract"]
    pd.testing.assert_frame_equal(
        contracts.loc[contracts.delay_sessions.eq(0), base_rows.columns].sort_values(keys).reset_index(drop=True),
        base_rows.sort_values(keys).reset_index(drop=True), check_dtype=False, check_exact=True,
    )
    report_fields = [*RISK.PERFORMANCE, *(f"vs_naked_{field}" for field in study.FIELDS)]
    summary = daily.groupby(["delay_sessions", "strategy"])[report_fields].sum().reset_index()
    output.mkdir(parents=True, exist_ok=True)
    for name, table in {"incoming_sizes": sizing, "daily": daily, "contract_audit": contracts, "totals": summary}.items():
        BASE.market.write_csv(table, output / f"{name}.csv")
    return sizing, daily, contracts, summary
