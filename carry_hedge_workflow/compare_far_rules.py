"""Compare both far selectors against one dated, actual holdings basket."""

from collections.abc import Mapping
from numbers import Integral

import pandas as pd

if __package__:
    from . import far_selection, size_capped_hedge, size_hedge
else:
    import size_capped_hedge
    import size_hedge
    from carry_hedge_workflow import far_selection

RULES = ("Original quarterly", "Strict >40 sessions")


def actual_basket(near, current_far_code, current_near, current_far, outgoing):
    """Preserve the contract identity of every held position across both rules."""
    if not isinstance(outgoing, Mapping):
        raise ValueError("Outgoing holdings must map contract codes to signed lots.")
    codes = [(near, current_near), (current_far_code, current_far), *outgoing.items()]
    holdings = {str(code).strip().upper(): qty for code, qty in codes}
    if len(holdings) != len(codes) or not all(
        size_hedge.market.CONTRACT.fullmatch(code) and isinstance(qty, Integral) and not isinstance(qty, bool)
        for code, qty in holdings.items()
    ):
        raise ValueError("Enter distinct valid IM codes with signed whole-lot holdings.")
    return holdings


def compare(
    states, *, near, current_far_code, original, current_near, current_far, bands,
    force_roll=False, outgoing_holdings=None, previous_far=None, **quote_options,
):
    """Size the full and capped alternatives using one close snapshot and no open overrides."""
    context = size_hedge.quote_context(states, **quote_options)
    near, current_far_code = near.strip().upper(), current_far_code.strip().upper()
    actual = actual_basket(near, current_far_code, current_near, current_far,
                           {} if outgoing_holdings is None else outgoing_holdings)
    old_far = previous_far.strip().upper() if previous_far else current_far_code
    if old_far not in actual:
        raise ValueError("Enter actual holdings for the previous far contract.")
    if near not in context.closing_quotes.index:
        raise ValueError(f"No signal close for the near contract {near} on {context.as_of}.")
    selection = far_selection.select_far(near, context.closing_quotes, context.calendar["special_exchange_closures"])
    gap = selection["first_gap_sessions"]
    summaries, all_trades, all_risks = {}, [], []
    rules = (
        (RULES[0], selection["first_quarter"], "First quarterly expiry strictly after the near."),
        (RULES[1], selection["selected_far"],
         "Gap exceeds 40 sessions. Keep first quarter." if gap > far_selection.GAP else
         "Gap is 40 sessions or less. Use following calendar quarter."),
    )
    for rule, far, reason in rules:
        result = {
            "Signal close": str(context.as_of), "Hedge session": str(context.hedge_date),
            "Calibration through": str(context.calibration_end.date()), "Near": near, "Current far code": current_far_code,
            "Near expiry": str(selection["near_expiry"]), "First quarter": selection["first_quarter"],
            "First quarter expiry": str(selection["first_expiry"]), "First expiry gap (sessions)": gap,
            "Selected far": far, "Selected far expiry": str(
                selection["first_expiry"] if rule == RULES[0] else selection["selected_expiry"]
            ), "Selection reason": reason,
        }
        summaries[rule] = result
        try:
            options = dict(near=near, far=far, original=original, current_near=current_near,
                           current_far=actual.get(far, 0), context=context)
            full = size_hedge.plan(states, **options)
            capped = size_capped_hedge.plan(
                states, **options, bands=bands, force_roll=force_roll or old_far != far,
                outgoing_holdings={code: lots for code, lots in actual.items() if code not in (near, far) and lots},
                previous_far=old_far if old_far in (near, far) or actual[old_far] else None,
            )
        except (ValueError, OSError) as error:
            result["Status"] = f"Unavailable: {error}"
            continue
        full_targets = full.positions.set_index("Contract")["Whole-lot target"]
        capped_targets = capped.trades["Target signed lots"]
        result.update({
            "Status": capped.status,
            "Full near lots": full_targets.at[near], "Full far lots": full_targets.at[far],
            "Theoretical far short / near long": full.exposures.at["Theoretical (verified)", "Far short / near long"],
            "Capped near lots": capped_targets.at[near], "Capped far lots": capped_targets.at[far],
            "Capped action": capped.details["Action"], "Capped trigger": capped.details["Trigger"],
            "Capped feasibility": capped.details["Integer feasibility"],
        })
        for code in dict.fromkeys([*actual, far]):
            current, theoretical, selected = actual.get(code, 0), full_targets.get(code, 0), capped_targets.get(code, 0)
            all_trades.append({
                "Rule": rule, "Contract": code, "Current signed lots": current,
                "Full target lots": theoretical, "Full signed trade": theoretical - current,
                "Capped target lots": selected, "Capped signed trade": selected - current,
            })
        all_risks.append(capped.risks.rename_axis("Valuation").reset_index().assign(Rule=rule))
    risks = pd.concat(all_risks, ignore_index=True) if all_risks else pd.DataFrame()
    return pd.DataFrame(summaries), pd.DataFrame(all_trades), risks
