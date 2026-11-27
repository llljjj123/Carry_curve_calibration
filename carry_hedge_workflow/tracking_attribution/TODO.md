# Attribution of P&L relative to entry-locked carry

- [x] Match the naked, full-hedge, common-band and capped portfolios to the entry-locked benchmark using the original sessions, positions, marks, rolls and costs.
- [x] Define and document a reproducible attribution for spot, passage of time, the estimated common OU carry move, contract-specific yield moves and incremental costs. Specify how the common move is measured and how interactions are allocated.
- [x] Attribute the previous close to the execution open using old holdings and the execution open to close using new holdings. Keep overnight and intraday as timing breakdowns of the same total.
- [x] Reconcile each portfolio's daily components, cumulative net difference, and daily tracking error with the existing ledgers, including entry, rolls, and the final mark.
- [x] Determine what drives both the cumulative shortfall and day-to-day tracking error. Quantify the contributions of near and far moves, the common factor, timing and costs. Check whether the result depends materially on how the common factor is estimated.
- [x] Execute a demonstration notebook with interactive plots and dated audit tables. State the limits of what can be inferred from the available opening and closing marks.

Run [IM_Tracking_Attribution.ipynb](IM_Tracking_Attribution.ipynb) or run `python carry_hedge_workflow/tracking_attribution/attribution.py` from the repository root. The [component summary](outputs/component_summary.csv), [timing summary](outputs/phase_summary.csv) and [tracking summary](outputs/tracking_summary.csv) show the full sample and the matched estimators.
