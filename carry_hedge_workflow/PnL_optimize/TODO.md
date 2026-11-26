# Next-open IM hedge with risk bands

- [x] Reproduce the naked 100-lot and daily full-hedge benchmarks over the same execution sessions, using the existing point-in-time fits, contract rolls, opening fills and RMB costs.
- [x] Add a common-factor band strategy. Hold existing lots inside 10% of the naked position's absolute sensitivity to a +1 percentage-point instantaneous carry shock, subject to spot tracking. On a breach, aim for the full hedge.
- [x] Add the same strategy with a far-only loss cap. Stress a 1 percentage-point fall in the far implied average yield with spot and near yield fixed. Cap the modeled loss at 0.25% of the original 100 near lots' reference notional. Resize the near leg to retain spot exposure. Record conflicting constraints.
- [x] Set orders using signal-close data and next-session maturities. Measure pretrade, planned, and opening-fill exposures. Document integer rounding, the spot tolerance, forced rolls, and how opening gaps affect compliance.
- [x] Compare daily overnight and intraday P&L, costs, turnover, spot tracking, both stress measures, hold decisions and breaches. Show cumulative net P&L and differences in an executable notebook.
- [x] Examine whether a rich far implied yield relative to the OU fitted curve precedes far-short losses on comparable holding intervals. Treat this as a diagnostic and report the evidence before choosing any timing rule.
- [x] Validate accounting, signal timing, stress limits, conflicts and baseline reproduction. Record assumptions and observed results.

Open [IM_Risk_Bands.ipynb](IM_Risk_Bands.ipynb) to change the limits and replay the saved baseline. See the [strategy summary](outputs/summary.csv) and [dated constraint events](outputs/constraint_events.csv).
