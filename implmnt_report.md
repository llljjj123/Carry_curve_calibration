# Step 1 implementation report

The [raw market data updater](carry_hedge_workflow/update_market_data.py) uses the same AkShare Sina feeds, raw column schema and contract expiry rule as the one-factor loader. It bootstraps missing workflow CSVs from the one-factor research cache, refreshes the requested session and searches for gaps through that date. It calculates the four expected IM listings for every session in the update window so contracts expiring during a gap are included. The updater preserves valid history by merging spot on trading date and futures on trading date and contract. It serializes writers and replaces each CSV atomically.

## Run

From the repository root in PowerShell, use the local AkShare environment. The program uses AkShare, pandas and chinesecalendar. With no session argument it selects the most recent trading date at or after 15:00 Shanghai time.

```powershell
& D:/miniforge3/envs/akshare/python.exe -B carry_hedge_workflow/update_market_data.py
& D:/miniforge3/envs/akshare/python.exe -B carry_hedge_workflow/update_market_data.py --session 2026-11-24 --near IM2612 --far IM2703
```

The program prints the latest stored common session, coverage through the requested session, and the requested session's prices with refreshed or cached status. Exit status 0 requires complete stored coverage through the request, fresh requested-session index and listed futures closes, and fresh closes for both optional legs when supplied. Exit status 1 indicates an incomplete update or an I/O error. Exit status 2 indicates invalid arguments.

## Verified results

- The live update covered 61 new complete trading sessions from 2026-08-24 through 2026-11-24. The [spot CSV](carry_hedge_workflow/data/spot_raw.csv) contains 1,052 rows. The [futures CSV](carry_hedge_workflow/data/futures_raw.csv) contains 4,209 rows, including one partial observation on 2026-11-25. Both begin on 2022-07-22. The 991 bootstrap spot observations and 3,964 bootstrap futures observations matched their source after sorting and parsing, and both workflow CSVs have unique keys.
- The live backfill includes expiry-day closes for IM2609 on 2026-09-18, IM2610 on 2026-10-16 and IM2611 on 2026-11-20.
- A live rerun for 2026-11-24 confirmed the CSI 1000 close of 5799.014 and the four listed IM closes. The specified near and far legs, IM2612 and IM2703, closed at 5720.0 and 5561.4 respectively. Both workflow CSVs retained their SHA-256 hashes after the rerun.
- Isolated provider simulations exercised revisions on both stable keys, a stale contract response, an invalid close, out-of-window dates and provider exceptions affecting one or both feeds. Revisions reached the stored files, older observations and affected cached closes were preserved, and retries produced identical files. CLI checks rejected a non-session date and inverted near/far expiries.

## Provider availability

For 2026-11-25 the first live pull returned only IM2706 at 5113.4. A subsequent live pull returned no same-date closes, and the updater displayed the retained IM2706 print as cached. Both runs exited with status 1 and flagged the requested near and far legs as missing fresh closes. The latest complete trading session in the stored data is 2026-11-24.

# Step 2 implementation report

The [daily state updater](carry_hedge_workflow/update_carry_state.py) uses only the workflow raw CSVs. It stops at the first trading date missing a usable CSI 1000 close or an expected listed IM close. Manual additions or corrections take effect on the next run. The existing one-factor market normalization, implied carry quality filters, and 244-session clock apply after the raw completeness check. A complete session whose observations all fail those filters receives a prediction-only state.

The updater holds the [research calibration through 2026-08-21](carry_hedge_workflow/calibration.csv) fixed. Each run rebuilds the calibration-day history from the current inputs, then continues the same Kalman filter from its terminal mean and variance. Replaying both portions incorporates corrections to any processed date and gives one internally consistent series when a replacement calibration is adopted. The [state CSV](carry_hedge_workflow/outputs/filtered_states.csv) includes each date, its accepted observation count, predicted and filtered state and uncertainty, the training window, parameter values, and a calibration identifier.

Run from the repository root with the local Python environment that has pandas, PyYAML and chinesecalendar.

```powershell
& D:/miniforge3/envs/spyder-env/python.exe -B carry_hedge_workflow/update_carry_state.py
```

The run produced 1,052 dated states through 2026-11-24. That date used four accepted closes and had filtered carry 0.22769822675965934, variance 0.00034653445437855395 and standard deviation 0.018615435916962943. November 25 remains pending with the index and IM2612, IM2701 and IM2703 missing. Two repeated runs produced identical state CSV hashes and preserved both raw CSV hashes.

The split filter exactly matched a single full-history pass on the actual updated panel for every observed date. The replayed initial terminal mean is 0.164341013458. The archived mean was 0.162570684128. The installed calendar includes seven 2027 holidays that the archived maturity calculation counted as weekdays for IM2703 across the last 25 training sessions. The updater keeps the published parameters and computes all maturities and state transitions with the same current one-factor calendar.

In isolated copies, a complete later date waited behind a raw gap. Manually filling the gap advanced both dates, and a fully model-excluded curve produced a prediction-only row. Correcting the manually filled prices changed that state and the next one. A replacement calibration regenerated the entire series with a new identifier. All observed states still matched single full-history passes to within 2 × 10⁻¹⁵. The isolated runs also verified byte-identical reruns, exclusion of non-session rows, and an empty output when no initial session was complete.

The recalibration cadence remains open. To adopt a chosen set, replace the pinned calibration CSV with the four estimates and corresponding training dates, then run the updater. The original one-factor calendar uses a weekday fallback when the installed holiday package lacks a year. The local package currently covers through 2027.

# Main working notebook

Open [IM_Carry_Daily.ipynb](carry_hedge_workflow/IM_Carry_Daily.ipynb) in Jupyter and run the cells in order after the Shanghai close. The notebook supports a working directory of either the repository root or the workflow folder. It ran with `D:/miniforge3/envs/spyder-env/python.exe` using AkShare, pandas, SciPy, PyYAML, chinesecalendar and Numba. Set `REFRESH_MARKET = False` for a local-only run, including after editing the raw CSVs.

The first stage updates the raw data and displays the latest ten rows each for CSI 1000 and IM futures. The second stage independently builds expanding samples for two adjacent complete sessions using the research quality rules. It fits all four parameters with the research optimizer and writes the active [calibration](carry_hedge_workflow/calibration.csv) and matching [state history](carry_hedge_workflow/outputs/filtered_states.csv). The state-only CLI still uses the saved parameters between notebook runs.

The live notebook execution took 6.37 seconds and captured all four 2026-11-25 futures closes. Sina still lacked the same-day CSI 1000 close, so the notebook reported November 25 pending and compared the fits through November 23 and November 24. The active estimates were κ 7.8886274244, θ 0.0952909395, η 0.7865968700, and observation-noise standard deviation 0.0207251918. The November 24 filtered carry was 0.2255475691 with variance 0.0003414234 under that calibration.

A local-only notebook run took 3.53 seconds and left the calibration and state files byte-identical. Both runs displayed exactly ten rows per raw table. In an isolated copy, manually filling the missing spot close advanced the comparison to November 24 and November 25 without changing the November 24 fit. The persisted state matched a canonical full-history filter and used the same calibration identifier throughout. A simulated locked calibration file restored the previous state CSV. The compiled likelihood exactly matched the canonical likelihood on three full, reduced and ragged samples, and the six existing calendar, carry quality and Kalman tests passed.

# Step 3 hedge positions

Edit the hedge inputs in [IM_Carry_Daily.ipynb](carry_hedge_workflow/IM_Carry_Daily.ipynb) after running the data and calibration cells. The notebook takes the original near long and signed current positions. It uses matching previous closes by default, or both user-supplied opening prices and an explicit matching hedge session. The calculation verifies the two continuous exposure constraints, then rounds each leg to the nearest whole contract with ties away from zero. The residual carry sensitivity is the signed derivative for a rise in annualized carry. Exposure figures omit the common contract multiplier.

The live notebook refresh obtained the November 25 CSI 1000 close of 5541.55 and advanced the active calibration to November 25 with κ 7.9031443905. For the November 26 hedge session, IM2612 and IM2703 had 16 and 74 remaining sessions, respectively, and November 25 closes of 5434.4 and 5280.6. From the example original position of one near long, the theoretical targets were +1.801545 near and −0.824891 far. The far short was 0.457880 of the total near long. With one near long and zero far lots currently held, the whole-lot targets were +2 and −1, giving signed adjustments of +1 and −1. The rounded spot residual was +153.8 and the carry sensitivity was +51.164463 per unit of their respective exposure measures. Both theoretical residuals were zero within the numerical check tolerance.

The notebook also ran with illustrative opening prices of 5750.0 and 5590.0 for November 26. The calculation reused the maturities and updated the far target. The saved notebook uses the observed closes. In an isolated copy with November 25 pending, the November 24 closes gave +1.865260 and −0.889936 contracts, with the result labeled historical. Additional checks covered mismatched opening dates and incomplete opening quotes, invalid quantities, missing selected closes, stale calibration or state, degenerate loadings, half-lot ties, Friday-to-Monday scheduling, and an already expired leg. A near leg expiring on the hedge session correctly had zero loading, an unchanged near target, and zero far target under the model.

# Next-open hedge backtest

Open [IM_Next_Open_Backtest.ipynb](carry_hedge_workflow/IM_Next_Open_Backtest.ipynb) separately from the daily notebook or run the CLI from the repository root. Defaults are 244 consecutive warmup sessions and one-way cost of 0.2 index points per lot, or RMB 40 at the IM multiplier. The backtest estimates four parameters and filters carry through each signal close, fixes next-open orders using the two signal closes and execution-date maturities, and fills at saved opens. It starts flat and marks terminal holdings at the final close. The live calibration and state files are separate.

```powershell
& D:/miniforge3/envs/spyder-env/python.exe -B carry_hedge_workflow/backtest_next_open.py
```

The local snapshot contained 1,053 consecutive sessions from 2022-07-22 through 2026-11-25. All 809 daily expanding fits completed. The first signal was 2023-07-24 and executions ran from 2023-07-25 through 2026-11-25. Both strategies rolled the near leg 40 times. The carry hedge rolled the far leg 14 times.

| Sample result | Naked near | Carry hedged |
| --- | ---: | ---: |
| Gross P&L, RMB | 18,688,000 | 15,270,640 |
| Turnover, lots | 8,100 | 44,794 |
| Trading cost, RMB | 324,000 | 1,791,760 |
| Net P&L, RMB | 18,364,000 | 13,478,880 |
| Mean absolute +1pp carry sensitivity, RMB | 61,174.68 | 412.30 |

The hedged strategy earned RMB 3,417,360 less gross and RMB 4,885,120 less net. Mean absolute modeled carry sensitivity fell 99.326%. The hedge's open-price spot exposure differed from the naked strategy by 0.392% on average in absolute terms, with 0.500% RMS error. The largest daily net P&L difference was −RMB 2,505,560 on the 2026-07-10 near roll. The new hedge held +444 IM2608 and −347 IM2609 that day. The [contract ledger](carry_hedge_workflow/outputs/next_open_backtest/contract_ledger.csv) separates the overnight old-position mark from those new positions' intraday P&L and charges the roll tickets.

Independent checks reconciled every contract row, opening from flat, daily totals, cumulative differences and terminal holdings. All 40 near rolls occurred exactly five exchange sessions before the outgoing expiry. First-listed eligible quarterly selection and turnover on sign changes were verified. In an isolated prefix, changing the next open changed fill P&L without changing orders or fitted parameters. Fresh fits with independent caches confirmed that changing later prices left the earlier fit unchanged. An invalid required open stopped the simulation before the affected interval, and a missing raw close flagged both the gap and blocked dates. The compiled terminal carry agreed with the canonical Kalman filter. The notebook was executed and saved with both charts. A cached CLI rerun took 7.89 seconds, reproduced all backtest CSVs byte for byte, and preserved the live calibration, state and raw inputs.

All 4,212 saved futures opens were positive and inside their daily range, and no required fill was missing. Large moves included synchronized opens near +10% on 2024-10-08 and multi-contract intraday rebounds on 2024-02-06. The largest isolated overnight move in the warmup was IM2211 on 2022-11-08, about −9.93% at the open with a roughly 10.95% intraday recovery. Warmup opens do not enter the estimator. The saved bars and exchange calendar are current snapshots. Original publication times, revisions and historical holiday announcement vintages are unavailable. A daily open is a bar print, and market depth and execution impact beyond the illustrative cost are unavailable.

## Near implied average carry and net P&L difference

The [aligned figure](carry_hedge_workflow/outputs/next_open_backtest/near_implied_carry_and_net_difference.png) pairs the cumulative net P&L difference with annualized implied average carry of the held near contract. Carry uses the contemporaneous execution-session CSI 1000 and near IM closes, the configured 1.4% financing rate, and exchange sessions from execution date to expiry divided by 244. It is an execution-close diagnostic and does not enter the prior-close signal.

All 809 execution sessions matched a spot close, held near close, expiry and ledger maturity. Independent reconciliation against the contract ledger gave near carry of 1.5396% on 2023-07-25 for IM2308 and 29.4243% on 2026-11-25 for IM2612. Cumulative net hedged-minus-naked P&L was −RMB 47,760 and −RMB 4,885,120 at those endpoints.

Pearson correlation between near carry levels and cumulative net P&L difference was **+0.2998** across 809 sessions. The same-contract close-to-close carry change versus daily net P&L difference gave **+0.3336** across 768 sessions after excluding the entry and 40 roll sessions. These are in-sample descriptive associations. The [backtest notebook](carry_hedge_workflow/IM_Next_Open_Backtest.ipynb) was rerun and saved with the new figure, and the existing ledgers and charts were byte-identical.

## Risk-band backtest

Open [IM_Risk_Bands.ipynb](carry_hedge_workflow/PnL_optimize/IM_Risk_Bands.ipynb) or run the following from the repository root. The notebook was executed and saved with its tables and [P&L chart](carry_hedge_workflow/PnL_optimize/outputs/risk_band_pnl.png). Raw data, live calibration, previous notebooks and saved baseline outputs were byte-identical after execution.

```powershell
& D:/miniforge3/envs/spyder-env/python.exe -B carry_hedge_workflow/PnL_optimize/risk_band_backtest.py --common-band 0.10 --far-cap 0.0025 --spot-tolerance 0.01
```

The policies used 10% of the naked near’s first-order +1pp common carry sensitivity, a configurable ±1% spot-notional tolerance, and an exact far-only yield shock for the capped strategy. At each previous close, the far loss per short lot is `200 × far price × expm1(0.01 × maturity)`, capped in total at 0.25% of the original 100 near lots’ notional. Next-session maturities apply throughout. Both band policies hold when eligible and retarget on entry, a contract change or a breach. The integer search moves toward the full hedge subject to the active limits. If all three limits conflict, the fallback maintains the spot and far limits and minimizes common carry exposure. Opening quotes remeasure compliance and leave the order sizes fixed.

| Strategy | Gross P&L, RMB | Net P&L, RMB | Cost, RMB | Turnover, lots | Mean absolute +1pp common stress at fill, RMB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naked near | 18,688,000 | 18,364,000 | 324,000 | 8,100 | 61,174.68 |
| Daily full | 15,270,640 | 13,478,880 | 1,791,760 | 44,794 | 412.30 |
| Common band | 14,928,400 | 13,136,640 | 1,791,760 | 44,794 | 1,841.71 |
| Common band + far cap | 18,556,440 | 17,566,240 | 990,200 | 24,755 | 14,715.30 |

The 809 executions from 2023-07-25 through 2026-11-25 reproduced both baselines. The common band held its lots on 236 sessions and finished RMB 342,240 behind the daily full hedge, with equal aggregate turnover. The capped policy held on 127 sessions, cut turnover and costs by 44.74% and finished RMB 4,087,360 ahead of the daily full hedge. Its mean absolute filled spot tracking error was 0.448% versus 0.392% for the daily full hedge. Its remaining common-factor sensitivity was materially larger.

The capped strategy had no planned far or spot breaches. Its 350 planned common breaches were all conflicts after an integer search. Independent enumeration found 349 infeasible even with fractional lots and one integer-only conflict on 2024-02-27. Opening prices caused 26 additional far-cap breaches, with a maximum of 0.25118% of the near notional on 2024-02-06. They also caused 38 spot and three new common-band breaches for the capped policy. The [dated event ledger](carry_hedge_workflow/PnL_optimize/outputs/constraint_events.csv) separates opening-only breaches from planned conflicts.

The far-yield diagnostic compares the signal-close implied yield minus the OU-fitted far yield with the spot-neutral short return from the following open to its close. It uses the same far contract throughout and excludes entry and rolls. Across 768 intervals, the richness-to-return correlation was −0.0205 and the richness-to-yield-change correlation was −0.0248. Far shorts recorded a negative spot-neutral return in 40.45% of rich-yield observations versus 48.13% of other observations. Mean spot-neutral short responses were +9.25 and +4.31 basis points respectively. This sample gives no consistent evidence to time the hedge using the residual, and the policies use no such timing rule.

Validation independently reconciled signed contract trades, daily overnight and intraday P&L, costs, and the two saved baselines. Changing an opening quote changed fill exposures and P&L while all close-based decisions stayed identical. An isolated run with alternative risk limits also preserved both baselines. The usual bar-data limitations apply, and the cap is a modeled one-shock budget at the stated valuation basis.

## Daily notebook Section 4

The executed [daily notebook](carry_hedge_workflow/IM_Carry_Daily.ipynb) retains the user's Section 3 input of 53 original near lots and current holdings of +53 near and 0 far. Section 4 revalidates prices and calibration, applies the common band, exact far cap and spot tolerance to signed holdings at the signal close, and displays the resulting limits, constraints and signed trade deltas. Opening prices, when supplied, revalue the fixed targets. Outgoing holdings are explicit signed lots by contract. The optional previous-far code identifies the contract to stress before the roll. An outgoing contract without a usable signal close blocks the calculation.

In the saved local-only run, 2026-11-26 raw data was pending. The 2026-11-25 close for the 2026-11-26 hedge session is flagged as a historical illustration. The common carry band triggers a retarget from +53 IM2612 and zero IM2703 to +96 IM2612 and −44 IM2703. The illustrative changes are +43 and −44 lots. At the signal close, spot notional is 0.4627% above benchmark, common +1pp P&L moves from −RMB 29,478.31 to +RMB 52.92, and far-only loss rises from zero to RMB 141,145.35 against a cap of RMB 144,011.60.

Verification covered holding the selected lots, a tighter but feasible cap yielding +93 and −41, an infeasible cap, a one-lot integer conflict, explicit roll liquidation, stale inputs, and an opening price change that breaches the cap without changing selected lots. On the near expiry date the common benchmark is zero and a retarget keeps the original near lots with zero far lots. All saved 100-lot risk-band CSVs reproduced byte for byte in an isolated replay.

## Fixed-carry naked near benchmark

The executed [next-open backtest notebook](carry_hedge_workflow/IM_Next_Open_Backtest.ipynb) now compares actual naked near, carry hedged and fixed-carry naked near. The editable notebook constant `FIXED_CARRY = 0.10` is an annualized decimal. The CLI also accepts `--fixed-carry`. The hypothetical marks use actual same-session CSI 1000 open or close, financing at 1.4% and the actual naked holding’s expiry, with exchange sessions divided by 244. The prior close gets its own remaining maturity. Each roll marks its outgoing and incoming contracts independently. Entry from flat, positions, turnover, per-lot cost and final mark all follow the actual naked ledger.

The saved comparison spans 810 executions from 2023-07-25 to 2026-11-26. November 26 is the latest complete local session and November 27 remains pending. The fixed-carry portfolio matched the actual naked portfolio’s 40 rolls, 8,100 lots of turnover and RMB 324,000 in costs. No synthetic index marks were missing in the executed sample.

| Portfolio | Gross P&L, RMB | Net P&L, RMB |
| --- | ---: | ---: |
| Actual naked near | 19,380,000 | 19,056,000 |
| Carry hedged | 15,942,560 | 14,150,240 |
| Fixed-carry naked near | 18,924,139 | 18,600,139 |

Fixed carry trailed actual naked by RMB 455,861 gross and net. The carry hedge trailed fixed carry by RMB 2,981,579 gross and RMB 4,449,899 net. The [mark audit](carry_hedge_workflow/outputs/next_open_backtest/synthetic_marks.csv) records both maturity clocks, source index marks, all synthetic prices, holdings, costs and contract-level P&L. The expanded daily ledger adds synthetic overnight, intraday, gross, cost and net columns and matched pairwise differences. The existing near carry figure and its analytics remain in the notebook.

Verified all 809 previously reported actual daily and contract rows exactly, then extended both baselines through November 26. The synthetic audit reconciled every execution, roll, mark, and cost to its actual naked counterpart. Flat-spot tests gave positive convergence for a held discount contract when carry exceeds financing, and zero gross P&L at par when carry equals financing. Removing a required index open flagged that mark and ended the synthetic path before the gap while retaining actual portfolios. The downstream risk-band replay retained the shared baseline interfaces.

## Interactive charts and fixed-carry risk-band comparison

The [next-open notebook](carry_hedge_workflow/IM_Next_Open_Backtest.ipynb) renders all five existing charts in Plotly, and the [risk-band notebook](carry_hedge_workflow/PnL_optimize/IM_Risk_Bands.ipynb) renders its two-panel comparison in Plotly. The saved interactive outputs use native Plotly MIME with hover values, clickable legends and scroll zoom. Standalone HTML uses the local `plotly.min.js` in each output directory. Neither notebook uses PNG displays or Matplotlib. [Next-open net P&L chart](carry_hedge_workflow/outputs/next_open_backtest/cumulative_net_pnl.html) · [Risk-band chart](carry_hedge_workflow/PnL_optimize/outputs/risk_band_pnl.html)

Risk-band reporting adds the passive fixed-carry naked near as a fifth portfolio. It follows the saved next-open carry setting, uses 10% for an older baseline without that setting, and measures differences over its matched dates. Policy metrics are inapplicable to this benchmark. On the saved 810-session sample through 2026-11-26, it matched the next-open benchmark’s RMB 18,924,139.23 gross and RMB 18,600,139.23 net P&L, RMB 324,000 cost and 8,100 lots of turnover. Dates, each daily P&L component and the contract-level marks, lots and costs agreed. Risk policy outputs retained all comparable rows from the previous sample.

Both notebooks were executed and saved. The next-open charts contain 3, 3, 3, 3 and 2 traces. The risk-band figure has five portfolios in each of two panels. A separate 8% carry case reproduced the edited baseline values, and a missing-index-open test limited the synthetic comparison to the matched prefix. Raw data and the live notebook and calibration were unchanged.

## Entry-locked carry comparator

Both the [next-open](carry_hedge_workflow/IM_Next_Open_Backtest.ipynb) and [risk-band](carry_hedge_workflow/PnL_optimize/IM_Risk_Bands.ipynb) notebooks now include a passive entry-locked comparator alongside the 10% fixed-carry benchmark. It takes the actual naked position’s opening futures price, infers carry from that price and the same-session CSI 1000 open, and holds the inferred rate for that contract through its outgoing open or final close. Entries have no prior synthetic mark or overnight P&L. A roll has an independent exit mark and entry fill. The [mark audit](carry_hedge_workflow/outputs/next_open_backtest/entry_locked_marks.csv) records the entry prices, maturity, inferred carry, valuation inputs, signed lots and costs for every spell. The comparator has no role in order sizing. Opening bars are same-session observations and their original tick times are unavailable.

The executed run covered 810 matched sessions through 2026-11-26, with 41 holding spells, 40 rolls, 8,100 lots of turnover and RMB 324,000 in costs. Entry-locked gross P&L was RMB 22,007,316.74 and net P&L was RMB 21,683,316.74. Entry-locked net P&L exceeded actual naked by RMB 2,627,316.74 and fixed carry by RMB 3,083,177.52.

| Actual strategy | Net P&L minus entry-locked, RMB | Daily net tracking error vs entry-locked, RMB |
| --- | ---: | ---: |
| Naked near | −2,627,317 | 497,362 |
| Daily full hedge | −7,533,077 | 483,134 |
| Common band | −7,815,117 | 485,126 |
| Common band + far cap | −3,396,637 | 461,594 |

Tracking error is the sample standard deviation of daily net P&L differences over the same set of matched dates. The [risk-band tracking table](carry_hedge_workflow/PnL_optimize/outputs/tracking_error.csv) also includes the actual naked and fixed-carry references. Both notebooks were executed and saved with native Plotly figures. The entry-locked daily and contract marks match across notebooks. Independent checks verified opening fills, carry inference, costs, separate roll legs, per-spell telescoping, convergence at flat spot, the zero-P&L par case, and missing-entry handling. Prior strategy results and the 10% benchmark reproduced exactly. The live notebook, calibration and raw data were preserved.
