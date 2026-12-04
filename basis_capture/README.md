# IM basis capture with entry-locked far carry

Run from the repository root with the workflow's Python environment. The study uses the two existing local market CSVs, NumPy, pandas, SciPy, PyYAML, Numba and chinesecalendar.

```powershell
python -m basis_capture.study
python -m pytest basis_capture/test_basis_capture.py
```

`--through YYYY-MM-DD` bounds the historical snapshot, `--warmup` sets the minimum calibration history in exchange sessions, and `--cost-points` sets the modeled cost per contract-equivalent side. Use `--output` to choose a different output directory or `--settlements` to supply an alternate official settlement CSV.

## Trade and execution conventions

- After the 244-session warm-up, each signal is the first exchange-session close at which a new contract is the closest listing. The study enters at the following open. The signal close supplies the closest, second-furthest and furthest listed contracts. All three codes stay fixed until near expiry.
- At each signal, the project's shared one-factor OU maximum-likelihood fit uses an expanding sample of the two deferred ranks through that close, after applying the research panel's quality rules. OU transitions and maturities use the project's CFFEX calendar, 244-session year and 1.4% financing rate. Daily bars use the same session maturity for open and close.
- The basket matches `-mF*` in signed spot notional and neutralizes first-order exposure to a shared carry shock, using signal-close prices and next-session maturities. Entry orders, including the static far short, use signal-close information. The equal-notional static quantity remains the closing near/far ratio. The benchmark instead locks the near/far ratio and implied far carry at the next open. Those values size the dynamic basket starting at the following close. Both baskets permit signed fractional contracts.
- The old basket earns close-to-open P&L and the filled basket earns open-to-close P&L. Entry starts at the open. The basket rebalances at the expiry open and liquidates at that day's deferred futures closes, using the expiry-day CSI 1000 close to mark the synthetic exit. The public daily OHLC opens and closes serve as same-session price proxies for synchronized execution and do not contain order-book depth or individual fill timestamps.
- The near contract cash-settles at the official CFFEX delivery settlement in [the settlement input](data/expiry_settlements.csv). CFFEX bases the price on the last two hours of the underlying index on the last trading day. The near mark thus averages prices over a window, while the deferred close and synthetic spot exit use closing observations. If a settlement is unavailable, the ledger flags it, the official-settlement whole-trade P&L fields stay blank, and the `*_marked` fields use the observed near close. Tracking errors are independent of the near exit mark because the near leg is common. [CFFEX CSI 1000 futures rules](http://www.cffex.com.cn/en_new/CSI1000.html)
- Costs use a flat 0.2 index points per absolute contract-equivalent change by default, including entry, daily changes, and exit or cash settlement, times the IM multiplier of CNY 200 per point. This is a modeled execution and settlement cost. Gross tracking error excludes these costs. Net actual P&L subtracts them.

## Historical results

The snapshot ends on 2026-11-26 and includes 40 paired trades from the 2023-07-25 entry through the 2026-11-20 expiry. Every completed cohort has an official settlement. The December 2026 contract expires after the snapshot and is logged as incomplete.

| Sizing | Dynamic / static terminal MAE (CNY) | Dynamic / static terminal RMSE (CNY) | Dynamic / static daily error standard deviation (CNY) | Dynamic closer |
|---|---:|---:|---:|---:|
| One near / one far | 10,704 / 12,829 | 18,143 / 15,561 | 6,398 / 6,201 | 27 / 40 |
| Equal entry notionals | 11,241 / 13,376 | 19,084 / 16,271 | 6,718 / 6,503 | 27 / 40 |

Daily hedging was closer to the benchmark in 27 of 40 cohorts under each convention and reduced mean absolute terminal error. It increased terminal RMSE and daily error dispersion. In the February 2024 expiry, the equal-notional dynamic basket missed the benchmark by CNY −88,340 versus CNY −22,466 for the static far short. Mean dynamic/static costs were CNY 645/160 for one-near/one-far and CNY 672/164 for equal entry notionals.

The next-close deferred carry innovations had a correlation of 0.698. The model attributed an average of 71.8% of predicted innovation variance to the shared factor for the second-furthest contract and 60.4% for the furthest. Projecting each realized innovation pair along its previous-close model loading explained 83.8% of the pooled squared innovations. The orthogonal residual RMSE was 53.2 and 68.9 annualized basis points, respectively. The projection uses both observed innovations as a diagnostic of their common direction. The residuals describe contract-relative yield movement after that projection.

The frozen-yield fixture earned CNY 9,752.94 for the positive near-minus-far carry spread with equal entry notionals. The static short of the same quantity had zero gross error on the frozen far carry path.

## Output files

- [Trade results](outputs/trades.csv) contains entry carries, benchmark/static quantities, opening mismatch, settlement source, whole-trade P&L, terminal errors, daily dispersion, turnover and costs.
- [Orders](outputs/orders.csv) records sizing inputs, signed targets and trades, opening marks, gross exposure and pre-/post-fill sensitivities. Signed spot notionals are in index points times quantity and gross exposures are in CNY.
- [Interval ledger](outputs/intervals.csv) includes positions, endpoint prices, cash P&L increments and reconciled tracking errors for each overnight and intraday interval. Last-row cumulative net P&L includes liquidation fees.
- [Carry diagnostics](outputs/carry_diagnostics.csv) gives the one-step yield innovations and projected relative residuals by trade and session. The two sizing conventions share the same model fit and diagnostics.
- [Summary](outputs/summary.json) and [coverage issues](outputs/issues.csv) contain the paired comparisons, formula checks and any incomplete or skipped cohorts.
