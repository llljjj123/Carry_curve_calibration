# IM basis capture backtest

Long one closest IM future and short one furthest IM future earned **¥230,180 after modeled costs** across 40 trades, from the first entry on July 25, 2023 through the final settlement on November 20, 2026. Both legs were held through near expiry. The daily OU hedge was evaluated separately for its ability to track a short far future with carry locked at entry.

## OU calibration

After a 244-session warm-up, each signal close refits one shared OU carry factor to an expanding sample. Each historical date contributes qualifying implied yields from the contracts that ranked second-furthest and furthest on that date. The Kalman-filter likelihood estimates mean-reversion speed $\kappa$, long-run mean $\theta$, factor volatility $\eta$, and observation noise $\sigma_\epsilon$. Of these parameters, $\kappa$ directly sets the hedge ratio through the maturity loadings $B_i=(1-e^{-\kappa\tau_i})/\kappa$.

Today's close determines the orders filled at the next open. At entry, the benchmark locks the far carry observed at that open. In the equal-notional test it also locks the near/far opening price ratio. The first order uses provisional close-based values, and the locked values first enter hedge sizing at the following close. [Implementation](study.py)

## Tracking the short fixed-carry far

For each trade, signed terminal tracking error equals the deferred basket's gross P&L minus the gross P&L of shorting the synthetic far future with carry fixed at entry. The common long near leg cancels. The table compares the daily two-future basket with a static short in the actual far future. All errors are in yuan per trade, before costs.

| Benchmark sizing | Daily hedge mean absolute error | Static short mean absolute error | Daily hedge RMSE | Static short RMSE |
|---|---:|---:|---:|---:|
| One near / one far | 10,704 | 12,829 | 18,143 | 15,561 |
| Equal entry notionals | 11,241 | 13,376 | 19,084 | 16,271 |

The daily hedge finished closer in 27 of 40 trades under each sizing convention. Its larger misses raised root mean squared error (RMSE). [Backtest summary](outputs/summary.json)

## Profitability of the static one-near/one-far spread

| Outcome | All entries | Positive near-minus-far carry at entry open |
|---|---:|---:|
| Trades | 40 | 24 |
| Profitable after costs | 24 | 15 |
| Gross P&L | ¥236,580 | ¥129,474 |
| Modeled costs | ¥6,400 | ¥3,840 |
| Net P&L | ¥230,180 | ¥125,634 |
| Mean net P&L per trade | ¥5,754.50 | ¥5,234.75 |

The model charges 0.2 index points per contract per side, or ¥160 per completed one-near/one-far trade. The positive-spread column groups trades retrospectively using the entry open. Testing a spread-based entry decision made the prior evening would require the signal-close spread. [Trade ledger](outputs/trades.csv)
