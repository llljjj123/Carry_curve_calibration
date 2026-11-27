# Daily IM carry hedge workflow

Use two IM futures maturities to preserve the spot sensitivity of an original long near-month position and cancel its first-order sensitivity to the one-factor OU carry state. Work through the steps below in order.

Open [IM_Carry_Daily.ipynb](IM_Carry_Daily.ipynb) for the daily workflow. Run it after the Shanghai close to refresh quotes, inspect the latest raw rows, recalibrate on the latest consecutive complete session, and size the hedge. Set `REFRESH_MARKET = False` to work with the local CSVs after a manual fill.

## 1. Update raw market data after each session

- [x] Reuse the CSI 1000 spot and individual IM futures data sources in [the one-factor data loader](../im_ou_carry/src/im_ou_carry/data.py). Store the index close and the available futures closes with their trading dates, contract codes, and expiries.
- [x] Append new observations and handle revisions by trading date for spot and by trading date and contract for futures. Verify that rerunning a session preserves history and avoids duplicate rows.
- [x] Report the latest common session and available contracts. Verify that the intended near and far legs both have a close for the requested session before using those prices for hedge sizing.

Run [update_market_data.py](update_market_data.py) after the close. Use `--session YYYY-MM-DD` for a specific session and `--near IM2612 --far IM2703` to verify a pair. An incomplete refresh exits with status 1.

## 2. Update the carry state at the close

- [x] Build the accepted implied-carry curve using the existing one-factor conventions and quality filters. Use exchange sessions divided by 244 for maturity and state-transition time.
- [x] Start from the initial calibration and its matching filtered state. For each new session, predict from the previous filtered mean and variance, then update using all accepted maturities. Process missed sessions in date order.
- [x] Save the session date, filtered carry state, filtered variance, and calibration used. Verify that sequential updates match the existing full-history filter on the same observations with fixed parameters.
- [x] Recalibrate κ, θ, η, and observation-noise standard deviation on each daily notebook run. Compare the expanding-sample fit with the preceding session and regenerate the filtered state when adopting the new fit.

Run [update_carry_state.py](update_carry_state.py) for a state-only update with the current [calibration](calibration.csv). To fill a pending session manually, include its index `date,close` and its futures `date,contract,expiry,close` in the corresponding raw CSVs, with dates in `YYYY-MM-DD` format, then rerun.

## 3. Calculate the next session’s hedge

- [x] Select the near and far contracts and specify the original near-month exposure in contracts, N₀. Record the closing-price date and the intended hedge session.
- [x] Use the next trading session’s remaining maturities and the latest calibrated κ. For each leg, calculate B(τ) = (1 − exp(−κτ)) / κ.
- [x] Using same-session closing prices F_near and F_far, calculate provisional targets for equal-multiplier IM futures. The total near-month long is L = N₀ × B_far / (B_far − B_near). The far-month short is H = N₀ × (F_near / F_far) × B_near / (B_far − B_near).
- [x] Verify the two targets before rounding. Net spot exposure must satisfy L × F_near − H × F_far = N₀ × F_near. Net carry sensitivity must satisfy L × F_near × B_near − H × F_far × B_far = 0.
- [x] Show theoretical quantities, whole-lot targets, adjustments from current holdings, and residual spot and carry exposure after rounding.
- [x] If sizing at the next open, update F_near / F_far from contemporaneous quotes and recalculate the far-leg target before rounding. Use the maturities already calculated for that session.

## 4. Select lots with the capped risk band

- [x] Apply the capped backtest policy in the daily notebook, keep close-based lot selection fixed for next-open risk checks, and report actual holdings, signed trades, and constraint conflicts.

## Historical next-open comparison

- [x] Run the [backtest notebook](IM_Next_Open_Backtest.ipynb) separately. It calibrates at each signal close, fixes both targets for the next open and accounts for old and new holdings by contract.
- [x] Save and verify the [daily ledger](outputs/next_open_backtest/daily_ledger.csv), [contract ledger](outputs/next_open_backtest/contract_ledger.csv), [summary](outputs/next_open_backtest/summary.csv), and cumulative net P&L charts.
- [x] Compare [execution-close near implied carry with cumulative net P&L difference](outputs/next_open_backtest/near_implied_carry_and_net_difference.html) and report same-contract daily co-movement away from rolls.
- [x] Add a fixed-carry naked benchmark with the actual expiry, holdings, rolls, and costs. Audit the synthetic marks and compare gross and net P&L across the three portfolios.
