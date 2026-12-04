# IM basis capture with an entry-locked far carry

Hold one long closest IM future $F_c$ through its expiry $T_c$. Use the second-furthest and furthest listed IM futures $F_h,F_f$ to track a short position in a synthetic far future whose carry is fixed on entry. Keep the three contract codes fixed for the life of each trade. Rebalance the deferred basket daily and close it at $T_c$. Rolling is a separate study.

## 1. Define the entry and both benchmarks

- [x] Select three distinct contracts using the signal-close listings. Use the project's IM exchange calendar, year fraction, financing rate and contract multiplier throughout.
- [x] At the entry open $e$, use synchronized spot and far prices to lock $q_{fe}=r-\log(F_f(e)/S_e)/\tau_f(e)$. Mark the synthetic far at each subsequent open and close as $F^*(t)=S_t\exp[(r-q_{fe})\tau_f(t)]$. Verify that its entry price equals the actual far fill.
- [x] For one-near/one-far, use one long near and one short synthetic far. For equal entry notionals, keep one long near and set the benchmark short quantity to $m=F_c(e)/F_f(e)$. Keep $m$ fixed thereafter. Allow fractional contracts in both tests. Use $m=1$ for the first test.
- [x] Record the near and far entry carries and their spread. As a formula check, freeze both yields and verify that the equal-notional benchmark earns positive gross P&L when near carry exceeds far carry. Use actual near marks for the historical benchmark.

## 2. Size at the close and execute at the next open

- [x] Fit the OU carry model using observations available through the signal close. Start with the project's shared one-factor OU model for the two deferred yields. Check how much of their yield innovations it explains and measure the remaining contract-specific tracking error.
- [x] Size the basket to match the spot sensitivity of short $mF^*$ and cancel its exposure to a shared OU carry shock. With signed notionals $N_i=n_iF_i$ and $B_i=(1-e^{-\kappa\tau_i})/\kappa$, solve $N_h+N_f=-mF^*$ and $B_hN_h+B_fN_f=0$. Use signal-close prices and the scheduled execution session's remaining maturities. Retain signed fractional targets and record their gross exposure.
- [x] On the first signal, use closing implied far carry as the provisional entry carry. For equal notionals use the closing near/far ratio as the provisional quantity. Freeze both basket orders before the open. At the fill, initialize the benchmark with the actual entry carry and actual entry ratio. Record the resulting opening mismatch. These open-derived values first enter hedge sizing at the following close.
- [x] At each subsequent close, use the original locked carry and benchmark quantity. Fill the signed trade from current holdings to the close-determined target at the next session's open. Record signal date, fill date, target, fill prices and post-fill exposures. Flag missing synchronized marks or fills.

## 3. Track the trade through near expiry

- [x] For each benchmark, compare the dynamic basket with a static short in the actual far future. Freeze the static order at the entry signal as well. In the equal-notional test, report its opening quantity mismatch against the exact fill-based benchmark.
- [x] Attribute close-to-open P&L to the previous holdings and open-to-close P&L to the newly filled holdings. Start at the entry fill. On expiry use the official near settlement and a specified executable liquidation mark for the deferred legs. Use the matching spot timestamp for the synthetic far exit and document any timing difference from near settlement.
- [x] Report actual and benchmark whole-trade P&L. For each holding interval, reconcile their gross difference to the multiplier times $n_h\Delta F_h+n_f\Delta F_f+m\Delta F^*$. The common near leg cancels. Report cumulative error at $T_c$, daily error dispersion, turnover and execution costs separately.
- [x] Check a frozen-far-carry path against a static short of identical quantity. It should reproduce the synthetic short exactly before costs. Across historical trades, compare both sizing conventions on the same dates and show whether daily hedging improves terminal tracking over the static far short.
