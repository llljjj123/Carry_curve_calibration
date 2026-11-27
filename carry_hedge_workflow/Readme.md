This folder concentrates on how to hedge carry rate `$c_t$` shocks while mantaining exposure to spot for a naked futures long position using only futures. 

We first focus on only using the base near maturity futures(original futures in position) and a longer-term futures contract.

We performed a backtest on naked long near contract/daily hedge/always fixed carry naked long and fix carry at entry naked long in `IM_Next_Open_Backtest`. We also added a risk band in which we accept the carry exposure and do not hedge and a far contract carry cap where we don't short more far contracts if the carry reaches cap in `IM_Risk_Bands`.

The backtest indicates that far-cap hedge performs the best with similar P&L to naked long and also less variance. But we also see a great disparency in `hedged-actual naked` vs `entry-locked - actual naked`. This is partly caused by near-far contract not following the same instantaneous carry $c_t$ as our model indicates and it's worsened by the large roll amount especially seen in 2026/7. But we are still investigating.

To be continue later. I am off. YEAH!