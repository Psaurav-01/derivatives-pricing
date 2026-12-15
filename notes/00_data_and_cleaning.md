# Data and cleaning

## Sources (all Yahoo Finance, via `yfinance`, downloaded 14 Dec 2026 by `scripts/fetch_options.py`)

| Data | Symbol | Period | Rows |
|---|---|---|---|
| S&P 500 index close | ^SPX | 4 Jan 2016 to 11 Dec 2026 | 2,752 trading days |
| SPY close (unadjusted) + cash dividends | SPY | same | 2,752 days, 43 dividends |
| VIX close | ^VIX | same | 2,752 |
| 13-week T-bill yield | ^IRX | same | 2,752 |
| SPX option chain (European, cash-settled) | ^SPX | snapshot, Fri 11 Dec 2026 close | 2,593 quotes, 8 expiries |
| SPY option chain (American) | SPY | snapshot, Fri 11 Dec 2026 close | 2,558 quotes, 8 expiries |

Free sources don't offer historical option quotes (OptionMetrics and Cboe DataShop sell them). So the 10+ years
cover the underlying, vol index and rates, and the option work uses one real snapshot.

## Option-quote cleaning (`pricing.market.clean_chain`), in order

| # | Test | Rule (on executable prices) | Why it is an arbitrage or junk | SPX removed | SPY removed |
|---|---|---|---|---|---|
| 1 | Zero bid | bid > 0 | no real market | 187 | 292 |
| 2 | Crossed or locked | ask > bid | stale or bad print | 40 | 1 |
| 3 | Wide spread | (ask − bid)/mid ≤ 25% SPX, 10% SPY | mid is meaningless | 45 | 382 |
| 4 | Lower bound | ask ≥ floor − $0.01 | buy for less than it's guaranteed to be worth | 45 | 37 |
| 5 | Monotone in strike | calls: bid(K_high) ≤ ask(K_low); puts: bid(K_low) ≤ ask(K_high) | vertical spread with no downside | 16 | 90 |
| 6 | Convex in strike | bid(K2) ≤ w·ask(K1) + (1−w)·ask(K3), w = (K3−K2)/(K3−K1) | butterfly you get paid to own | 119 | 83 |
| 7 | Calendar | see below | calendar spread with no downside | 0 of 145 grid points fail | 2 |
| | **Kept** | | | **2,141** | **1,671** |

**Lower bound (test 4)** differs by exercise style:
* **SPY (American):** floor = intrinsic value, max(S − K, 0) for calls and max(K − S, 0) for puts, because you can exercise now.
  The quote-time spot is uncertain (705.29 close vs 706.42 implied by the quotes), so the conservative end is used:
  the lower spot for calls and the higher one for puts.
* **SPX (European):** floor = discounted intrinsic on the forward, DF·max(F − K, 0) for calls and DF·max(K − F, 0) for puts,
  with F and DF from the put-call parity fit. You cannot exercise early, so only the forward counts. This needs two
  passes: clean, fit parity, then re-clean with the floor.

**Monotonicity and convexity (5, 6)** hold for American options as well as European ones. Both only compare options of the
same expiry and the same exercise style (Merton 1973). So the same test is used on SPX and SPY. Put-call *parity* does
not hold for American options (only bounds: S − D − K ≤ C − P ≤ S − K·e^{−rT}), so parity is only used for SPX.

**Calendar (7):**
* **SPY (American):** at the same strike, a longer expiry is worth at least a shorter one: the long-dated holder can do
  everything the short-dated holder can. Test: bid(short) ≤ ask(long).
* **SPX (European):** the price rule can fail for European options (deep ITM puts, dividends). So the check is on the surface:
  total implied variance w = σ²T must not fall with maturity at fixed log-moneyness k = ln(K/F). Checked on a grid of k from
  −15% to +10% across adjacent expiries: 0 of 145 points fail. It is a check on the fitted smile, not a quote filter.

Each violation is resolved by dropping the single quote with the largest violation, then re-testing, until none remain.
A **stale** flag (last trade before 11 Dec) marks 624 SPX and 778 SPY survivors. It is kept, not dropped, because a quote can
be live without a trade. See `figures/data_cleaning_spy.png` and `results/data_cleaning.csv`.

## Price-history checks
No duplicate dates. 103 missing weekdays = market holidays. SPY/SPX ratio stays within 0.0991–0.1005 (no splits).
The extremes are real: −12.8% SPX on 16 Mar 2020, VIX 82.7, T-bill −0.10% in 2020. Closes are unadjusted on purpose,
because strikes are set on raw prices.
