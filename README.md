# Derivative Pricing on Real Market Data

Black-Scholes, binomial trees, Monte Carlo and implied volatility, built from scratch in Python and tested
against **real SPX and SPY option quotes** and **ten years of S&P 500, VIX and T-bill history**
(4 Jan 2016 – 11 Dec 2026).

Every model is checked twice: against a textbook or closed-form answer in the unit tests (60 tests), and against
the market.
"Data snapshot from Yahoo Finance (14 Dec 2026), included for reproducibility only."

## Results

| Stage | What it does | Data | Headline result |
|---|---|---|---|
| 1. Black-Scholes | Pricer and Greeks; forward and discount rate read from put-call parity, model-free | SPX chain, 11 Dec 2026 | Parity fit within **~$1** per expiry; implied rates **4.1–5.1%** vs T-bill 4.25%. One flat vol misprices 10%-OTM puts by up to **90%** |
| 2. Binomial tree | CRR tree, American exercise, discrete dividends (escrowed model) | 986 SPY American options, vols from the SPX smile | Mean error **$0.47**, **44%** inside the bid-ask with no SPY fitting. Deep ITM puts: European price **$4.78** too low, American tree **$0.05** off |
| 3. Monte Carlo | Antithetic and control variates, arithmetic Asian, Longstaff-Schwartz | SPX and SPY inputs | Variance reduction **16.5x** (European), **8,200x** (Asian with geometric control). LSM matches the tree within **$0.04** |
| 4. Implied vol | Newton/Brent IV, smile and term structure, VIX rebuilt with the Cboe formula | 1,833 SPX quotes | Call-put vol gap **9.5 bp** (median). VIX rebuilt **22.04** vs actual 23.25. Skew decays as **T^−0.34** |
| 5. Hedging backtest | Sell a 30-day ATM SPX call monthly, delta-hedge daily, 2016–2026 | 131 trades, 2,731 days | VIX > next-30-day realised on **84%** of days (+3.6 vol pts). Hedging removes **94%** of P&L variance. Edge is **18.9%** of premium at VIX but **~0** at ATM vol: the premium lives in the skew |

**Data cleaning:** 2,593 → 2,141 SPX and 2,558 → 1,671 SPY quotes after zero-bid, spread, intrinsic-floor,
strike-monotonicity, convexity and calendar no-arbitrage tests, all on executable bid/ask prices.
Details: [`notes/00_data_and_cleaning.md`](notes/00_data_and_cleaning.md).

## Charts

**The SPX volatility smile from real quotes.** Short-dated OTM puts trade 14 vol points above ATM. The skew
flattens with maturity, and ATM vol stays flat at about 19%.

![SPX implied volatility smile](figures/stage4_spx_smile.png)

**Ten years of selling and delta-hedging SPX options.** Sold at VIX, the strategy looks like a steady earner, with the
March 2020 hit. Sold at a realistic ATM vol, the edge disappears. VIX includes the skew, so the variance risk premium
sits in the OTM puts, not at the money.

![Cumulative P&L of delta-hedged short calls](figures/stage5_cumulative_pnl.png)

More charts in [`figures/`](figures/): the BS flat-vol error, tree convergence and early-exercise premium,
MC convergence, ATM term structure and skew decay, VIX vs realised vol, and the cleaning of SPY quotes.

## Data

All from Yahoo Finance via `yfinance`, downloaded 14 Dec 2026, committed in `data/raw/` so every result is reproducible.

| Data | Period |
|---|---|
| SPX, SPY (unadjusted) + SPY dividends, VIX, 13-week T-bill, daily | 4 Jan 2016 – 11 Dec 2026 (2,752 trading days) |
| SPX option chain (European) and SPY option chain (American), 8 expiries each | Snapshot at the Fri 11 Dec 2026 close |

Free sources don't offer historical option quotes, so the 10-year work uses the underlying, VIX and rates, and the
option-level work uses one real snapshot.

## Limitations

* One option snapshot, taken over a weekend: some quotes are stale, and the quotes sit ~40 SPX points away from the
  printed close. Everything prices off the parity-implied forward to handle this.
* SPY calls come out ~$0.5–0.8 below market in Stage 2: likely the quote-time spot or SPX vol sitting slightly below SPY vol.
* Stage 5 uses VIX as the historical implied vol. The ATM proxy (0.80 × VIX) comes from a single day, so it is an
  illustration, not an estimate. The 2016 dividend yield uses the calendar-2016 figure (a small disclosed look-ahead).
* No transaction costs in the hedging backtest.

## Repository layout

```
src/pricing/
  black_scholes.py   price, Greeks, implied vol (Newton + Brent)
  binomial.py        CRR tree, American exercise, cash dividends
  monte_carlo.py     European/Asian MC, antithetic and control variates, Longstaff-Schwartz
  market.py          load data, clean chains, no-arbitrage filters, parity forwards
  surface.py         SPX smile, vol surface, calendar check, VIX formula
  hedging.py         discrete delta-hedging of a short option
scripts/             fetch data, one script per stage, run_all.py
tests/               60 unit tests (pytest)
notes/               concept notes and interview questions per stage
results/             CSV outputs     figures/   charts
data/raw/            the market-data snapshot
```

## Run it

```bash
pip install -r requirements.txt
pytest                         # 60 tests
python scripts/run_all.py      # rebuilds every result and chart from data/raw
python scripts/fetch_options.py  # optional: download a fresh snapshot
```
