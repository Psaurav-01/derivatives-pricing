# Stage 5: Ten years of delta hedging (Jan 2016 – Dec 2026)

## Concept note

**What delta hedging leaves you with.** A delta-hedged option has no first-order exposure to the stock. What is left
is a bet on volatility. For a short option hedged at the implied vol σ_imp, the P&L over each small step is

    dP&L ≈ ½ Γ S² (σ_imp² − σ_realised²) dt

So you earn theta when the market is quiet and pay gamma when it moves. Summed to expiry, the hedged seller makes
money if realised vol < implied vol, weighted by gamma (most heavily near the strike and close to expiry).

**Variance risk premium.** Implied vol is usually above the vol that is later realised. Option buyers pay for
insurance, and sellers demand compensation for crash risk. VIX is the 30-day variance-swap rate, so VIX² −
realised² is the payoff of the purest form of this trade.

**Discrete hedging.** Hedging daily, not continuously, adds noise with zero mean and a std that grows as the
hedge interval grows (∝ √Δt). Weekly hedging is not "worse on average", it is *riskier*.

## Set-up (`scripts/stage5_hedging_backtest.py`)
* Data: SPX, VIX, 13-week T-bill and SPY dividends, daily, 4 Jan 2016 – 11 Dec 2026 (Yahoo).
* First trading day of each month (131 trades, 4 Jan 2016 – 2 Dec 2026): sell a 30-day ATM SPX call at σ = VIX,
  delta-hedge daily (and separately weekly) at that σ, cash at the T-bill rate, dividend yield = trailing 12-month SPY yield.
  For 2016 only, the calendar-2016 yield is used (no full trailing year yet: a small, disclosed look-ahead).
* Daily: VIX vs realised SPX vol over the following 30 calendar days (2,731 observations).

## Results

| Metric | Value |
|---|---|
| VIX above next-30-day realised vol | **83.6% of days**; mean premium **3.6 vol pts** (median 4.7) |
| Mean VIX at sale vs mean realised over the trade | 18.5% vs 15.0% |
| Short ATM call at VIX, daily hedge: mean P&L | **18.9% of premium**, 37.8 bp of spot per month, hit rate 80.9% |
| Annualised Sharpe | 2.19 (overstated, see below) |
| P&L std: daily hedge / weekly / unhedged | 60 / 83 / 253 bp: daily hedging removes ~94% of the variance |
| R² of P&L on σ_imp² − σ_realised² | 0.51: the theory explains half the variation; the rest is gamma path-dependence |
| Worst months | Mar 2020 (−287 bp: sold at 33.4, realised 95.4), Apr 2025 (−192 bp), Feb 2018 "Volmageddon" (−103 bp) |
| **Sensitivity: sold at an ATM-vol proxy (0.80 × VIX)** | mean **−2.2 bp**, hit rate 58.8%, Sharpe −0.14 |

**The honest reading.** The variance risk premium is real and persistent: implied beat realised on 84% of days. But VIX is
*not* the price of an ATM option. It includes the skew (on 11 Dec, VIX 23.25 vs ATM 18.70, a ratio of 0.80). Selling ATM
at a realistic ATM vol earned roughly nothing over ten years. The premium is concentrated in the OTM puts, which is the
skew from Stage 4. To harvest it you have to sell the wings (or a variance swap), and that is exactly where the crash risk
(March 2020) sits. The ATM-proxy ratio is from one day, so treat it as an illustration, not a precise estimate.

## Interview questions

1. You sell an option and delta-hedge it. What is your P&L driven by? Write the formula.
2. What is the variance risk premium, and why does it exist?
3. Why does hedging less often not change the expected P&L, but increase its variance?
4. Why is selling ATM options at VIX not a fair backtest? Where does the variance risk premium actually live?
5. What happened to short-vol strategies in Feb 2018 and Mar 2020? What risk does a Sharpe ratio miss here?
