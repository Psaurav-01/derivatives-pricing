# Stage 4: The implied volatility smile

## Concept note

**Implied vol** is the σ that makes Black-Scholes match the market price. It is a quoting convention, not
a forecast: a way to compare option prices across strikes and expiries on one scale. If BS were the true
model, every strike and expiry would give the same σ. The pattern by strike is the **smile/skew**, and the
pattern by expiry is the **term structure**. Together they form the **surface**.

**Solving for it.** Price is monotone in σ (vega > 0), so there's exactly one root.
* Newton: σ ← σ − (BS(σ) − price)/vega. Quadratic convergence, about 5 iterations, but vega → 0 deep in the wings.
* Brent: bracketing, always converges, slower. Production code uses Newton with a Brent fallback.
* Invert on the **parity forward** (S_eff = F·DF), so no dividend or spot assumption enters.

**Why equity index skew exists.** OTM puts are bid up because (1) investors pay for crash insurance, (2) vol rises
when the market falls (leverage effect, spot-vol correlation strongly negative), and (3) returns have a fat left tail.
Since 1987, the SPX smile has been a downward skew, not a symmetric smile.

**Skew and maturity.** Short-dated skew is steep: over a few days, a crash is a big move relative to normal
diffusion. Over longer horizons, the averaging of returns makes it look more normal, so skew flattens. Diffusion
models imply roughly 1/√T. Real data decays more slowly, which is one argument for jumps or rough volatility.

**VIX** = √ of the 30-day variance-swap rate, from the Cboe formula
σ² = (2/T) Σ (ΔK/K²) e^{rT} Q(K) − (1/T)(F/K0 − 1)², interpolated between the two expiries bracketing 30 days.
The 1/K² weights put the most weight on low strikes, which carry the highest vols, so VIX > ATM vol.

## Real-data results (`scripts/stage4_vol_smile.py`, SPX, 11 Dec 2026 close)

| Check | Result |
|---|---|
| Implied vols computed | 1,833 (cleaned quotes within ±30% of the forward) |
| Newton vs Brent | Newton ~1.5–2x faster (about 0.8–0.9 vs 1.5–1.8 ms per option, varies by run); median 5 Newton iterations; 36 wing quotes needed the fallback |
| Parity check: call vol vs put vol, same strike (422 pairs within ±5%) | median gap **9.5 bp** of vol, 90th percentile 32 bp |
| ATM vol term structure | flat: 18.6% to 19.1% from 10 days to 1 year |
| Skew (vol points lost per +10% moneyness) | 10.9 at 10 days → 3.2 at 1 year |
| 90% put vol minus ATM | +14.0 vol pts at 10 days, +3.3 at 1 year |
| Skew decay | ∝ T^−0.34 (slower than the 1/√T diffusion rule) |
| VIX rebuilt from our cleaned chain | **22.04** vs VIX close 23.25 vs 30-day ATM 18.70 |
| Yahoo's own `impliedVolatility` column | 2.7 vol pts above ours on average near the money: don't use it |

The VIX gap of 1.2 points comes from two sources: (1) Yahoo lists fewer far-OTM strikes than Cboe uses, and the formula is
very sensitive to the deep put wing; (2) the quotes and the VIX close are not from exactly the same moment
(the same ~40-point timing offset seen in Stage 1b).

## Interview questions

1. What is implied volatility, and why is it not a forecast of future volatility?
2. Why does the SPX have a downward skew? Why didn't it before 1987?
3. Why must the call and put at the same strike and expiry have the same implied vol? What does a gap tell you?
4. How does skew change with maturity, and why?
5. How is VIX calculated, and why is it usually above ATM implied vol?
