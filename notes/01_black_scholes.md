# Stage 1: Black-Scholes and the Greeks

## Concept note

**Model.** Under the risk-neutral measure, dS = (r − q)S dt + σS dW. Discount the expected payoff at r:

    C = S e^{-qT} N(d1) − K e^{-rT} N(d2)
    P = K e^{-rT} N(−d2) − S e^{-qT} N(−d1)
    d1 = [ln(S/K) + (r − q + σ²/2)T] / (σ√T),   d2 = d1 − σ√T

* N(d2) is the risk-neutral probability that the call finishes in the money.
* N(d1) is that same probability measured with the stock as numeraire, and e^{-qT}N(d1) is the call's delta.

**Put-call parity** holds without any model: C − P = S e^{-qT} − K e^{-rT}.
It is the reason several Greeks are shared:

| Greek | Call vs put | Why |
|---|---|---|
| Delta | Δc − Δp = e^{-qT} | differentiate parity once in S |
| Gamma | identical | the right side of parity is linear in S, so its 2nd derivative is 0 |
| Vega | identical | the right side of parity has no σ in it |
| Rho | ρc − ρp = K T e^{-rT} | differentiate parity in r |

**Theta.** For a long call, theta has two pieces:
1. −S e^{-qT} φ(d1) σ / (2√T): the option's time value decays as there is less time for favourable moves. This is the dominant piece and it is largest at the money and near expiry.
2. −r K e^{-rT} N(d2): as time passes, the PV of the strike you will pay rises, which hurts the call.

Both are negative, so a long call on a non-dividend stock always has theta < 0.
Exceptions to "theta is negative" are a deep in-the-money European put (waiting delays receiving K, so it can gain value as time passes) and a call on a stock with a high dividend yield.

**Gamma-theta trade-off.** The BS PDE, with delta hedging, gives
θ + ½σ²S²Γ + (r − q)SΔ − rV = 0. Being long gamma means paying theta. A delta-hedged long option makes money when realised vol is greater than implied vol.

**How the code is checked** (`tests/test_black_scholes.py`, 24 tests):
Hull Ex. 15.6 (4.76 / 0.81), parity to 1e-10 across 18 cases, no-arbitrage bounds, and every Greek against a central finite-difference bump.

## Interview questions

1. Why are gamma and vega the same for a call and a put with the same strike and expiry? Derive it from put-call parity.
2. What do N(d1) and N(d2) mean? Which one is the probability of exercise, and under which measure?
3. Can theta be positive? Give an example.
4. You are long a delta-hedged ATM straddle. Realised vol is 25% and implied vol was 20%. Did you make or lose money, and which Greeks explain it?
5. Where does gamma peak, as a function of spot and of time to expiry? Why does that matter for a dealer hedging near expiry?

---

# Stage 1b: Black-Scholes against real SPX quotes

**Data.** Yahoo Finance snapshot of the SPX option chain at the Fri 11 Dec 2026 close
(8 expiries, 10 days to 1 year, 2,321 two-sided quotes after cleaning), VIX close 23.25%,
13-week T-bill 4.245%. Script: `scripts/stage1_real_data.py`.

**Forward from parity, no model.** Long call + short put at strike K pays S_T − K in every
state, so it *is* a forward: C − P = DF·(F − K). Regressing C − P on K across strikes gives
slope −DF and intercept DF·F. Dividends and funding are captured automatically.
Result: the fit is within ~$1 per expiry, with implied rates of 4.1–5.1% for expiries of 4 weeks or more (vs the T-bill at 4.25%); the 10- and 19-day fits are noisier (5.3–7.1%), because a tiny discount effect is hard to measure over days.
The implied forward sits ~40 points above the 7,066 close, because the quotes were not taken exactly
at the close. This is why desks price off the parity forward, not the printed spot.

**One flat vol fails.** At VIX (23.25%), BS overprices ATM options by ~20% (ATM implied vol is ~19%).
It underprices 10%-OTM puts by up to 90% at short maturities ($0.39 vs $3.77 at 10 days).
VIX sits above ATM vol because it is the 30-day variance-swap rate, built from the whole strip of OTM
options weighted by 1/K². The low-strike puts carry the most weight and the highest vols (the skew).

## Interview questions (1b)

1. How would you get the forward and the discount rate from an option chain without a model?
2. Why might the parity-implied rate differ from the T-bill yield?
3. Why is VIX usually above ATM implied vol, and when could it be below?
4. Why is the parity regression not exact for SPY options, while it is for SPX?
