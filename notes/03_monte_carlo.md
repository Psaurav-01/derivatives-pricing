# Stage 3: Monte Carlo and variance reduction

## Concept note

**Idea.** Price = e^{−rT} E^Q[payoff]. Simulate N risk-neutral paths, average the discounted payoffs.
By the central limit theorem the standard error is σ_payoff / √N: to halve the error you need 4x the
paths. This holds whatever the dimension, which is why MC wins for path-dependent and many-asset products.
**Variance reduction** attacks σ_payoff instead of N.

**Antithetic variates.** Pair each draw z with −z. If the payoff is monotone in z, the pair is negatively
correlated, so their average has lower variance. Average each pair *before* computing the standard error:
the pairs are independent, the individual draws are not.

**Control variates.** Find X correlated with the payoff Y whose mean is known exactly, and use
Y − β(X − E[X]) with β = Cov(Y, X) / Var(X). Variance falls by a factor 1/(1 − ρ²).
* European call: X = discounted terminal stock, E[X] = S e^{−qT}.
* Arithmetic Asian call: X = geometric Asian call, which has a closed form (Kemna-Vorst) and ρ ≈ 0.9999.

**Longstaff-Schwartz (LSM) for American options.** Go backwards through exercise dates. At each one,
regress the discounted realised future cash flow on polynomials of S (in-the-money paths only) to estimate
the continuation value, and exercise where the payoff beats it. The estimate is biased low, because the
regression rule is slightly suboptimal.

**Real-data results** (`scripts/stage3_monte_carlo.py`, 100,000 paths, inputs from the 11 Dec 2026 snapshot).

| Product | Method | Std error | Variance reduction |
|---|---|---|---|
| SPX 7150 call, 63d, vol 18.8% (BS 220.45) | Plain | 1.07 | 1x |
| | Antithetic | 0.81 | 1.7x |
| | Control variate (stock) | 0.53 | 4.1x |
| | Antithetic + control | 0.26 | 16.5x |
| SPX arithmetic Asian call, 63d ATM | Plain | 0.59 | 1x |
| | Geometric Asian control | 0.0065 | **8,200x** |

LSM vs the Stage 2 tree on real SPY puts (98 days, vols from the SPX smile, dividends included):
the agreement is within $0.04 at every strike, inside 1 standard error. Deep ITM (785 strike), both give 79.9
against a market of 77.90/81.78, while the European price is 74.7.

## Interview questions

1. How does Monte Carlo error scale with the number of paths? With the number of assets?
2. Why do antithetic variates work, and when can they fail to help?
3. Derive the optimal control-variate coefficient. What variance reduction do you get for correlation ρ?
4. Why is the geometric Asian such a good control for the arithmetic Asian?
5. Explain Longstaff-Schwartz. Why is it biased low, and how would you get an upper bound?
