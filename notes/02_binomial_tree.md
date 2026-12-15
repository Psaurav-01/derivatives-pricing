# Stage 2: Binomial tree and American options

## Concept note

**CRR tree.** Split T into N steps of dt. Each step the stock goes up by u = e^{σ√dt} or down by
d = 1/u. The risk-neutral up-probability p = (e^{(r−q)dt} − d)/(u − d) makes the stock's expected
growth equal the risk-free rate. Price by backward induction: V = e^{−r dt}[p V_up + (1−p) V_down].
For an American option, at every node take max(continuation value, exercise value).

**Convergence.** The European tree converges to Black-Scholes at rate about 1/N, with an odd-even zigzag
because the strike falls between nodes differently for odd and even N (left panel of
`figures/stage2_tree_convergence_and_ee_premium.png`). Fixes: average N and N+1, or use Leisen-Reimer.

**When to exercise early.**
* **Call, no dividends: never.** Exercising pays K now instead of later, losing interest on K, and throws
  away the option's insurance (time) value. Both say wait (Merton, 1973).
* **Put: sometimes.** Exercising receives K now and earns interest on it, but throws away the insurance value.
  When the put is deep in the money, the interest wins.
* **Call with a dividend: just before the ex-date, maybe.** The stock drops by D at ex-date, and an option
  holder doesn't receive D. Exercising the instant before captures D. It is optimal only if
  D > (interest on K until expiry) + (time value given up), so only deep ITM calls with a dividend before expiry.

**Discrete dividends: escrowed model.** Build the tree on S* = S − PV(dividends before expiry), which is GBM.
The actual stock at a node is S* + PV(dividends still to come). Exercise is checked on the actual stock.

**Real-data result** (`scripts/stage2_real_data.py`, SPY chain at the Fri 11 Dec 2026 close).
SPY options are American and SPX options are European on the same index. So we take each SPY option's vol
from the SPX smile at the same log-moneyness and maturity (linear in total variance across expiries). We then
price it on a 300-step tree with SPY's projected quarterly dividends (1.99 on 18 Dec 2026, then 1.80, 1.90 ...).
* 986 SPY options after cleaning: mean absolute error **$0.47**, **44.2%** inside the bid-ask spread,
  with no SPY-specific fitting.
* Deep ITM puts (K/F > 1.05): the European price is **$4.78 too low** on average. The American tree cuts this to
  **$0.05**. That gap is the early-exercise premium the market is paying for.
* Short-dated ITM calls carry about $1.40 of early-exercise value from the 18 Dec dividend.
* Known bias: calls come out about $0.45 to $0.80 low at every strike, most likely because of a slightly low SPY spot
  from weekend quotes, or SPX vol sitting slightly below SPY vol.

## Interview questions

1. Why is it never optimal to exercise an American call early on a non-dividend-paying stock? When does that change?
2. Derive the risk-neutral probability in a CRR tree. What happens if p falls outside (0, 1)?
3. Why does the CRR price zigzag as N increases, and how would you fix it?
4. How would you handle a discrete cash dividend in a tree? What goes wrong if you just subtract D from every node?
5. Put-call parity is an equality for European options. What does it become for American options?
