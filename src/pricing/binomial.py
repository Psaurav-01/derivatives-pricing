"""Cox-Ross-Rubinstein binomial tree for European and American options.

Supports a continuous dividend yield q and discrete cash dividends. Cash dividends
use the escrowed-dividend model (Hull, ch. 21): the tree is built on
S* = S - PV(dividends before expiry), which follows GBM, and the actual stock at a
node is S* + PV(dividends still to come). Early exercise is checked on the actual
stock, so a call can be exercised just before an ex-dividend date.
"""

from __future__ import annotations

import numpy as np


def _pv_divs(dividends, t, r, T):
    """PV at time t of the cash dividends paid in (t, T]."""
    return sum(a * np.exp(-r * (ti - t)) for ti, a in dividends if t < ti <= T)


def crr_price(S, K, T, r, sigma, option="put", american=True, steps=500, q=0.0, dividends=()):
    """Price one option on a CRR tree.

    dividends: iterable of (time_in_years, cash_amount) for ex-dates before expiry.
    """
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    dividends = [(float(t), float(a)) for t, a in dividends if 0 < t <= T]
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1.0 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("risk-neutral probability outside (0,1): use more steps")
    disc = np.exp(-r * dt)
    sign = 1.0 if option == "call" else -1.0

    s_star0 = S - _pv_divs(dividends, 0.0, r, T)
    j = np.arange(steps + 1)
    s_star = s_star0 * u**j * d ** (steps - j)
    V = np.maximum(sign * (s_star - K), 0.0)  # no dividends left at expiry

    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1 - p) * V[:-1])
        if american:
            j = np.arange(i + 1)
            stock = s_star0 * u**j * d ** (i - j) + _pv_divs(dividends, i * dt, r, T)
            V = np.maximum(V, sign * (stock - K))
    return float(V[0])


def early_exercise_premium(S, K, T, r, sigma, option="put", steps=500, q=0.0, dividends=()):
    """American minus European price on the same tree."""
    kw = dict(steps=steps, q=q, dividends=dividends)
    return (crr_price(S, K, T, r, sigma, option, True, **kw)
            - crr_price(S, K, T, r, sigma, option, False, **kw))
