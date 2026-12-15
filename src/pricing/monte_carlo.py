"""Monte Carlo pricing under GBM, with variance reduction and Longstaff-Schwartz.

Every estimator returns (price, standard_error) so its accuracy is explicit.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _normals(rng, n, steps, antithetic):
    if antithetic:
        z = rng.standard_normal((n // 2, steps))
        return np.vstack([z, -z])
    return rng.standard_normal((n, steps))


def _mean_se(x):
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


def european(S, K, T, r, sigma, option="call", q=0.0, n=100_000, antithetic=False,
             control_variate=False, seed=0):
    """European option by MC on the terminal price.

    antithetic: pair each draw z with -z.
    control_variate: use the discounted stock price, whose mean S e^{-qT} is known,
    with the regression-optimal coefficient.
    """
    rng = np.random.default_rng(seed)
    z = _normals(rng, n, 1, antithetic)[:, 0]
    ST = S * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)
    sign = 1.0 if option == "call" else -1.0
    payoff = np.exp(-r * T) * np.maximum(sign * (ST - K), 0.0)
    if antithetic:  # average each pair first: pairs are independent, draws are not
        h = len(payoff) // 2
        payoff = 0.5 * (payoff[:h] + payoff[h:])
        ST = 0.5 * (ST[:h] + ST[h:])
    if control_variate:
        X = np.exp(-r * T) * ST
        EX = S * np.exp(-q * T)
        c = np.cov(payoff, X)
        beta = c[0, 1] / c[1, 1]
        payoff = payoff - beta * (X - EX)
    return _mean_se(payoff)


def _paths(S, T, r, sigma, q, n, steps, rng, antithetic=False):
    dt = T / steps
    z = _normals(rng, n, steps, antithetic)
    log_inc = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    return S * np.exp(np.cumsum(log_inc, axis=1))  # columns: t = dt, 2dt, ..., T


def geometric_asian_call(S, K, T, r, sigma, q=0.0, steps=63):
    """Closed form for a discretely monitored geometric-average Asian call (Kemna-Vorst)."""
    n = steps
    t = T * np.arange(1, n + 1) / n
    mu = np.log(S) + (r - q - 0.5 * sigma**2) * t.mean()
    var = sigma**2 * T * (n + 1) * (2 * n + 1) / (6 * n**2)
    d1 = (mu - np.log(K) + var) / np.sqrt(var)
    d2 = d1 - np.sqrt(var)
    return float(np.exp(-r * T) * (np.exp(mu + 0.5 * var) * norm.cdf(d1) - K * norm.cdf(d2)))


def asian_call(S, K, T, r, sigma, q=0.0, steps=63, n=100_000, control_variate=True, seed=0):
    """Arithmetic-average Asian call. Control: the geometric Asian, known in closed form."""
    rng = np.random.default_rng(seed)
    P = _paths(S, T, r, sigma, q, n, steps, rng)
    disc = np.exp(-r * T)
    arith = disc * np.maximum(P.mean(axis=1) - K, 0.0)
    if not control_variate:
        return _mean_se(arith)
    geo = disc * np.maximum(np.exp(np.log(P).mean(axis=1)) - K, 0.0)
    c = np.cov(arith, geo)
    beta = c[0, 1] / c[1, 1]
    adj = arith - beta * (geo - geometric_asian_call(S, K, T, r, sigma, q, steps))
    return _mean_se(adj)


def lsm_american(S, K, T, r, sigma, option="put", q=0.0, steps=50, n=100_000, dividends=(),
                 seed=0, degree=3):
    """American option by Longstaff-Schwartz least-squares Monte Carlo.

    Cash dividends use the escrowed model, as in the binomial tree. At each exercise date,
    regress the discounted future cash flow on polynomials of the stock price, using
    in-the-money paths only, and exercise where the immediate payoff beats that estimate.
    The estimate is biased slightly low, because the exercise rule is suboptimal.
    """
    rng = np.random.default_rng(seed)
    dividends = [(t, a) for t, a in dividends if 0 < t <= T]
    pv = lambda t: sum(a * np.exp(-r * (ti - t)) for ti, a in dividends if ti > t)
    dt = T / steps
    times = dt * np.arange(1, steps + 1)
    star = _paths(S - pv(0.0), T, r, sigma, q, n, steps, rng, antithetic=True)
    stock = star + np.array([pv(t) for t in times])
    sign = 1.0 if option == "call" else -1.0
    exercise = np.maximum(sign * (stock - K), 0.0)

    cash = exercise[:, -1].copy()
    for i in range(steps - 2, -1, -1):
        cash *= np.exp(-r * dt)
        itm = exercise[:, i] > 0
        if itm.sum() < degree + 2:
            continue
        x = stock[itm, i] / K
        coef = np.polyfit(x, cash[itm], degree)
        cont = np.polyval(coef, x)
        ex_now = exercise[itm, i] > cont
        idx = np.flatnonzero(itm)[ex_now]
        cash[idx] = exercise[idx, i]
    cash *= np.exp(-r * dt)
    value, se = _mean_se(cash)
    return max(value, max(sign * (S - K), 0.0)), se
