"""Discrete delta hedging of a short European option on a real price path.

Sell the option at the implied vol, then on every hedge date hold the Black-Scholes delta
(computed at the implied vol) in the underlying, financing everything in a cash account
at the risk-free rate. The underlying pays a continuous dividend yield q on the shares held.
The final P&L isolates the volatility bet:

    P&L  ~  1/2 * sum_t  Gamma_t * S_t^2 * (sigma_implied^2 - sigma_realised,t^2) * dt

so a short, delta-hedged option earns money when realised vol comes in below implied.
"""

from __future__ import annotations

import numpy as np

from pricing import black_scholes as bs


def hedge_short_option(S, t_years, r, q, sigma_imp, K, option="call", hedge_every=1):
    """Run one hedged trade.

    S         : underlying prices on each trading day, from trade date to expiry (inclusive)
    t_years   : time of each of those days in years since the trade date (t_years[0] = 0)
    r, q      : risk-free rate and dividend yield, constant over the trade (decimals)
    sigma_imp : implied vol the option is sold at, and the vol used for every hedge delta
    hedge_every : rebalance every n-th day (1 = daily)

    Returns a dict with P&L, premium, payoff and realised vol.
    """
    S = np.asarray(S, float)
    t = np.asarray(t_years, float)
    T = t[-1]
    premium = float(bs.price(S[0], K, T, r, sigma_imp, option, q))
    cash = premium
    shares = 0.0
    for i in range(len(S) - 1):
        if i % hedge_every == 0:
            target = float(bs.delta(S[i], K, T - t[i], r, sigma_imp, option, q))
            cash -= (target - shares) * S[i]
            shares = target
        dt = t[i + 1] - t[i]
        cash *= np.exp(r * dt)
        cash += shares * S[i] * (np.exp(q * dt) - 1)  # dividends on shares held
    payoff = max(S[-1] - K, 0.0) if option == "call" else max(K - S[-1], 0.0)
    pnl = cash + shares * S[-1] - payoff
    log_ret = np.diff(np.log(S))
    realised = float(np.sqrt(np.sum(log_ret**2) / T)) if T > 0 else np.nan
    return {"premium": premium, "payoff": payoff, "pnl": float(pnl),
            "realised_vol": realised, "unhedged_pnl": premium * np.exp(r * T) - payoff}
