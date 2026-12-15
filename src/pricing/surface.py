"""Implied-vol smiles from a European chain, and a simple surface across maturities."""

from __future__ import annotations

import numpy as np

from pricing import black_scholes as bs
from pricing import market


def spx_smile(snap):
    """Out-of-the-money implied vols per SPX expiry, keyed by log-moneyness k = ln(K/F)."""
    S, r = snap["spot"]["SPX"], snap["risk_free_rate"]
    chain = market.clean_european(snap["chains"]["SPX"], S, r)
    fwd = market.parity_forwards(chain, S, r)
    smiles = []
    for _, f in fwd.iterrows():
        g = chain[chain["expiry"] == f["expiry"]]
        # out-of-the-money side only: puts below F, calls above
        g = g[((g["type"] == "put") & (g["strike"] < f["forward"])) |
              ((g["type"] == "call") & (g["strike"] >= f["forward"]))]
        g = g[np.abs(np.log(g["strike"] / f["forward"])) <= 0.25]
        iv = [bs.implied_vol(m, f["forward"] * f["DF"], k, f["T"], f["implied_rate"], o)
              for m, k, o in zip(g["mid"], g["strike"], g["type"])]
        k = np.log(g["strike"].to_numpy() / f["forward"])
        ok = np.isfinite(iv)
        order = np.argsort(k[ok])
        smiles.append({"T": f["T"], "k": k[ok][order], "iv": np.asarray(iv)[ok][order],
                       "rate": f["implied_rate"], "expiry": f["expiry"],
                       "forward": f["forward"], "DF": f["DF"]})
    return sorted(smiles, key=lambda s: s["T"])


def surface_vol(smiles, k, T):
    """Linear in total variance across maturities, flat vol outside the grid."""
    Ts = np.array([s["T"] for s in smiles])
    w = np.array([np.interp(k, s["k"], s["iv"]) ** 2 * s["T"] for s in smiles])
    if T <= Ts[0]:
        return float(np.sqrt(w[0] / Ts[0]))
    if T >= Ts[-1]:
        return float(np.sqrt(w[-1] / Ts[-1]))
    i = np.searchsorted(Ts, T)
    a = (T - Ts[i - 1]) / (Ts[i] - Ts[i - 1])
    return float(np.sqrt(((1 - a) * w[i - 1] + a * w[i]) / T))


def calendar_violations(smiles, k_grid=np.linspace(-0.15, 0.10, 26), tol=1e-5):
    """European calendar check: total implied variance w(k, T) = sigma^2 T must not fall
    as T grows at a fixed log-moneyness k = ln(K/F). A fall means a calendar spread
    (sell the short-dated, buy the long-dated, both at the same forward-moneyness) is
    worth less than zero.

    Returns one row per adjacent pair of expiries and grid point where w falls by more than tol.
    """
    import pandas as pd

    rows = []
    for a, b in zip(smiles[:-1], smiles[1:]):
        for k in k_grid:
            if not (a["k"][0] <= k <= a["k"][-1] and b["k"][0] <= k <= b["k"][-1]):
                continue
            wa = np.interp(k, a["k"], a["iv"]) ** 2 * a["T"]
            wb = np.interp(k, b["k"], b["iv"]) ** 2 * b["T"]
            rows.append({"short_expiry": a["expiry"], "long_expiry": b["expiry"], "k": round(k, 3),
                         "w_short": wa, "w_long": wb, "violation": wa - wb > tol})
    return pd.DataFrame(rows)


def vix_from_chain(chain, forwards, expiry, valuation_T=None):
    """Cboe VIX-style variance for one expiry from a cleaned European chain.

    sigma^2 = (2/T) * sum_i (dK_i / K_i^2) * e^{rT} * Q(K_i)  -  (1/T) * (F/K0 - 1)^2
    K0 = first strike at or below F; Q = put mid below K0, call mid above, average at K0.
    Cboe also stops after two consecutive zero bids; our cleaned chain has no zero bids.
    Returns (variance, T, number of strikes used).
    """
    f = forwards.set_index("expiry").loc[expiry]
    F, DF, T = f["forward"], f["DF"], f["T"]
    g = chain[chain["expiry"] == expiry]
    calls = g[g["type"] == "call"].set_index("strike")["mid"]
    puts = g[g["type"] == "put"].set_index("strike")["mid"]
    strikes = np.array(sorted(set(calls.index) | set(puts.index)))
    K0 = strikes[strikes <= F].max()
    Q = {}
    for K in strikes:
        if K < K0 and K in puts.index:
            Q[K] = puts[K]
        elif K > K0 and K in calls.index:
            Q[K] = calls[K]
        elif K == K0 and K in puts.index and K in calls.index:
            Q[K] = 0.5 * (puts[K] + calls[K])
    Ks = np.array(sorted(Q))
    dK = np.gradient(Ks)
    dK[0], dK[-1] = Ks[1] - Ks[0], Ks[-1] - Ks[-2]
    qv = np.array([Q[k] for k in Ks])
    var = (2 / T) * np.sum(dK / Ks**2 * qv) / DF - (1 / T) * (F / K0 - 1) ** 2
    return float(var), float(T), len(Ks)


def vix_30d(chain, forwards, near, nxt):
    """Interpolate near- and next-term variance to 30 days, as Cboe does. Returns VIX in %."""
    v1, T1, n1 = vix_from_chain(chain, forwards, near)
    v2, T2, n2 = vix_from_chain(chain, forwards, nxt)
    T30 = 30 / 365
    w = (T2 - T30) / (T2 - T1)
    var30 = (T1 * v1 * w + T2 * v2 * (1 - w)) / T30
    return 100 * np.sqrt(var30), {"near": near, "near_vol_%": 100 * np.sqrt(v1), "near_strikes": n1,
                                  "next": nxt, "next_vol_%": 100 * np.sqrt(v2), "next_strikes": n2}
