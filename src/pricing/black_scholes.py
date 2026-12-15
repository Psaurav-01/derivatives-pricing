"""Black-Scholes-Merton pricing and Greeks for European options.

Model: under the risk-neutral measure the stock follows
    dS = (r - q) S dt + sigma S dW
with constant rate r, continuous dividend yield q and volatility sigma.

Conventions
-----------
* T is time to expiry in years, sigma and r are annualised decimals.
* vega and rho are per 1.00 change (multiply by 0.01 for "per 1 vol point").
* theta is per year (divide by 365 for "per calendar day").
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _check_type(option: str) -> str:
    option = option.lower()
    if option not in ("call", "put"):
        raise ValueError("option must be 'call' or 'put'")
    return option


def d1_d2(S, K, T, r, sigma, q=0.0):
    """Return (d1, d2).

    d2 is the risk-neutral probability-space z-score of finishing in the money;
    d1 = d2 + sigma*sqrt(T) is the same thing under the stock measure.
    """
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    if np.any(T <= 0) or np.any(sigma <= 0):
        raise ValueError("T and sigma must be positive")
    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t


def price(S, K, T, r, sigma, option="call", q=0.0):
    """Black-Scholes-Merton price of a European call or put."""
    option = _check_type(option)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)
    if option == "call":
        return S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
    return K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)


def delta(S, K, T, r, sigma, option="call", q=0.0):
    """dV/dS."""
    option = _check_type(option)
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    df_q = np.exp(-q * T)
    return df_q * norm.cdf(d1) if option == "call" else -df_q * norm.cdf(-d1)


def gamma(S, K, T, r, sigma, q=0.0):
    """d2V/dS2. Same for calls and puts."""
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * norm.pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma, q=0.0):
    """dV/dsigma. Same for calls and puts."""
    d1, _ = d1_d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def theta(S, K, T, r, sigma, option="call", q=0.0):
    """dV/dt (calendar time passing), per year. Usually negative for longs."""
    option = _check_type(option)
    d1, d2 = d1_d2(S, K, T, r, sigma, q)
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)
    decay = -S * df_q * norm.pdf(d1) * sigma / (2 * np.sqrt(T))
    if option == "call":
        return decay - r * K * df_r * norm.cdf(d2) + q * S * df_q * norm.cdf(d1)
    return decay + r * K * df_r * norm.cdf(-d2) - q * S * df_q * norm.cdf(-d1)


def rho(S, K, T, r, sigma, option="call", q=0.0):
    """dV/dr."""
    option = _check_type(option)
    _, d2 = d1_d2(S, K, T, r, sigma, q)
    df_r = np.exp(-r * T)
    if option == "call":
        return K * T * df_r * norm.cdf(d2)
    return -K * T * df_r * norm.cdf(-d2)


def greeks(S, K, T, r, sigma, option="call", q=0.0) -> dict:
    """All first-order Greeks plus gamma in one dict."""
    return {
        "price": price(S, K, T, r, sigma, option, q),
        "delta": delta(S, K, T, r, sigma, option, q),
        "gamma": gamma(S, K, T, r, sigma, q),
        "vega": vega(S, K, T, r, sigma, q),
        "theta": theta(S, K, T, r, sigma, option, q),
        "rho": rho(S, K, T, r, sigma, option, q),
    }


def implied_vol(target, S, K, T, r, option="call", q=0.0, lo=1e-4, hi=5.0):
    """Black-Scholes implied vol by Brent root-finding. NaN if the price is outside BS bounds."""
    from scipy.optimize import brentq

    f = lambda s: float(price(S, K, T, r, s, option, q)) - target
    if f(lo) * f(hi) > 0:
        return float("nan")
    return brentq(f, lo, hi, xtol=1e-10)


def implied_vol_newton(target, S, K, T, r, option="call", q=0.0, sigma0=0.2, tol=1e-10,
                       max_iter=50):
    """Newton-Raphson on sigma using vega. Fast (quadratic convergence) near the money,
    but vega -> 0 in the wings, so fall back to Brent when a step misbehaves.
    Returns (sigma, iterations); iterations = -1 means Brent was used.
    """
    sigma = sigma0
    for i in range(1, max_iter + 1):
        diff = float(price(S, K, T, r, sigma, option, q)) - target
        if abs(diff) < tol:
            return sigma, i
        v = float(vega(S, K, T, r, sigma, q))
        step = diff / v if v > 1e-8 else np.inf
        sigma_new = sigma - step
        if not np.isfinite(sigma_new) or sigma_new <= 0 or sigma_new > 5:
            break
        sigma = sigma_new
    return implied_vol(target, S, K, T, r, option, q), -1


def parity_gap(S, K, T, r, sigma, q=0.0):
    """C - P - (S e^{-qT} - K e^{-rT}). Should be ~0 for any sigma."""
    c = price(S, K, T, r, sigma, "call", q)
    p = price(S, K, T, r, sigma, "put", q)
    return c - p - (S * np.exp(-q * T) - K * np.exp(-r * T))
