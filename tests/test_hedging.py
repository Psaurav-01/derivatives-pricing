import numpy as np
import pytest

from pricing.hedging import hedge_short_option


def _gbm(sigma, n_days=2520, S0=100.0, r=0.03, q=0.01, seed=0):
    rng = np.random.default_rng(seed)
    dt = 1 / 252
    z = rng.standard_normal(n_days)
    S = S0 * np.exp(np.concatenate([[0], np.cumsum((r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z)]))
    return S, np.arange(n_days + 1) * dt


def test_pnl_near_zero_when_realised_equals_implied():
    S, t = _gbm(0.2, n_days=252)
    res = hedge_short_option(S, t, 0.03, 0.01, 0.2, K=100.0)
    # Fine (daily) hedging over a year: error small relative to a ~9.4 premium
    assert abs(res["pnl"]) < 0.15 * res["premium"]


def test_sign_of_pnl_follows_implied_minus_realised():
    wins, losses = [], []
    for seed in range(20):
        S, t = _gbm(0.15, n_days=21, seed=seed)
        wins.append(hedge_short_option(S, t, 0.03, 0.01, 0.30, K=S[0])["pnl"])
        S, t = _gbm(0.40, n_days=21, seed=seed)
        losses.append(hedge_short_option(S, t, 0.03, 0.01, 0.20, K=S[0])["pnl"])
    assert np.mean(wins) > 0 and np.mean(losses) < 0


def test_hedging_error_shrinks_with_frequency():
    errs = {1: [], 5: []}
    for seed in range(40):
        S, t = _gbm(0.2, n_days=21, seed=seed)
        for h in errs:
            errs[h].append(hedge_short_option(S, t, 0.03, 0.01, 0.2, K=S[0], hedge_every=h)["pnl"])
    assert np.std(errs[1]) < np.std(errs[5])


def test_put_supported():
    S, t = _gbm(0.2, n_days=21)
    res = hedge_short_option(S, t, 0.03, 0.0, 0.2, K=S[0], option="put")
    assert res["premium"] > 0 and np.isfinite(res["pnl"])
