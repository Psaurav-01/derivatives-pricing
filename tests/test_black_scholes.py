import numpy as np
import pytest

from pricing import black_scholes as bs

# Hull, Options Futures and Other Derivatives, Example 15.6:
# S=42, K=40, r=10%, sigma=20%, T=0.5 -> call 4.76, put 0.81
HULL = dict(S=42.0, K=40.0, T=0.5, r=0.10, sigma=0.20)


def test_textbook_values():
    assert bs.price(**HULL, option="call") == pytest.approx(4.76, abs=0.005)
    assert bs.price(**HULL, option="put") == pytest.approx(0.81, abs=0.005)


@pytest.mark.parametrize("S", [60, 100, 140])
@pytest.mark.parametrize("sigma", [0.05, 0.25, 0.8])
@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(S, sigma, q):
    assert bs.parity_gap(S, 100, 1.0, 0.05, sigma, q) == pytest.approx(0, abs=1e-10)


def test_no_arbitrage_bounds():
    S, K, T, r = 100, 100, 1.0, 0.05
    c = bs.price(S, K, T, r, 0.3, "call")
    assert max(S - K * np.exp(-r * T), 0) <= c <= S


def _bump(f, x, h):
    return (f(x + h) - f(x - h)) / (2 * h)


@pytest.mark.parametrize("option", ["call", "put"])
def test_greeks_match_finite_differences(option):
    S, K, T, r, sig, q = 100.0, 95.0, 0.75, 0.04, 0.25, 0.01
    g = bs.greeks(S, K, T, r, sig, option, q)

    p = lambda **kw: bs.price(**{**dict(S=S, K=K, T=T, r=r, sigma=sig, q=q, option=option), **kw})
    assert g["delta"] == pytest.approx(_bump(lambda x: p(S=x), S, 1e-3), rel=1e-6)
    assert g["gamma"] == pytest.approx((p(S=S + 0.01) - 2 * p() + p(S=S - 0.01)) / 1e-4, rel=1e-4)
    assert g["vega"] == pytest.approx(_bump(lambda x: p(sigma=x), sig, 1e-5), rel=1e-6)
    assert g["rho"] == pytest.approx(_bump(lambda x: p(r=x), r, 1e-5), rel=1e-6)
    # theta is -dV/dT: time passing shortens maturity
    assert g["theta"] == pytest.approx(-_bump(lambda x: p(T=x), T, 1e-5), rel=1e-6)


def test_vectorised_over_strikes():
    K = np.array([80, 100, 120])
    calls = bs.price(100, K, 1.0, 0.05, 0.2, "call")
    assert calls.shape == (3,)
    assert np.all(np.diff(calls) < 0)  # calls get cheaper as strike rises


def test_bad_inputs():
    with pytest.raises(ValueError):
        bs.price(100, 100, 0.0, 0.05, 0.2)
    with pytest.raises(ValueError):
        bs.price(100, 100, 1.0, 0.05, 0.2, option="straddle")


@pytest.mark.parametrize("K", [60, 100, 160])
def test_newton_implied_vol_matches_brent(K):
    p = float(bs.price(100, K, 0.25, 0.03, 0.3, "put" if K < 100 else "call"))
    sig, _ = bs.implied_vol_newton(p, 100, K, 0.25, 0.03, "put" if K < 100 else "call")
    assert sig == pytest.approx(0.3, abs=1e-7)
