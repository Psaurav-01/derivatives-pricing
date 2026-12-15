import numpy as np
import pytest

from pricing import black_scholes as bs
from pricing.binomial import crr_price, early_exercise_premium

BASE = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)


@pytest.mark.parametrize("option", ["call", "put"])
@pytest.mark.parametrize("q", [0.0, 0.02])
def test_european_tree_converges_to_black_scholes(option, q):
    exact = float(bs.price(**BASE, option=option, q=q))
    tree = crr_price(**BASE, option=option, american=False, steps=2000, q=q)
    assert tree == pytest.approx(exact, abs=5e-3)


def test_american_call_no_dividend_equals_european():
    # Never optimal to exercise a call early on a non-dividend stock (Merton).
    am = crr_price(**BASE, option="call", american=True, steps=800)
    eu = crr_price(**BASE, option="call", american=False, steps=800)
    assert am == pytest.approx(eu, abs=1e-10)


def test_american_put_worth_more_than_european_and_hull_value():
    # Hull Example 21.1 setting: S=50, K=50, r=10%, sigma=40%, T=5 months -> about 4.29
    am = crr_price(50, 50, 5 / 12, 0.10, 0.40, "put", True, steps=2000)
    eu = crr_price(50, 50, 5 / 12, 0.10, 0.40, "put", False, steps=2000)
    assert am > eu
    assert am == pytest.approx(4.28, abs=0.02)


def test_deep_itm_american_put_is_exercised():
    am = crr_price(100, 200, 1.0, 0.10, 0.2, "put", True, steps=500)
    assert am == pytest.approx(100.0, abs=1e-9)


def test_dividend_makes_early_call_exercise_valuable():
    divs = [(0.5, 5.0)]
    prem = early_exercise_premium(100, 80, 1.0, 0.02, 0.2, "call", steps=600, dividends=divs)
    assert prem > 0.5
    assert early_exercise_premium(100, 80, 1.0, 0.02, 0.2, "call", steps=600) < 1e-9


def test_european_with_cash_dividend_matches_escrowed_black_scholes():
    divs = [(0.25, 2.0), (0.75, 2.0)]
    s_star = 100 - sum(a * np.exp(-0.05 * t) for t, a in divs)
    exact = float(bs.price(s_star, 100, 1.0, 0.05, 0.2, "put"))
    tree = crr_price(100, 100, 1.0, 0.05, 0.2, "put", False, steps=2000, dividends=divs)
    assert tree == pytest.approx(exact, abs=5e-3)


@pytest.mark.parametrize("option", ["call", "put"])
def test_implied_vol_round_trip(option):
    p = float(bs.price(100, 110, 0.5, 0.03, 0.37, option, 0.01))
    assert bs.implied_vol(p, 100, 110, 0.5, 0.03, option, 0.01) == pytest.approx(0.37, abs=1e-8)
