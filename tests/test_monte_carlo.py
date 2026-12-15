import pytest

from pricing import black_scholes as bs
from pricing import monte_carlo as mc
from pricing.binomial import crr_price

P = dict(S=100.0, K=105.0, T=0.5, r=0.04, sigma=0.25, q=0.01)


@pytest.mark.parametrize("anti,cv", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("option", ["call", "put"])
def test_european_mc_within_4_standard_errors_of_bs(anti, cv, option):
    exact = float(bs.price(**P, option=option))
    est, se = mc.european(**P, option=option, n=200_000, antithetic=anti, control_variate=cv)
    assert abs(est - exact) < 4 * se


def test_variance_reduction_actually_reduces_variance():
    _, se_plain = mc.european(**P, n=200_000)
    _, se_anti = mc.european(**P, n=200_000, antithetic=True)
    _, se_cv = mc.european(**P, n=200_000, control_variate=True)
    assert se_anti < se_plain and se_cv < 0.6 * se_plain


def test_geometric_asian_closed_form_matches_mc():
    import numpy as np

    rng = np.random.default_rng(1)
    paths = mc._paths(100, 1.0, 0.03, 0.2, 0.0, 200_000, 12, rng)
    disc = np.exp(-0.03)
    geo = disc * np.maximum(np.exp(np.log(paths).mean(axis=1)) - 100, 0)
    exact = mc.geometric_asian_call(100, 100, 1.0, 0.03, 0.2, 0.0, steps=12)
    assert geo.mean() == pytest.approx(exact, abs=4 * geo.std() / np.sqrt(len(geo)))


def test_asian_control_variate_shrinks_error_and_agrees():
    plain, se_plain = mc.asian_call(100, 100, 1.0, 0.03, 0.2, steps=52, n=100_000, control_variate=False)
    cv, se_cv = mc.asian_call(100, 100, 1.0, 0.03, 0.2, steps=52, n=100_000, control_variate=True)
    assert se_cv < se_plain / 10
    assert abs(plain - cv) < 4 * se_plain


def test_lsm_american_put_close_to_tree():
    tree = crr_price(36, 40, 1.0, 0.06, 0.2, "put", True, steps=2000)  # Longstaff-Schwartz Table 1: 4.478
    est, se = mc.lsm_american(36, 40, 1.0, 0.06, 0.2, "put", steps=50, n=100_000)
    assert tree == pytest.approx(4.478, abs=0.01)
    assert abs(est - tree) < 0.03
