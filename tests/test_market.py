import numpy as np
import pandas as pd
import pytest

from pricing import black_scholes as bs
from pricing import market


def _synthetic_chain(S=100.0, r=0.04, q=0.015, T=0.5, sigma=0.2):
    K = np.arange(80, 121, 2.5)
    rows = []
    for kind in ("call", "put"):
        p = bs.price(S, K, T, r, sigma, kind, q)
        rows.append(pd.DataFrame({"expiry": "X", "T": T, "type": kind, "strike": K, "mid": p}))
    return pd.concat(rows, ignore_index=True)


def test_parity_recovers_forward_rate_and_dividend():
    S, r, q, T = 100.0, 0.04, 0.015, 0.5
    out = market.parity_forwards(_synthetic_chain(S, r, q, T), spot=S, r=r, band=0.25).iloc[0]
    assert out["forward"] == pytest.approx(S * np.exp((r - q) * T), rel=1e-9)
    assert out["implied_rate"] == pytest.approx(r, abs=1e-9)
    assert out["implied_div_yield"] == pytest.approx(q, abs=1e-9)


def test_parity_fit_ignores_a_stale_quote():
    S, r, q, T = 100.0, 0.04, 0.015, 0.5
    chain = _synthetic_chain(S, r, q, T)
    chain.loc[(chain["type"] == "call") & (chain["strike"] == 95), "mid"] += 3.0  # stale quote
    out = market.parity_forwards(chain, spot=S, r=r, band=0.25).iloc[0]
    assert out["forward"] == pytest.approx(S * np.exp((r - q) * T), rel=1e-6)


def test_clean_chain_drops_bad_quotes_and_logs():
    K = np.arange(90, 111, 2.5)
    mids = np.array(bs.price(100, K, 0.5, 0.04, 0.2, "call"))
    mids[4] += 2.0  # bid now above its neighbours' asks: a real arbitrage
    chain = pd.DataFrame({"type": "call", "expiry": "2027-06-11", "strike": K,
                          "bid": mids - 0.05, "ask": mids + 0.05,
                          "lastTradeDate": "2026-12-11 20:00:00+00:00"})
    chain.loc[0, "bid"] = 0.0          # zero bid
    log = []
    out = market.clean_chain(chain, log=log, name="test")
    assert 0 not in out.index or out["strike"].min() > 90
    assert 100.0 not in set(out["strike"])
    assert len(out) == len(K) - 2
    assert {"bid = 0", "not monotone in strike", "not convex in strike"} & {r["step"] for r in log if r["removed"]}


def test_lower_bound_drops_option_offered_below_intrinsic():
    chain = pd.DataFrame({"type": ["put", "put", "put"], "expiry": "2027-06-11",
                          "strike": [100.0, 120.0, 140.0], "bid": [5.0, 21.0, 38.0],
                          "ask": [5.2, 21.5, 39.0],
                          "lastTradeDate": "2026-12-11 20:00:00+00:00"})
    # American put at K=140 with S=100 is worth at least 40 by exercising now
    clean, dropped = market.clean_chain(chain, floor=market.american_floor(100.0, 100.0),
                                         return_dropped=True)
    assert list(dropped["strike"]) == [140.0]
    assert dropped["reason"].iloc[0] == "ask below no-arbitrage floor"


def test_calendar_check_drops_short_expiry_bid_above_long_ask():
    chain = pd.DataFrame({"type": "put", "strike": 100.0,
                          "expiry": ["2027-01-15", "2027-03-19", "2027-06-18"],
                          "bid": [4.0, 9.0, 7.0], "ask": [4.2, 9.2, 7.3],
                          "lastTradeDate": "2026-12-11 20:00:00+00:00"})
    clean, dropped = market.clean_chain(chain, calendar=True, return_dropped=True)
    assert list(dropped["expiry"]) == ["2027-03-19"]
    assert dropped["reason"].iloc[0].startswith("calendar")


def test_vix_formula_recovers_flat_vol():
    # With a flat 20% vol and a fine strike grid, the VIX formula gives back 20%.
    from pricing import surface
    S, r, T, sig = 100.0, 0.03, 30 / 365, 0.2
    K = np.arange(40, 200.5, 0.5)
    rows = [pd.DataFrame({"expiry": "E", "type": t, "strike": K,
                          "mid": bs.price(S, K, T, r, sig, t)}) for t in ("call", "put")]
    chain = pd.concat(rows)
    fwd = pd.DataFrame({"expiry": ["E"], "forward": [S * np.exp(r * T)], "DF": [np.exp(-r * T)], "T": [T]})
    var, _, _ = surface.vix_from_chain(chain, fwd, "E")
    assert np.sqrt(var) == pytest.approx(0.2, abs=2e-3)
