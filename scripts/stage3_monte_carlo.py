"""Stage 3: Monte Carlo on real inputs, with variance reduction and Longstaff-Schwartz.

Inputs come from the Fri 11 Dec 2026 SPX/SPY snapshot:
  A. European SPX call (63 days, ATM): plain MC vs antithetic vs control variate, against
     the Black-Scholes value at the same market implied vol.
  B. Arithmetic Asian SPX call (63 days, ATM, daily averaging): no closed form, so MC is the
     only route. The geometric Asian is used as a control variate.
  C. American SPY puts (98 days): Longstaff-Schwartz MC vs the Stage 2 tree vs the market.

Run: python scripts/stage3_monte_carlo.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing import black_scholes as bs
from pricing import market
from pricing import monte_carlo as mc
from pricing.surface import spx_smile, surface_vol

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-12-14"
N = 100_000


def timed(f, *a, **k):
    t0 = time.perf_counter()
    out = f(*a, **k)
    return (*out, time.perf_counter() - t0)


def main():
    snap = market.load_snapshot(ROOT / "data" / "raw", STAMP)
    smiles = spx_smile(snap)
    sm = next(s for s in smiles if s["expiry"] == "2027-02-12")
    F, DF, T, r = sm["forward"], sm["DF"], sm["T"], sm["rate"]
    S_eff = F * DF                      # forward-consistent spot, q folded in
    K = round(F / 25) * 25              # nearest listed 25-point strike to the forward
    sigma = surface_vol(smiles, np.log(K / F), T)
    exact = float(bs.price(S_eff, K, T, r, sigma, "call"))
    print(f"SPX {sm['expiry']} ({T*365:.0f}d) K={K}, F={F:.1f}, implied vol {sigma:.4f}, "
          f"BS {exact:.3f}")

    rows = []
    for name, kw in [("Plain MC", {}), ("Antithetic", {"antithetic": True}),
                     ("Control variate (stock)", {"control_variate": True}),
                     ("Antithetic + control", {"antithetic": True, "control_variate": True})]:
        est, se, secs = timed(mc.european, S_eff, K, T, r, sigma, "call", n=N, **kw)
        rows.append({"product": "SPX European call, 63d ATM", "method": name, "price": est,
                     "std_error": se, "error_vs_exact": est - exact, "seconds": secs})

    for name, cv in [("Plain MC", False), ("Control variate (geometric Asian)", True)]:
        est, se, secs = timed(mc.asian_call, S_eff, K, T, r, sigma, steps=42, n=N, control_variate=cv)
        rows.append({"product": "SPX arithmetic Asian call, 63d ATM, daily avg", "method": name,
                     "price": est, "std_error": se, "error_vs_exact": np.nan, "seconds": secs})

    tab = pd.DataFrame(rows)
    base = tab.groupby("product")["std_error"].transform("first")
    tab["variance_reduction_x"] = (base / tab["std_error"]) ** 2
    tab["paths_for_same_accuracy_as_100k_plain"] = (N / tab["variance_reduction_x"]).round().astype(int)

    # C. LSM vs tree vs market on real SPY puts, reusing Stage 2's vols and dividends.
    detail = pd.read_csv(ROOT / "results" / "stage2_spy_tree_detail.csv")
    d = detail[(detail["expiry"] == "2027-03-19") & (detail["type"] == "put")]
    d = d.iloc[[(d["moneyness"] - m).abs().argmin() for m in (0.95, 1.00, 1.05, 1.10)]]
    S_spy, divs, rate_at = market.spy_inputs(snap, smiles)  # same inputs as Stage 2
    lsm_rows = []
    for _, o in d.iterrows():
        rr = rate_at(o["T"])
        dv = [(t, a) for t, a, _ in divs if t <= o["T"]]
        est, se, secs = timed(mc.lsm_american, S_spy, o["strike"], o["T"], rr, o["sigma"], "put",
                              steps=98, n=N, dividends=dv)
        lsm_rows.append({"strike": o["strike"], "K/F": round(o["moneyness"], 3),
                         "vol": round(o["sigma"], 4), "market_bid": o["bid"], "market_ask": o["ask"],
                         "tree_american": round(o["american"], 3), "lsm": round(est, 3),
                         "lsm_std_error": round(se, 3), "european": round(o["european"], 3),
                         "lsm_seconds": round(secs, 2)})
    lsm = pd.DataFrame(lsm_rows)

    pd.set_option("display.width", 220)
    print(tab.round(4).to_string(index=False))
    print(lsm.to_string(index=False))
    tab.round(5).to_csv(ROOT / "results" / "stage3_variance_reduction.csv", index=False)
    lsm.to_csv(ROOT / "results" / "stage3_lsm_vs_tree_spy.csv", index=False)

    # Chart: standard error vs number of paths, log-log
    ns = np.unique(np.logspace(3, 6, 13).astype(int) // 2 * 2)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ses = {}
    for name, kw in [("Plain", {}), ("Antithetic", {"antithetic": True}),
                     ("Control variate", {"control_variate": True}),
                     ("Antithetic + control", {"antithetic": True, "control_variate": True})]:
        se = [mc.european(S_eff, K, T, r, sigma, "call", n=n, seed=7, **kw)[1] for n in ns]
        ses[name] = se
        ax.loglog(ns, se, marker="o", ms=3, lw=1.2, label=name)
    ax.loglog(ns, 1.6 * ses["Plain"][0] * np.sqrt(ns[0] / ns), color="grey", ls=":", lw=1,
              label=r"slope $-1/2$ (error $\propto 1/\sqrt{N}$)")
    ax.set_xlabel("Number of paths")
    ax.set_ylabel("Standard error (index points)")
    ax.set_title(f"Monte Carlo error, SPX {K} call, {T*365:.0f} days, vol {sigma:.1%}")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage3_mc_convergence.png", dpi=150)


if __name__ == "__main__":
    main()
