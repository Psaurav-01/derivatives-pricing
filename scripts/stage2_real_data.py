"""Stage 2: American SPY options on a binomial tree, priced with vols from SPX.

SPX options are European, SPY options are American, and both are written on the
S&P 500. So we take the volatility for each SPY option from the SPX smile at the
same moneyness and maturity, price the SPY option on a CRR tree with SPY's
discrete dividends, and compare to the SPY market quote. The gap between the
American and European tree prices is the early-exercise premium.

Data: Yahoo Finance snapshot, Fri 11 Dec 2026 close. Run: python scripts/stage2_real_data.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing import black_scholes as bs
from pricing import market
from pricing.binomial import crr_price
from pricing.surface import spx_smile, surface_vol

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-12-14"
STEPS = 300


def main():
    snap = market.load_snapshot(ROOT / "data" / "raw", STAMP)
    smiles = spx_smile(snap)
    S, divs, rate_at = market.spy_inputs(snap, smiles)
    lo, hi = sorted([S, snap["spot"]["SPY"]])
    spy = market.clean_chain(snap["chains"]["SPY"], max_rel_spread=0.10,
                             floor=market.american_floor(lo, hi), calendar=True)
    print(f"SPY close {snap['spot']['SPY']:.2f}; spot implied by SPY quotes {S:.2f}")
    print("Projected SPY dividends:", [(str(e), a) for _, a, e in divs])

    rows = []
    for _, o in spy.iterrows():
        T, K = o["T"], o["strike"]
        r = rate_at(T)
        d_T = [(t, a) for t, a, _ in divs if t <= T]
        F = (S - sum(a * np.exp(-r * t) for t, a in d_T)) * np.exp(r * T)
        k = np.log(K / F)
        if abs(k) > 0.15:
            continue
        sig = surface_vol(smiles, k, T)
        am = crr_price(S, K, T, r, sig, o["type"], True, STEPS, dividends=d_T)
        eu = crr_price(S, K, T, r, sig, o["type"], False, STEPS, dividends=d_T)
        rows.append({**o[["expiry", "type", "strike", "bid", "ask", "mid", "T"]].to_dict(),
                     "moneyness": K / F, "sigma": sig, "american": am, "european": eu,
                     "ee_premium": am - eu})
    res = pd.DataFrame(rows)
    res["err"] = res["american"] - res["mid"]
    res["inside"] = (res["american"] >= res["bid"]) & (res["american"] <= res["ask"])
    res["half_spread"] = 0.5 * (res["ask"] - res["bid"])
    res.to_csv(ROOT / "results" / "stage2_spy_tree_detail.csv", index=False)

    table = []
    for exp, g in res.groupby("expiry"):
        itm_put = g[(g["type"] == "put") & (g["moneyness"] > 1.05)]
        itm_call = g[(g["type"] == "call") & (g["moneyness"] < 0.95)]
        table.append({
            "expiry": exp, "days": round(g["T"].iloc[0] * 365), "n": len(g),
            "mean_abs_err_$": round(g["err"].abs().mean(), 3),
            "median_half_spread_$": round(g["half_spread"].median(), 3),
            "within_bid_ask_%": round(100 * g["inside"].mean(), 1),
            "EE_prem_ITM_puts_$": round(itm_put["ee_premium"].mean(), 3) if len(itm_put) else np.nan,
            "EE_prem_ITM_calls_$": round(itm_call["ee_premium"].mean(), 3) if len(itm_call) else np.nan,
        })
    table = pd.DataFrame(table)
    table.to_csv(ROOT / "results" / "stage2_spy_tree_vs_market.csv", index=False)
    pd.set_option("display.width", 220)
    print(table.to_string(index=False))
    print(f"All: {len(res)} options, mean |err| ${res['err'].abs().mean():.3f}, "
          f"within bid-ask {100*res['inside'].mean():.1f}%")

    # American vs European tree, bucketed by moneyness: where early exercise matters
    res["err_european"] = res["european"] - res["mid"]
    res["bucket"] = pd.cut(res["moneyness"], [0.85, 0.95, 0.99, 1.01, 1.05, 1.16])
    by_m = (res.groupby(["type", "bucket"], observed=True)
              .agg(n=("err", "size"), market_mid=("mid", "mean"),
                   err_american=("err", "mean"), err_european=("err_european", "mean"))
              .round(3).reset_index())
    by_m.to_csv(ROOT / "results" / "stage2_error_by_moneyness.csv", index=False)
    print(by_m.to_string(index=False))

    # ------------------------------------------------------------ chart
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3))
    T1 = res[res["expiry"] == "2027-03-19"]["T"].iloc[0] if "2027-03-19" in set(res["expiry"]) else res["T"].median()
    r1 = rate_at(T1)
    d1 = [(t, a) for t, a, _ in divs if t <= T1]
    s1 = S - sum(a * np.exp(-r1 * t) for t, a in d1)
    K1 = round(S)
    sig1 = surface_vol(smiles, np.log(K1 / (s1 * np.exp(r1 * T1))), T1)
    exact = float(bs.price(s1, K1, T1, r1, sig1, "put"))
    n_grid = np.arange(10, 401, 3)
    a1.plot(n_grid, [crr_price(S, K1, T1, r1, sig1, "put", False, n, dividends=d1) - exact for n in n_grid],
            lw=1, label="European put, CRR minus Black-Scholes")
    a1.axhline(0, color="grey", lw=0.8)
    a1.set_xlabel("Tree steps")
    a1.set_ylabel("Pricing error ($)")
    a1.set_title(f"CRR converges to BS with an odd-even zigzag\nSPY {K1} put, {round(T1*365)} days")
    a1.legend(frameon=False, fontsize=8)

    for exp, ls in (("2026-12-21", "-"), ("2027-06-30", "--")):
        g = res[res["expiry"] == exp].sort_values("moneyness")
        for typ, col in (("put", "C3"), ("call", "C0")):
            h = g[g["type"] == typ]
            a2.plot(h["moneyness"], h["ee_premium"], ls=ls, color=col, lw=1.2,
                    label=f"{typ}s, {exp}")
    a2.set_xlabel("Strike / forward")
    a2.set_ylabel("American minus European ($)")
    a2.set_title("Early-exercise premium on real SPY options\n(calls: dividend on 18 Dec)")
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage2_tree_convergence_and_ee_premium.png", dpi=150)


if __name__ == "__main__":
    main()
