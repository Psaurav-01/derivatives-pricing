"""Stage 1b: Black-Scholes against real SPX quotes (snapshot of Fri 11 Dec 2026 close).

1. Read the forward F and discount factor DF for each expiry out of put-call
   parity, model-free.
2. Price every call and put with Black-Scholes using one flat vol (VIX close) and
   compare to the market mid. The pattern of errors is the volatility smile.

Run from the repo root:  python scripts/stage1_real_data.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing import black_scholes as bs
from pricing import market

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-12-14"


def main():
    snap = market.load_snapshot(ROOT / "data" / "raw", STAMP)
    S, r = snap["spot"]["SPX"], snap["risk_free_rate"]
    hist = snap["history"]["data"]
    vix = float(hist["VIX"].iloc[-1]) / 100

    chain = market.clean_european(snap["chains"]["SPX"], S, r)
    fwd = market.parity_forwards(chain, S, r)
    df = chain.merge(fwd[["expiry", "forward", "DF", "implied_rate"]], on="expiry")

    # BS on the forward: use S_eff = F*DF with q = 0 and r = parity-implied rate.
    # This is Black-76 and needs no dividend or spot assumption.
    S_eff = df["forward"] * df["DF"]
    df["bs_flat"] = [
        float(bs.price(s, k, t, rr, vix, o))
        for s, k, t, rr, o in zip(S_eff, df["strike"], df["T"], df["implied_rate"], df["type"])
    ]
    df["moneyness"] = df["strike"] / df["forward"]
    df["err"] = df["bs_flat"] - df["mid"]
    df["inside_spread"] = (df["bs_flat"] >= df["bid"]) & (df["bs_flat"] <= df["ask"])

    # Out-of-the-money options only: puts below F, calls above F (the liquid side).
    otm = df[((df["type"] == "put") & (df["moneyness"] < 1)) |
             ((df["type"] == "call") & (df["moneyness"] >= 1))]
    near = otm[np.abs(otm["moneyness"] - 1) <= 0.15]

    summary = []
    for exp, g in near.groupby("expiry"):
        f = fwd.set_index("expiry").loc[exp]
        atm = g.iloc[(g["moneyness"] - 1).abs().argmin()]
        dn = g[g["moneyness"].between(0.88, 0.92)]
        summary.append({
            "expiry": exp,
            "days": round(f["T"] * 365),
            "parity_forward": round(f["forward"], 1),
            "implied_rate_%": round(100 * f["implied_rate"], 2),
            "parity_rmse_$": round(f["parity_rmse"], 2),
            "ATM_mid": round(atm["mid"], 2),
            "ATM_BS@VIX": round(atm["bs_flat"], 2),
            "90%_put_mid": round(dn["mid"].mean(), 2) if len(dn) else np.nan,
            "90%_put_BS@VIX": round(dn["bs_flat"].mean(), 2) if len(dn) else np.nan,
            "within_bid_ask_%": round(100 * g["inside_spread"].mean(), 1),
        })
    table = pd.DataFrame(summary)
    out = ROOT / "results" / "stage1_bs_vs_market.csv"
    table.to_csv(out, index=False)
    pd.set_option("display.width", 220)
    print(f"SPX close {S:.2f}, VIX {100*vix:.2f}%, 13w T-bill {100*r:.3f}%")
    print(table.to_string(index=False))
    print(f"-> {out.relative_to(ROOT)}")

    # Chart: BS(flat VIX) minus market mid, in index points, by moneyness.
    fig, ax = plt.subplots(figsize=(8, 4.5))
    picks = [e for e in ("2026-12-30", "2027-02-12", "2027-07-16") if e in set(near["expiry"])]
    for exp in picks:
        g = near[near["expiry"] == exp].sort_values("moneyness")
        ax.plot(g["moneyness"], g["err"], marker=".", lw=1,
                label=f"{exp} ({round(g['T'].iloc[0]*365)}d)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.axvline(1, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("Strike / forward")
    ax.set_ylabel("BS at VIX minus market mid (index points)")
    ax.set_title("BS with one flat vol (VIX) vs real SPX quotes, 11 Dec 2026 close")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig_path = ROOT / "figures" / "stage1_bs_flat_vol_error.png"
    fig.savefig(fig_path, dpi=150)
    print(f"-> {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
