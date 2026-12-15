"""Stage 4: the implied volatility smile from real SPX quotes (Fri 11 Dec 2026 close).

1. Invert Black-Scholes for every cleaned out-of-the-money SPX quote (Newton with a
   Brent fallback), on the parity forward, so there is no dividend or spot assumption.
2. Check: call and put at the same strike must give the same vol (parity).
3. Summarise each expiry: ATM vol, skew, the 90% put premium; and how skew scales with T.
4. Rebuild VIX from the cleaned chain with the Cboe formula and compare to the VIX close.
5. Compare our vols with the impliedVolatility column that Yahoo ships.

Run: python scripts/stage4_vol_smile.py
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing import black_scholes as bs
from pricing import market
from pricing.surface import vix_30d

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-12-14"


def main():
    snap = market.load_snapshot(ROOT / "data" / "raw", STAMP)
    S, r = snap["spot"]["SPX"], snap["risk_free_rate"]
    vix_close = float(snap["history"]["data"]["VIX"].iloc[-1])
    chain = market.clean_european(snap["chains"]["SPX"], S, r)
    fwd = market.parity_forwards(chain, S, r)
    df = chain.merge(fwd[["expiry", "forward", "DF", "implied_rate"]], on="expiry")
    df["k"] = np.log(df["strike"] / df["forward"])
    df = df[np.abs(df["k"]) <= 0.30].copy()

    # 1. implied vols, timing Newton vs Brent
    t0 = time.perf_counter()
    out = [bs.implied_vol_newton(m, F * D, K, T, rr, o)
           for m, F, D, K, T, rr, o in zip(df["mid"], df["forward"], df["DF"], df["strike"],
                                           df["T"], df["implied_rate"], df["type"])]
    t_newton = time.perf_counter() - t0
    df["iv"] = [o[0] for o in out]
    df["newton_iters"] = [o[1] for o in out]
    t0 = time.perf_counter()
    for m, F, D, K, T, rr, o in zip(df["mid"], df["forward"], df["DF"], df["strike"],
                                    df["T"], df["implied_rate"], df["type"]):
        bs.implied_vol(m, F * D, K, T, rr, o)
    t_brent = time.perf_counter() - t0
    df = df[np.isfinite(df["iv"])]
    n_fallback = int((df["newton_iters"] == -1).sum())
    print(f"{len(df)} vols. Newton {1e3*t_newton/len(df):.2f} ms/option "
          f"(median {df.loc[df.newton_iters > 0, 'newton_iters'].median():.0f} iterations, "
          f"{n_fallback} Brent fallbacks); Brent alone {1e3*t_brent/len(df):.2f} ms/option")

    # 2. parity check: call vol vs put vol at the same strike, within 5% of the forward
    piv = df.pivot_table(index=["expiry", "strike"], columns="type", values="iv").dropna()
    piv = piv[np.abs(np.log(piv.index.get_level_values("strike") /
                            df.groupby("expiry")["forward"].first()
                              .reindex(piv.index.get_level_values("expiry")).to_numpy())) <= 0.05]
    gap_bp = 1e4 * (piv["call"] - piv["put"]).abs()
    print(f"Call vs put vol at the same strike (|k|<=5%, {len(piv)} pairs): "
          f"median gap {gap_bp.median():.1f} bp of vol, 90th pct {gap_bp.quantile(0.9):.1f} bp")

    # Out-of-the-money side only from here
    otm = df[((df["type"] == "put") & (df["k"] < 0)) | ((df["type"] == "call") & (df["k"] >= 0))]
    otm = otm.sort_values(["expiry", "k"])

    # 3. per-expiry smile summary: quadratic fit sigma(k) = a + b k + c k^2 on |k| <= 10%
    rows = []
    for exp, g in otm.groupby("expiry"):
        h = g[np.abs(g["k"]) <= 0.10]
        if len(h) < 6:
            continue
        c2, b, a = np.polyfit(h["k"], h["iv"], 2)
        T = g["T"].iloc[0]
        iv90 = np.interp(np.log(0.90), g["k"], g["iv"]) if g["k"].min() <= np.log(0.9) else np.nan
        rows.append({"expiry": exp, "days": round(T * 365), "n_quotes": len(g),
                     "ATM_vol_%": round(100 * a, 2),
                     "skew_volpts_per_10%": round(10 * b, 2),   # d sigma / dk * 0.10, in vol points
                     "curvature": round(c2, 3),
                     "90%_put_vol_%": round(100 * iv90, 2),
                     "90%_minus_ATM_volpts": round(100 * (iv90 - a), 2),
                     })
    summary = pd.DataFrame(rows)
    # How fast does skew flatten? Fit |skew| = A * T^(-alpha) in logs.
    slope, logA = np.polyfit(np.log(summary["days"] / 365), np.log(-summary["skew_volpts_per_10%"]), 1)
    alpha = -slope
    print(f"Skew decays like T^-{alpha:.2f} (square-root rule would be T^-0.50)")

    # 4. VIX rebuilt from the chain: the two expiries that bracket 30 days
    days = fwd.assign(d=fwd["T"] * 365).set_index("expiry")["d"]
    near = days[days <= 30].idxmax()
    nxt = days[days > 30].idxmin()
    vix_rebuilt, parts = vix_30d(chain, fwd, near, nxt)
    atm30 = np.interp(30, summary["days"], summary["ATM_vol_%"])
    print(f"VIX rebuilt from cleaned chain: {vix_rebuilt:.2f} vs VIX close {vix_close:.2f} "
          f"(near {parts['near']} {parts['near_vol_%']:.2f}% on {parts['near_strikes']} strikes, "
          f"next {parts['next']} {parts['next_vol_%']:.2f}% on {parts['next_strikes']} strikes); "
          f"30-day ATM vol {atm30:.2f}%")

    # 5. Yahoo's own implied vol column vs ours
    yh = otm[np.abs(otm["k"]) <= 0.05]
    yh_gap = 100 * (yh["impliedVolatility"] - yh["iv"])
    print(f"Yahoo impliedVolatility minus ours (|k|<=5%): median {yh_gap.median():.2f} vol pts, "
          f"mean abs {yh_gap.abs().mean():.2f} vol pts")

    pd.set_option("display.width", 220)
    print(summary.to_string(index=False))
    summary.to_csv(ROOT / "results" / "stage4_smile_summary.csv", index=False)
    otm[["expiry", "T", "type", "strike", "forward", "k", "bid", "ask", "mid", "iv",
         "impliedVolatility"]].to_csv(ROOT / "results" / "stage4_spx_implied_vols.csv", index=False)
    checks = pd.DataFrame([
        {"check": "vols computed", "value": len(df)},
        {"check": "Newton ms per option", "value": round(1e3 * t_newton / len(df), 3)},
        {"check": "Brent ms per option", "value": round(1e3 * t_brent / len(df), 3)},
        {"check": "Newton median iterations", "value": float(df.loc[df.newton_iters > 0, "newton_iters"].median())},
        {"check": "Brent fallbacks", "value": n_fallback},
        {"check": "call-put vol gap, median bp (|k|<=5%)", "value": round(gap_bp.median(), 2)},
        {"check": "call-put vol gap, 90th pct bp", "value": round(gap_bp.quantile(0.9), 2)},
        {"check": "VIX rebuilt from chain %", "value": round(vix_rebuilt, 2)},
        {"check": "VIX close %", "value": vix_close},
        {"check": "30-day ATM vol %", "value": round(atm30, 2)},
        {"check": "Yahoo IV minus ours, median vol pts", "value": round(yh_gap.median(), 2)},
        {"check": "skew decay exponent alpha (skew ~ T^-alpha)", "value": round(alpha, 3)},
    ])
    checks.to_csv(ROOT / "results" / "stage4_checks.csv", index=False)

    # Chart 1: the smile
    fig, ax = plt.subplots(figsize=(8, 4.8))
    show = [e for e in summary["expiry"] if e in ("2026-12-21", "2027-01-08", "2027-04-16", "2027-12-17")]
    for exp in show:
        g = otm[(otm["expiry"] == exp) & (np.abs(otm["k"]) <= 0.25)]
        d = summary.set_index("expiry").loc[exp, "days"]
        ax.plot(100 * g["k"], 100 * g["iv"], marker=".", ms=3, lw=1, label=f"{exp} ({d}d)")
    ax.axvline(0, color="grey", lw=0.8, ls=":")
    ax.axhline(vix_close, color="grey", lw=0.8, ls="--")
    ax.text(ax.get_xlim()[1], vix_close, f" VIX {vix_close:.2f}", va="bottom", ha="right",
            fontsize=8, color="grey")
    ax.set_xlabel("Log-moneyness ln(K/F), %")
    ax.set_ylabel("Implied volatility, %")
    ax.set_title("SPX implied volatility smile, 11 Dec 2026 close (real quotes)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage4_spx_smile.png", dpi=150)

    # Chart 2: term structure of ATM vol and skew
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(summary["days"], summary["ATM_vol_%"], marker="o")
    a1.set_xlabel("Days to expiry")
    a1.set_ylabel("ATM implied vol, %")
    a1.set_title("ATM term structure")
    a2.plot(summary["days"], -summary["skew_volpts_per_10%"], marker="o", label="skew")
    Tg = np.linspace(summary["days"].min(), summary["days"].max(), 100)
    a2.plot(Tg, np.exp(logA) * (Tg / 365) ** (-alpha), ls="--", color="grey", lw=1,
            label=f"fit: T^(-{alpha:.2f})")
    a2.set_xlabel("Days to expiry")
    a2.set_ylabel("Vol points lost per +10% moneyness")
    a2.set_title("Skew flattens with maturity")
    a2.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage4_term_structure_skew.png", dpi=150)


if __name__ == "__main__":
    main()
