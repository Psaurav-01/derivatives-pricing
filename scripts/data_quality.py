"""Data-cleaning log for the README: what each filter removes, plus history checks.

Run: python scripts/data_quality.py  ->  results/data_cleaning.csv
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing import market
from pricing.surface import calendar_violations, spx_smile

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-12-14"


def plot_spy(clean, dropped, lo, hi, expiry):
    """Mid vs strike for one SPY expiry, with each removed quote marked by its reason."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=False)
    markers = {"not monotone in strike": ("x", "C3"), "not convex in strike": ("^", "C1"),
               "calendar: shorter expiry bid above longer ask": ("D", "C2"),
               "ask below no-arbitrage floor": ("s", "C4")}
    for ax, kind in zip(axes, ("call", "put")):
        c = clean[(clean["expiry"] == expiry) & (clean["type"] == kind)].sort_values("strike")
        d = dropped[(dropped["expiry"] == expiry) & (dropped["type"] == kind)]
        ax.errorbar(c["strike"], c["mid"], yerr=0.5 * (c["ask"] - c["bid"]), fmt=".", ms=3,
                    color="C0", ecolor="C0", elinewidth=0.6, label="kept (mid, bid-ask bar)")
        k = np.linspace(c["strike"].min(), c["strike"].max(), 200)
        intrinsic = np.maximum(lo - k, 0) if kind == "call" else np.maximum(k - hi, 0)
        ax.plot(k, intrinsic, color="grey", lw=1, ls="--", label="intrinsic value (floor)")
        for why, (m, col) in markers.items():
            e = d[d["reason"] == why]
            if len(e):
                ax.scatter(e["strike"], e["mid"], marker=m, color=col, s=28, zorder=3,
                           label=f"removed: {why} ({len(e)})")
        ax.set_title(f"SPY {kind}s, expiry {expiry}")
        ax.set_xlabel("Strike")
        ax.set_ylabel("Price ($)")
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("No-arbitrage cleaning of real SPY quotes (American), 11 Dec 2026 close", fontsize=11)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "data_cleaning_spy.png", dpi=150)


def main():
    snap = market.load_snapshot(ROOT / "data" / "raw", STAMP)
    log = []
    market.clean_european(snap["chains"]["SPX"], snap["spot"]["SPX"], snap["risk_free_rate"],
                          log=log, name="SPX chain (European)")
    smiles = spx_smile(snap)
    cal = calendar_violations(smiles)
    log.append({"chain": "SPX chain (European)",
                "step": "calendar: total variance falls with maturity (grid points checked)",
                "removed": int(cal["violation"].sum()), "rows_left": len(cal)})
    S_spy, _, _ = market.spy_inputs(snap, smiles)
    lo, hi = sorted([S_spy, snap["spot"]["SPY"]])
    spy_clean, spy_dropped = market.clean_chain(
        snap["chains"]["SPY"], max_rel_spread=0.10, log=log, name="SPY chain (American)",
        floor=market.american_floor(lo, hi), calendar=True, return_dropped=True)
    plot_spy(spy_clean, spy_dropped, lo, hi, "2027-04-30")

    h = snap["history"]["data"]
    weekdays = pd.bdate_range(h["date"].min(), h["date"].max())
    ret = np.log(h["SPX"]).diff()
    ratio = h["SPY"] / h["SPX"]
    checks = {
        "trading days": len(h),
        "duplicate dates": int(h["date"].duplicated().sum()),
        "weekdays with no data (market holidays)": len(weekdays) - len(h),
        "largest SPX daily move % (real: 16 Mar 2020)": round(100 * ret.abs().max(), 2),
        "SPY/SPX ratio min (split check)": round(ratio.min(), 5),
        "SPY/SPX ratio max (split check)": round(ratio.max(), 5),
        "SPY dividends in sample": int((h["SPY_div"] > 0).sum()),
        "VIX range": f"{h['VIX'].min():.2f} to {h['VIX'].max():.2f}",
        "13w T-bill range %": f"{h['IRX'].min():.3f} to {h['IRX'].max():.3f}",
    }
    log += [{"chain": "history", "step": k, "removed": None, "rows_left": v} for k, v in checks.items()]
    out = pd.DataFrame(log)
    out.to_csv(ROOT / "results" / "data_cleaning.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
