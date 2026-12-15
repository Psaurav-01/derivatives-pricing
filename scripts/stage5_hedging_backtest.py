"""Stage 5: ten years of selling and delta-hedging 30-day SPX options (Jan 2016 - Dec 2026).

On the first trading day of each month:
  * sell a 30-day at-the-money SPX call at implied vol = VIX close / 100,
  * delta-hedge it every trading day at that implied vol, cash at the 13-week T-bill,
  * hold to expiry, then record the P&L.
Alongside, the cleanest form of the same bet: a 30-day variance swap struck at VIX^2
(VIX *is* the 30-day variance-swap rate), whose payoff is VIX^2 - realised variance.

Data: daily SPX, VIX, 13-week T-bill and SPY dividends from Yahoo, 4 Jan 2016 - 11 Dec 2026.
Caveat: VIX is above ATM implied vol (it includes the skew), so selling an ATM call
"at VIX" overstates the premium a real seller would collect. The variance swap has no
such bias. Run: python scripts/stage5_hedging_backtest.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pricing import market
from pricing.hedging import hedge_short_option

ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-12-14"
TENOR_DAYS = 30
# ATM 30-day vol / VIX on the one day we have the full chain (Stage 4: 18.70 / 23.25).
# Used only for a sensitivity run, as a proxy for where an ATM option really trades.
ATM_RATIO = 18.70 / 23.25


def dividend_yield(h: pd.DataFrame) -> pd.Series:
    """Trailing 12-month SPY dividend yield, known on each date (no look-ahead).
    For 2016, where there is no full trailing year in the data, use calendar-2016 dividends
    (a small, disclosed look-ahead inside the first year only)."""
    divs = h.set_index("date")["SPY_div"]
    trailing = divs.rolling("365D").sum()
    q = trailing / h.set_index("date")["SPY"]
    first_year = q.index < q.index[0] + pd.Timedelta(days=365)
    y2016 = divs[divs.index.year == 2016].sum() / h.set_index("date")["SPY"][q.index.year == 2016].mean()
    q[first_year] = y2016
    return q


def main():
    snap = market.load_snapshot(ROOT / "data" / "raw", STAMP)
    h = snap["history"]["data"].copy()
    h["q"] = dividend_yield(h).to_numpy()
    h = h.set_index("date")
    dates = h.index

    # ---------------------------------------------------- monthly hedged trades
    starts = h.groupby([dates.year, dates.month]).head(1).index
    trades = []
    for d0 in starts:
        target = d0 + pd.Timedelta(days=TENOR_DAYS)
        if target > dates[-1]:
            break
        d1 = dates[dates >= target][0]
        path = h.loc[d0:d1]
        t = (path.index - d0).days.to_numpy() / 365
        S0 = path["SPX"].iloc[0]
        r = path["IRX"].iloc[0] / 100
        q = path["q"].iloc[0]
        sig = path["VIX"].iloc[0] / 100
        res_d = hedge_short_option(path["SPX"].to_numpy(), t, r, q, sig, K=S0, hedge_every=1)
        res_w = hedge_short_option(path["SPX"].to_numpy(), t, r, q, sig, K=S0, hedge_every=5)
        # Sensitivity: sell at an ATM-vol proxy instead of VIX (VIX includes the skew premium)
        res_a = hedge_short_option(path["SPX"].to_numpy(), t, r, q, sig * ATM_RATIO, K=S0, hedge_every=1)
        trades.append({"start": d0.date(), "expiry": d1.date(), "S0": S0, "VIX": 100 * sig,
                       "realised_vol": 100 * res_d["realised_vol"], "r_%": 100 * r, "q_%": 100 * q,
                       "premium": res_d["premium"], "pnl_daily_hedge": res_d["pnl"],
                       "pnl_weekly_hedge": res_w["pnl"], "pnl_unhedged": res_d["unhedged_pnl"],
                       "pnl_at_atm_proxy": res_a["pnl"]})
    tr = pd.DataFrame(trades)
    tr["pnl_%_premium"] = 100 * tr["pnl_daily_hedge"] / tr["premium"]
    tr["pnl_bp_spot"] = 1e4 * tr["pnl_daily_hedge"] / tr["S0"]
    tr["vol_spread"] = tr["VIX"] - tr["realised_vol"]
    tr.round(4).to_csv(ROOT / "results" / "stage5_monthly_trades.csv", index=False)

    # Theory check: P&L should track (implied^2 - realised^2)
    x = (tr["VIX"] / 100) ** 2 - (tr["realised_vol"] / 100) ** 2
    y = tr["pnl_bp_spot"]
    beta, alpha = np.polyfit(x, y, 1)
    r2 = np.corrcoef(x, y)[0, 1] ** 2

    # ---------------------------------------------------- daily variance swaps
    logret = np.log(h["SPX"]).diff()
    vs = []
    for i, d0 in enumerate(dates):
        target = d0 + pd.Timedelta(days=TENOR_DAYS)
        if target > dates[-1]:
            break
        d1 = dates[dates >= target][0]
        rets = logret.loc[d0:d1].iloc[1:]
        T = (d1 - d0).days / 365
        rv = np.sqrt(np.sum(rets**2) / T)
        vs.append({"date": d0, "VIX": h.loc[d0, "VIX"], "realised_vol": 100 * rv})
    vs = pd.DataFrame(vs)
    vs["var_swap_pnl_volpts2"] = vs["VIX"] ** 2 - vs["realised_vol"] ** 2  # per unit variance notional
    vs.to_csv(ROOT / "results" / "stage5_vix_vs_realised_daily.csv", index=False)

    # ---------------------------------------------------- summary
    def sharpe(series_bp):
        return np.sqrt(12) * series_bp.mean() / series_bp.std()

    worst = tr.nsmallest(3, "pnl_bp_spot")[["start", "VIX", "realised_vol", "pnl_bp_spot"]]
    summary = {
        "trades (monthly)": len(tr),
        "period": f"{tr['start'].iloc[0]} to {tr['expiry'].iloc[-1]}",
        "mean VIX at sale %": round(tr["VIX"].mean(), 2),
        "mean realised vol over trade %": round(tr["realised_vol"].mean(), 2),
        "months where VIX > realised %": round(100 * (tr["vol_spread"] > 0).mean(), 1),
        "mean P&L, % of premium": round(tr["pnl_%_premium"].mean(), 1),
        "median P&L, % of premium": round(tr["pnl_%_premium"].median(), 1),
        "hit rate %": round(100 * (tr["pnl_daily_hedge"] > 0).mean(), 1),
        "mean P&L, bp of spot": round(tr["pnl_bp_spot"].mean(), 1),
        "annualised Sharpe (daily hedge)": round(sharpe(tr["pnl_bp_spot"]), 2),
        "ATM-proxy run (vol = 0.80 x VIX): mean P&L bp of spot":
            round((1e4 * tr["pnl_at_atm_proxy"] / tr["S0"]).mean(), 1),
        "ATM-proxy run: hit rate %": round(100 * (tr["pnl_at_atm_proxy"] > 0).mean(), 1),
        "ATM-proxy run: annualised Sharpe": round(sharpe(1e4 * tr["pnl_at_atm_proxy"] / tr["S0"]), 2),
        "std of P&L bp: daily hedge": round(tr["pnl_bp_spot"].std(), 1),
        "std of P&L bp: weekly hedge": round((1e4 * tr["pnl_weekly_hedge"] / tr["S0"]).std(), 1),
        "std of P&L bp: unhedged": round((1e4 * tr["pnl_unhedged"] / tr["S0"]).std(), 1),
        "R^2 of P&L on (implied^2 - realised^2)": round(r2, 3),
        "worst month": f"{worst.iloc[0]['start']} ({worst.iloc[0]['pnl_bp_spot']:.0f} bp; VIX "
                       f"{worst.iloc[0]['VIX']:.1f} vs realised {worst.iloc[0]['realised_vol']:.1f})",
        "daily obs: VIX vs next-30d realised": len(vs),
        "daily obs: VIX > realised %": round(100 * (vs["VIX"] > vs["realised_vol"]).mean(), 1),
        "mean variance risk premium (VIX - realised) vol pts": round((vs["VIX"] - vs["realised_vol"]).mean(), 2),
        "median variance risk premium vol pts": round((vs["VIX"] - vs["realised_vol"]).median(), 2),
    }
    s = pd.Series(summary)
    print(s.to_string())
    print("Worst 3 months:\n", worst.to_string(index=False))
    s.to_csv(ROOT / "results" / "stage5_summary.csv", header=["value"])

    # ---------------------------------------------------- charts
    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(vs["date"], vs["VIX"], lw=0.9, label="VIX (implied, at the start)")
    ax.plot(vs["date"], vs["realised_vol"], lw=0.9, label="Realised vol over the next 30 days")
    ax.set_ylabel("Volatility, %")
    ax.set_title(f"Implied usually beats realised: VIX above next-30-day realised on "
                 f"{summary['daily obs: VIX > realised %']:.0f}% of days, Jan 2016 - Nov 2026")
    ax.set_yscale("log")
    ax.set_yticks([5, 10, 20, 30, 50, 80])
    ax.get_yaxis().set_major_formatter(plt.ScalarFormatter())
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage5_vix_vs_realised.png", dpi=150)

    fig, ax = plt.subplots(figsize=(10, 4.3))
    starts_ts = pd.to_datetime(tr["start"])
    ax.plot(starts_ts, tr["pnl_bp_spot"].cumsum(), lw=1.4, label="Short ATM call, daily delta hedge")
    ax.plot(starts_ts, (1e4 * tr["pnl_weekly_hedge"] / tr["S0"]).cumsum(), lw=1, ls="--",
            label="Same, weekly hedge")
    ax.plot(starts_ts, (1e4 * tr["pnl_at_atm_proxy"] / tr["S0"]).cumsum(), lw=1, ls=":",
            label="Daily hedge, sold at ATM-vol proxy (0.80 x VIX)")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylabel("Cumulative P&L, bp of spot")
    ax.set_title(f"Selling 30-day SPX vol at VIX and delta-hedging, {len(tr)} monthly trades")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "stage5_cumulative_pnl.png", dpi=150)


if __name__ == "__main__":
    main()
