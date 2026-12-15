"""Download the market data for the project from Yahoo Finance.

1. Today's listed option chains for SPX and SPY (a snapshot; free sources
   do not offer historical option quotes).
2. 10+ years of daily history: SPX, SPY (+ dividends), VIX and the 13-week
   T-bill yield, starting 2016-01-01 by default.

Usage (from the repo root):
    pip install yfinance pandas
    python scripts/fetch_options.py              # SPX (European) and SPY (American)
    python scripts/fetch_options.py --symbols SPY AAPL

Run it during US market hours (9:30-16:00 New York), so that bid/ask are live.
Outside those hours Yahoo often shows bid = ask = 0.

Output, in data/raw/:
    <SYM>_chain_<YYYY-MM-DD>.csv   one row per contract
    snapshot_<YYYY-MM-DD>.json     spot prices, the risk-free rate and when it was taken
The snapshot is committed to the repo, so every result can be reproduced
without re-downloading.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import yfinance as yf

# Yahoo symbol -> symbol used in file names. ^SPX options are European and
# cash-settled, so they suit Black-Scholes. SPY options are American, so they
# suit the binomial tree.
DEFAULT_SYMBOLS = {"^SPX": "SPX", "SPY": "SPY"}
RATE_SYMBOL = "^IRX"  # 13-week T-bill yield, in percent


def last_close(symbol: str) -> float:
    hist = yf.Ticker(symbol).history(period="5d")
    if hist.empty:
        raise RuntimeError(f"No price history for {symbol}")
    return float(hist["Close"].iloc[-1])


def pick_expiries(expiries: list[str], today: pd.Timestamp, min_days=7, max_days=400, n=8):
    """About n expiries spread evenly between min_days and max_days."""
    dated = [(e, (pd.Timestamp(e) - today).days) for e in expiries]
    dated = [(e, d) for e, d in dated if min_days <= d <= max_days]
    if len(dated) <= n:
        return [e for e, _ in dated]
    step = (len(dated) - 1) / (n - 1)
    return [dated[round(i * step)][0] for i in range(n)]


def fetch_chain(symbol: str, today: pd.Timestamp) -> pd.DataFrame:
    tk = yf.Ticker(symbol)
    frames = []
    for exp in pick_expiries(list(tk.options), today):
        chain = tk.option_chain(exp)
        for kind, df in (("call", chain.calls), ("put", chain.puts)):
            df = df.copy()
            df["type"] = kind
            df["expiry"] = exp
            frames.append(df)
    if not frames:
        raise RuntimeError(f"No option expiries found for {symbol}")
    out = pd.concat(frames, ignore_index=True)
    keep = ["contractSymbol", "type", "expiry", "strike", "bid", "ask", "lastPrice",
            "lastTradeDate", "volume", "openInterest", "impliedVolatility"]
    return out[[c for c in keep if c in out.columns]]


HISTORY_SYMBOLS = {"^SPX": "SPX", "SPY": "SPY", "^VIX": "VIX", "^IRX": "IRX"}


def fetch_history(start: str) -> pd.DataFrame:
    """Daily closes since `start`: SPX, SPY (+ its cash dividends), VIX, 13-week T-bill yield.

    Closes are NOT dividend-adjusted, because option strikes are quoted on raw prices.
    SPY dividends are kept in their own column so the hedge P&L can include them.
    """
    cols = {}
    for yahoo_sym, name in HISTORY_SYMBOLS.items():
        h = yf.Ticker(yahoo_sym).history(start=start, auto_adjust=False, actions=True)
        if h.empty:
            raise RuntimeError(f"No history for {yahoo_sym}")
        h.index = h.index.tz_localize(None).normalize()
        cols[name] = h["Close"]
        if name == "SPY":
            cols["SPY_div"] = h["Dividends"]
    out = pd.DataFrame(cols).sort_index()
    out.index.name = "date"
    # Rates and VIX can miss a day that the equity market traded: carry forward.
    out[["VIX", "IRX"]] = out[["VIX", "IRX"]].ffill()
    out["SPY_div"] = out["SPY_div"].fillna(0.0)
    return out.dropna(subset=["SPX", "SPY"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", help="Yahoo symbols (default: ^SPX SPY)")
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--history-start", default="2016-01-01",
                    help="first date of the daily price history (default 2016-01-01)")
    args = ap.parse_args()

    symbols = {s: s.lstrip("^") for s in args.symbols} if args.symbols else DEFAULT_SYMBOLS
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now(timezone.utc)
    today = pd.Timestamp(now.date())
    stamp = now.strftime("%Y-%m-%d")

    meta = {
        "taken_at_utc": now.isoformat(timespec="seconds"),
        "source": "Yahoo Finance via yfinance",
        "risk_free_rate": last_close(RATE_SYMBOL) / 100,
        "risk_free_source": f"{RATE_SYMBOL} (13-week T-bill), continuous-compounding approximation",
        "spot": {},
        "files": {},
    }
    for yahoo_sym, name in symbols.items():
        chain = fetch_chain(yahoo_sym, today)
        path = out_dir / f"{name}_chain_{stamp}.csv"
        chain.to_csv(path, index=False)
        meta["spot"][name] = last_close(yahoo_sym)
        meta["files"][name] = path.name
        print(f"{name}: {len(chain)} contracts, {chain['expiry'].nunique()} expiries -> {path}")

    hist = fetch_history(args.history_start)
    hist_path = out_dir / f"history_{stamp}.csv"
    hist.to_csv(hist_path)
    meta["history"] = {
        "file": hist_path.name,
        "first_date": str(hist.index[0].date()),
        "last_date": str(hist.index[-1].date()),
        "trading_days": int(len(hist)),
        "columns": "SPX, SPY close (unadjusted), SPY_div (cash dividend paid that day), "
                   "VIX close, IRX (13-week T-bill yield, percent)",
    }
    print(f"History: {len(hist)} days, {meta['history']['first_date']} to "
          f"{meta['history']['last_date']} -> {hist_path}")

    meta_path = out_dir / f"snapshot_{stamp}.json"
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"Spot and rate -> {meta_path}")


if __name__ == "__main__":
    main()
