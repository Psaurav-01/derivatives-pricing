"""Rebuild every result and figure from the committed data snapshot, in order.

Run from the repo root:  python scripts/run_all.py
(To download a fresh snapshot first: python scripts/fetch_options.py, then update STAMP in each script.)
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

for name in ["data_quality", "stage1_real_data", "stage2_real_data", "stage3_monte_carlo",
             "stage4_vol_smile", "stage5_hedging_backtest"]:
    print(f"\n===== {name} =====")
    runpy.run_path(str(ROOT / "scripts" / f"{name}.py"), run_name="__main__")
