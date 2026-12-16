#!/usr/bin/env python3
"""Day-0 data download and verification for Past Due.

Run from the repo root:
    python scripts/download_data.py

What it does:
  * Fetches the UCI Default of Credit Card Clients dataset (id 350) with the
    ucimlrepo package and saves it to data/raw/uci_default_credit.csv.
  * Checks the row count (30,000) and prints the default rate.

Exits with a non-zero code if a check fails, so a broken download is
never mistaken for a good one.
"""

import sys
from pathlib import Path

# Windows consoles can use a legacy encoding; never crash on a print.
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(errors='replace')

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
UCI_OUT = RAW / "uci_default_credit.csv"

UCI_ID = 350
UCI_ROWS = 30_000
UCI_DEFAULTS = 6_636  # about 22.12% of rows; a mismatch only warns


def check_uci(df) -> bool:
    ok = True
    print(f"[uci] shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"[uci] columns: {list(df.columns)}")
    if df.shape[0] != UCI_ROWS:
        print(f"[uci] FAIL: expected {UCI_ROWS:,} rows")
        ok = False
    # The target is the last column (features first, then target).
    target = df.iloc[:, -1]
    defaults = int(target.sum())
    rate = defaults / len(df) * 100
    print(f"[uci] default flag ('{df.columns[-1]}'): {defaults:,} defaults ({rate:.2f}%)")
    if defaults != UCI_DEFAULTS:
        print(f"[uci] WARNING: expected about {UCI_DEFAULTS:,} defaults. "
              "Check the target column before using it.")
    return ok


def get_uci() -> bool:
    import pandas as pd

    if UCI_OUT.exists():
        print(f"[uci] already present: {UCI_OUT.name}")
        return check_uci(pd.read_csv(UCI_OUT))
    try:
        from ucimlrepo import fetch_ucirepo
    except ImportError:
        print("[uci] FAIL: ucimlrepo is not installed. Run: pip install -r requirements.txt")
        return False
    try:
        ds = fetch_ucirepo(id=UCI_ID)
    except Exception as exc:  # network errors, UCI outage, etc.
        print(f"[uci] FAIL: download error: {exc}")
        print("[uci] Retry later, or download the file from a mirror "
              "(OpenML, Hugging Face).")
        return False
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    RAW.mkdir(parents=True, exist_ok=True)
    df.to_csv(UCI_OUT, index=False)
    print(f"[uci] saved {UCI_OUT}")
    return check_uci(df)


def main() -> int:
    ok = get_uci()
    print("\nSummary")
    print(f"  UCI: {'OK' if ok else 'FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
