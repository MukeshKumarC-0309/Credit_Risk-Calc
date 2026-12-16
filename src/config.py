"""Shared settings for both people. Import from here instead of hard-coding values."""

from pathlib import Path

SEED = 42          # one seed everywhere so results can be reproduced
TEST_SIZE = 0.2    # random split (stratified on the default flag)
VAL_SIZE = 0.2     # share of the TRAINING part set aside as the validation slice

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"   # gitignored (row-level outputs)
REPORTS_DIR = ROOT / "reports"
SITE_DIR = ROOT / "site"

UCI_CSV = DATA_DIR / "uci_default_credit.csv"
