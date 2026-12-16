"""Load the UCI Default of Credit Card Clients data as a clean DataFrame.

Both people use `load_uci()` so everyone works from the same columns.

What "clean" means here:
  * The raw file uses anonymous names X1..X23 and Y. We rename them to
    readable names using the dataset page's variable list (see RENAME below).
  * Undocumented codes are handled as logged in the decision log
    (docs/03-experiment-protocol.md, 2026-12-14):
      - EDUCATION 0, 5, 6 -> 4 ("others")
      - MARRIAGE 0        -> 3 ("others")
      - PAY_* -2 and 0 are kept as numbers, so -2, -1, 0 still sort before
        "months late" (1..9).
    Pass recode=False to see the codes exactly as they are in the file.
    `report_value_codes()` lists the codes.

Usage:
    from src.data import load_uci, MODEL_FEATURES, TARGET
    df = load_uci()
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# Allow `python src/data.py` as well as `from src.data import ...`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import SEED, TEST_SIZE, UCI_CSV, VAL_SIZE  # noqa: E402

# Repayment months, newest first. X6 is September 2005, X11 is April 2005.
# Month names avoid the confusing PAY_0, PAY_2.. numbering (there is no
# PAY_1) that some copies of this dataset use.
MONTHS = ["SEP", "AUG", "JUL", "JUN", "MAY", "APR"]

# Raw UCI name -> readable name. Order follows the dataset page.
RENAME = {
    "X1": "LIMIT_BAL",   # credit limit (NT dollars), includes family credit
    "X2": "SEX",         # 1 = male, 2 = female
    "X3": "EDUCATION",   # documented: 1 grad school, 2 university, 3 high school, 4 others
    "X4": "MARRIAGE",    # documented: 1 married, 2 single, 3 others
    "X5": "AGE",         # years
    **{f"X{6 + i}": f"PAY_{m}" for i, m in enumerate(MONTHS)},        # repayment status
    **{f"X{12 + i}": f"BILL_AMT_{m}" for i, m in enumerate(MONTHS)},  # bill statement amount
    **{f"X{18 + i}": f"PAY_AMT_{m}" for i, m in enumerate(MONTHS)},   # amount paid
    "Y": "DEFAULT",      # 1 = defaulted on next month's payment, 0 = did not
}

TARGET = "DEFAULT"
PAY_STATUS_COLS = [f"PAY_{m}" for m in MONTHS]

# Kept in the data for the group-error audit (Upgrade C).
SENSITIVE_COLS = ["SEX", "EDUCATION", "MARRIAGE", "AGE"]

# Hard rule 6: SEX is not a model feature (decision log, 2026-12-08).
MODEL_FEATURES = [c for c in RENAME.values() if c not in ("SEX", TARGET)]

# Codes the dataset page describes. Anything else is "undocumented".
DOCUMENTED_CODES = {
    "EDUCATION": {1, 2, 3, 4},
    "MARRIAGE": {1, 2, 3},
    # -1 = paid duly, 1..8 = payment delayed that many months, 9 = 9+ months
    "PAY": {-1, 1, 2, 3, 4, 5, 6, 7, 8, 9},
}

# Undocumented codes merged into the documented "others" group
# (decision log, 2026-12-14). They are rare, and "others" is the only
# documented group they could reasonably belong to.
RECODE = {
    "EDUCATION": {0: 4, 5: 4, 6: 4},
    "MARRIAGE": {0: 3},
}

_printed_columns = False  # print the column list only on the first call


def load_uci(path: Path = UCI_CSV, recode: bool = True) -> pd.DataFrame:
    """Read the downloaded CSV, check it, and return it with readable names.

    recode=True (the default everyone should use) applies RECODE.
    recode=False returns the raw codes, for inspection only.
    """
    global _printed_columns

    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Run: .\\.venv\\Scripts\\python.exe scripts\\download_data.py"
        )
    raw = pd.read_csv(path, encoding="utf-8")

    if not _printed_columns:
        print(f"[data] raw columns in file: {list(raw.columns)}")

    # Fail loudly if the file is a different copy (e.g. a mirror with other names).
    missing = [c for c in RENAME if c not in raw.columns]
    extra = [c for c in raw.columns if c not in RENAME]
    if missing or extra:
        raise ValueError(
            f"Unexpected columns. Missing: {missing}. Extra: {extra}. "
            "This loader expects the ucimlrepo copy (X1..X23, Y)."
        )

    df = raw.rename(columns=RENAME)[list(RENAME.values())]

    if df.isna().any().any():
        raise ValueError("The file has blank values; the UCI file should have none.")
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"{TARGET} should only contain 0 and 1.")

    if recode:
        for col, mapping in RECODE.items():
            df[col] = df[col].replace(mapping)

    if not _printed_columns:
        print(f"[data] renamed columns: {list(df.columns)}")
        print(f"[data] shape: {df.shape[0]:,} rows x {df.shape[1]} columns, "
              f"defaults: {int(df[TARGET].sum()):,} ({df[TARGET].mean():.2%})")
        _printed_columns = True
    return df


def make_splits(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split once, the same way for everyone.

    test : 20% of all customers, stratified, touched once per experiment.
    val  : 20% of the remaining training part (the validation slice), used only
           for early stopping, picking the best model and the Upgrade C cutoff.
    fit  : the rest of the training part; models learn from this.

    Stratified = the default rate is kept the same in every part.
    Every part keeps all columns, so SEX and AGE stay available for the audit;
    models select MODEL_FEATURES themselves.
    """
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(
        df, test_size=TEST_SIZE, stratify=df[TARGET], random_state=SEED)
    fit, val = train_test_split(
        train, test_size=VAL_SIZE, stratify=train[TARGET], random_state=SEED)
    return {"fit": fit, "val": val, "test": test}


def report_value_codes(df: pd.DataFrame) -> None:
    """Print the codes in EDUCATION, MARRIAGE and PAY_* and flag undocumented ones."""
    checks = [("EDUCATION", "EDUCATION"), ("MARRIAGE", "MARRIAGE")]
    checks += [(c, "PAY") for c in PAY_STATUS_COLS]
    for col, kind in checks:
        counts = df[col].value_counts().sort_index()
        undocumented = {int(k): int(v) for k, v in counts.items()
                        if k not in DOCUMENTED_CODES[kind]}
        print(f"[codes] {col:<10} all: { {int(k): int(v) for k, v in counts.items()} }")
        if undocumented:
            print(f"[codes] {'':<10} NOT on the dataset page: {undocumented}")


if __name__ == "__main__":
    print("--- raw codes (as in the file) ---")
    report_value_codes(load_uci(recode=False))
    print("--- after recoding (what the models see) ---")
    data = load_uci()
    report_value_codes(data)
    print(f"[data] model features ({len(MODEL_FEATURES)}): {MODEL_FEATURES}")
