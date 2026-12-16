"""Upgrades A-D. Each function takes scores that were already produced and returns a
table; nothing here trains a model or picks anything on the test set.

A  calibration_table : does "30% risk" mean about 30% default?
B  approval_table    : approve the safest X%, what default rate remains?
C  group_errors      : do flag, false-positive and miss rates differ by group? (audit)
D  logreg_coefficients / xgb_importance : what drives the scores?
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Plain-language names for every column a model can use.
_MONTH = {"SEP": "September", "AUG": "August", "JUL": "July",
          "JUN": "June", "MAY": "May", "APR": "April"}
DESCRIPTIONS = {
    "LIMIT_BAL": "credit limit",
    "AGE": "age",
    "EDUCATION": "education level code",
    "MARRIAGE": "marital status code",
    **{f"PAY_{m}": f"repayment status in {n} (higher = more months late)" for m, n in _MONTH.items()},
    **{f"BILL_AMT_{m}": f"bill amount in {n}" for m, n in _MONTH.items()},
    **{f"PAY_AMT_{m}": f"amount paid in {n}" for m, n in _MONTH.items()},
    # one-hot columns (compared with code 1)
    "EDUCATION_2": "education = university (vs graduate school)",
    "EDUCATION_3": "education = high school (vs graduate school)",
    "EDUCATION_4": "education = others (vs graduate school)",
    "MARRIAGE_2": "marital status = single (vs married)",
    "MARRIAGE_3": "marital status = others (vs married)",
}

SMALL_GROUP = 200   # protocol: fewer test customers than this = unreliable


# ------------------------------------------------------------- A: calibration

def calibration_table(y_true, scores: dict[str, np.ndarray], n_bins: int = 10) -> pd.DataFrame:
    """Put test customers into 10 equal-size bins by predicted risk. In each bin,
    compare the average predicted risk with the share who actually defaulted."""
    y_true = np.asarray(y_true)
    rows = []
    for model, s in scores.items():
        bins = pd.qcut(s, q=n_bins, labels=False, duplicates="drop")
        for b in np.unique(bins):
            mask = bins == b
            rows.append({
                "model": model,
                "risk_bin": int(b) + 1,                    # 1 = safest tenth
                "n_customers": int(mask.sum()),
                "mean_predicted_risk": float(s[mask].mean()),
                "actual_default_rate": float(y_true[mask].mean()),
            })
    df = pd.DataFrame(rows)
    df["gap"] = df["actual_default_rate"] - df["mean_predicted_risk"]
    return df


# ------------------------------------------------------- B: approval vs default

def approval_table(y_true, scores: dict[str, np.ndarray],
                   rates=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0)) -> pd.DataFrame:
    """Sort customers safest first and approve the top X%. Rank-based: no threshold."""
    y_true = np.asarray(y_true)
    total_defaulters = y_true.sum()
    rows = []
    for model, s in scores.items():
        order = np.argsort(s, kind="stable")          # lowest risk first
        y_sorted = y_true[order]
        for r in rates:
            k = int(round(r * len(y_sorted)))
            approved = y_sorted[:k]
            rows.append({
                "model": model,
                "approval_rate": round(float(r), 2),
                "n_approved": k,
                "default_rate_among_approved": float(approved.mean()),
                "share_of_all_defaulters_approved": float(approved.sum() / total_defaulters),
            })
    return pd.DataFrame(rows)


# ------------------------------------------------------------ C: group errors

def age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, bins=[0, 29, 39, 49, 200],
                  labels=["under 30", "30-39", "40-49", "50+"]).astype(str)


GROUP_LABELS = {
    "SEX": {1: "male", 2: "female"},
    "EDUCATION": {1: "graduate school", 2: "university", 3: "high school", 4: "others"},
    "MARRIAGE": {1: "married", 2: "single", 3: "others"},
}


def flag_cutoff(val_scores: np.ndarray, default_rate: float) -> float:
    """Protocol rule: on the VALIDATION slice, choose the cutoff that flags the
    same share of customers as the overall default rate."""
    return float(np.quantile(val_scores, 1 - default_rate))


def _rates(y: np.ndarray, flagged: np.ndarray) -> dict:
    neg, pos = (y == 0), (y == 1)
    return {
        "n_customers": int(len(y)),
        "n_defaulters": int(pos.sum()),
        "actual_default_rate": float(y.mean()),
        "flag_rate": float(flagged.mean()),
        # flagged but did not default, out of everyone who did not default
        "false_positive_rate": float(flagged[neg].mean()) if neg.any() else np.nan,
        # defaulted but not flagged, out of everyone who defaulted
        "miss_rate": float((~flagged[pos]).mean()) if pos.any() else np.nan,
    }


def group_errors(test: pd.DataFrame, y_true, scores: np.ndarray, cutoff: float) -> pd.DataFrame:
    """Audit table: one row per group. This shows WHERE errors fall unevenly;
    it does not prove the model is fair or unfair, and it does not explain why."""
    y = np.asarray(y_true)
    flagged = np.asarray(scores) >= cutoff
    groups = {
        "SEX": test["SEX"].map(GROUP_LABELS["SEX"]),
        "EDUCATION": test["EDUCATION"].map(GROUP_LABELS["EDUCATION"]),
        "MARRIAGE": test["MARRIAGE"].map(GROUP_LABELS["MARRIAGE"]),
        "AGE_BAND": age_band(test["AGE"]),
    }
    rows = [{"attribute": "ALL", "group": "all test customers", **_rates(y, flagged)}]
    for attr, labels in groups.items():
        labels = labels.to_numpy()
        for g in pd.unique(labels):
            m = labels == g
            rows.append({"attribute": attr, "group": g, **_rates(y[m], flagged[m])})
    df = pd.DataFrame(rows)
    df["reliable"] = df["n_customers"] >= SMALL_GROUP
    return df


# ------------------------------------------------------------ D: explanations

def logreg_coefficients(pipeline) -> pd.DataFrame:
    """Coefficients of the Logistic Regression, on standardized inputs.
    odds_multiplier = how the odds of default change for +1 standard deviation
    (numbers) or for being in that group instead of the reference group (labels)."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    coefs = pipeline.named_steps["model"].coef_[0]
    df = pd.DataFrame({"feature": [n.split("__", 1)[1] for n in names], "coefficient": coefs})
    df["odds_multiplier"] = np.exp(df["coefficient"])
    df["abs_coefficient"] = df["coefficient"].abs()
    df = df.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    def explain(row) -> str:
        desc = DESCRIPTIONS.get(row.feature, row.feature)
        direction = "higher" if row.coefficient > 0 else "lower"
        is_group = row.feature.startswith(("EDUCATION_", "MARRIAGE_"))
        unit = "being in this group" if is_group else "one standard deviation more"
        return (f"{desc}: {unit} goes with {direction} predicted risk "
                f"(odds of default x{row.odds_multiplier:.2f}).")

    df["plain_language"] = df.apply(explain, axis=1)
    return df[["rank", "feature", "coefficient", "odds_multiplier", "plain_language"]]


def xgb_importance(model) -> pd.DataFrame:
    """XGBoost 'gain' importance: how much each feature improved the trees' splits,
    as a share of the total. Big = the model leaned on it a lot. Not cause and effect."""
    gain = model.get_booster().get_score(importance_type="gain")
    df = pd.DataFrame({"feature": list(gain), "gain": list(gain.values())})
    df["share_of_total_gain"] = df["gain"] / df["gain"].sum()
    df = df.sort_values("gain", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1
    df["description"] = df["feature"].map(lambda f: DESCRIPTIONS.get(f, f))
    return df[["rank", "feature", "description", "gain", "share_of_total_gain"]]


def explanation_notes(coefs: pd.DataFrame, importance: pd.DataFrame, top: int = 5) -> str:
    """Short plain-language notes, built from the two tables above (never typed by hand)."""
    lr_top = coefs.head(top)
    xgb_top = importance.head(top)
    # "EDUCATION_2" -> "EDUCATION" so one-hot columns can be matched with tree features
    lr_set = {f.split("_")[0] if f.startswith(("EDUCATION_", "MARRIAGE_")) else f
              for f in lr_top["feature"]}
    xgb_set = set(xgb_top["feature"])
    shared = sorted(lr_set & xgb_set)

    lines = ["# What drives the scores (generated by scripts/run_all.py)", "",
             f"## Logistic Regression: the {top} largest standardized coefficients", ""]
    lines += [f"{r.rank}. {r.plain_language}" for r in lr_top.itertuples()]
    lines += ["", f"## XGBoost: the {top} features with the most gain", ""]
    lines += [f"{r.rank}. {r.description} ({r.share_of_total_gain:.1%} of total gain)"
              for r in xgb_top.itertuples()]
    lines += ["", "## Do the two models agree?", ""]
    if shared:
        lines.append(f"Both top-{top} lists contain: {', '.join(shared)}.")
    else:
        lines.append(f"The two top-{top} lists share no features.")
    lines += [
        "",
        "## Read with care",
        "",
        "- Importance and coefficients show what the model leaned on, not cause and effect.",
        "- The six bill amounts move together. When columns are this correlated, "
        "Logistic Regression can split weight between them oddly, even giving one a "
        "sign that looks backwards. Read the bill and payment columns as a group.",
        "- The 'others' groups for education and marital status are small, so any "
        "coefficient on them rests on few customers and is uncertain, even if it is large.",
        "- XGBoost gain uses the raw education and marital codes, Logistic Regression "
        "uses one column per group, so those two rows are not directly comparable.",
    ]
    return "\n".join(lines) + "\n"
