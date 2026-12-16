#!/usr/bin/env python3
"""Run the whole Past Due pipeline: core, Extension E, Upgrades A-D.

Run from the repo root:
    .\\.venv\\Scripts\\python.exe scripts\\run_all.py

Every number in reports/ comes from this script. The test set is scored once per
model; all choices (early stopping, grid settings, best model, Upgrade C cutoff) are
made on the training rows or the validation slice.
"""

from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(errors="replace")   # Windows consoles: never crash on a print

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import lightgbm  # noqa: E402
import sklearn  # noqa: E402
import xgboost  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

from src import models, plots, upgrades  # noqa: E402
from src.config import PROCESSED_DIR, REPORTS_DIR, SEED  # noqa: E402
from src.data import TARGET, load_uci, make_splits  # noqa: E402
from src.evaluate import evaluate  # noqa: E402

BASELINE = "Baseline (nobody defaults)"


def step(msg: str) -> None:
    print(f"\n=== {msg} ===", flush=True)


def save_csv(df: pd.DataFrame, name: str) -> None:
    path = REPORTS_DIR / name
    df.to_csv(path, index=False, encoding="utf-8", float_format="%.6f")
    print(f"  saved reports/{name}")


def result_row(name, part, settings, y_val, val_s, y_test, test_s, cv_auc=None) -> dict:
    """One row of the comparison table, built with the shared evaluate()."""
    row = evaluate(y_test, test_s, name)
    return {
        "model": name,
        "part": part,
        "settings": settings,
        "cv_auc": cv_auc,
        "val_auc": float(roc_auc_score(y_val, val_s)),
        "test_auc": row["auc"],
        "accuracy_at_0_5": row["accuracy_at_0_5"],
        "nobody_defaults_accuracy": row["nobody_defaults_accuracy"],
        "n_test_customers": row["n_customers"],
        "test_default_rate": row["default_rate"],
    }


def main() -> int:
    t0 = time.time()
    REPORTS_DIR.mkdir(exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    step("Load and split")
    df = load_uci()
    parts = make_splits(df)
    fit, val, test = parts["fit"], parts["val"], parts["test"]
    for k, p in parts.items():
        print(f"  {k:<5} {len(p):>6,} rows, default rate {p[TARGET].mean():.2%}")
    y_val, y_test = val[TARGET].to_numpy(), test[TARGET].to_numpy()

    # scores[name] = (validation scores, test scores)
    scores: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    settings: dict[str, str] = {}

    # ------------------------------------------------------------------ core
    step("Core: baseline, Logistic Regression, XGBoost")
    scores[BASELINE] = (np.zeros(len(val)), np.zeros(len(test)))
    settings[BASELINE] = "constant score 0 for everyone"

    lr = models.train_logreg(fit)
    scores["Logistic Regression"] = (models.risk_scores(lr, val), models.risk_scores(lr, test))
    settings["Logistic Regression"] = "one-hot EDUCATION/MARRIAGE, scaled numbers, L2 C=1"

    xgb = models.train_xgboost(fit, val)
    scores["XGBoost"] = (models.risk_scores(xgb, val), models.risk_scores(xgb, test))
    settings["XGBoost"] = (f"depth 4, lr 0.05, early stopping on validation -> "
                           f"{xgb.best_iteration + 1} trees")

    core_names = [BASELINE, "Logistic Regression", "XGBoost"]
    core = pd.DataFrame([result_row(n, "core", settings[n], y_val, scores[n][0],
                                    y_test, scores[n][1]) for n in core_names])
    save_csv(core, "core_results.csv")
    plots.roc_chart(y_test, {n: scores[n][1] for n in core_names[1:]},
                    REPORTS_DIR / "roc_core.png")
    print("  saved reports/roc_core.png")

    # ----------------------------------------------------------- Extension E
    step("Extension E: LightGBM and grid search (5-fold CV on training rows, AUC)")
    lgbm = models.train_lightgbm(fit, val)
    scores["LightGBM"] = (models.risk_scores(lgbm, val), models.risk_scores(lgbm, test))
    settings["LightGBM"] = (f"31 leaves, lr 0.05, early stopping on validation -> "
                            f"{lgbm.best_iteration_} trees")

    cv_auc = {}
    searches = {}
    for key, name in [("xgboost", "XGBoost (grid-tuned)"), ("lightgbm", "LightGBM (grid-tuned)")]:
        t = time.time()
        gs = models.grid_search(key, fit)
        searches[name] = gs
        scores[name] = (models.risk_scores(gs.best_estimator_, val),
                        models.risk_scores(gs.best_estimator_, test))
        settings[name] = ", ".join(f"{k}={v}" for k, v in gs.best_params_.items())
        cv_auc[name] = float(gs.best_score_)
        print(f"  {name}: {len(gs.cv_results_['params'])} settings x 5 folds "
              f"in {time.time() - t:.0f}s, best {settings[name]}")
        save_csv(pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score",
                                                "rank_test_score"]]
                 .sort_values("rank_test_score"),
                 f"grid_{key}.csv")

    ext_names = ["LightGBM", "XGBoost (grid-tuned)", "LightGBM (grid-tuned)"]
    ext = pd.DataFrame([result_row(n, "extension", settings[n], y_val, scores[n][0],
                                   y_test, scores[n][1], cv_auc.get(n)) for n in ext_names])
    save_csv(ext, "extension_results.csv")
    all_results = pd.concat([core, ext], ignore_index=True)
    save_csv(all_results, "all_results.csv")

    # ------------------------------------------------- Upgrade A: calibration
    step("Upgrade A: calibration")
    main3 = {n: scores[n][1] for n in ["Logistic Regression", "XGBoost", "LightGBM"]}
    cal = upgrades.calibration_table(y_test, main3)
    save_csv(cal, "calibration.csv")
    plots.calibration_chart(cal, REPORTS_DIR / "calibration.png")
    print("  saved reports/calibration.png")

    # ---------------------------------------------- Upgrade B: approval table
    step("Upgrade B: approval vs default")
    save_csv(upgrades.approval_table(y_test, main3), "approval_table.csv")
    # finer 5%-step version, used by the interactive chart on the web page
    fine = np.round(np.arange(0.05, 1.0001, 0.05), 2)
    save_csv(upgrades.approval_table(y_test, main3, rates=fine), "approval_curve.csv")

    # -------------------------------------------- Upgrade C: group-error audit
    step("Upgrade C: group-error audit")
    candidates = [n for n in scores if n != BASELINE]
    best = max(candidates, key=lambda n: roc_auc_score(y_val, scores[n][0]))  # chosen on validation
    train_default_rate = float(pd.concat([fit, val])[TARGET].mean())
    cutoff = upgrades.flag_cutoff(scores[best][0], train_default_rate)
    print(f"  model (best validation AUC): {best}; cutoff {cutoff:.4f} "
          f"(flags {train_default_rate:.2%} of the validation slice)")
    ge = upgrades.group_errors(test, y_test, scores[best][1], cutoff)
    ge.insert(0, "model", best)
    ge["cutoff"] = cutoff
    save_csv(ge, "group_errors.csv")

    # -------------------------------------------------- Upgrade D: explanations
    step("Upgrade D: explanations")
    coefs = upgrades.logreg_coefficients(lr)
    imp = upgrades.xgb_importance(xgb)
    save_csv(coefs, "lr_coefficients.csv")
    save_csv(imp, "xgb_importance.csv")
    notes = upgrades.explanation_notes(coefs, imp)
    (REPORTS_DIR / "explanation_notes.md").write_text(notes, encoding="utf-8")
    print("  saved reports/explanation_notes.md")
    plots.explanation_chart(coefs, imp, REPORTS_DIR / "explanations.png")
    print("  saved reports/explanations.png")

    # --------------------------------------------------------- run details
    # Row-level predictions stay in data/ (gitignored) for the failure analysis.
    preds = test[["SEX", "EDUCATION", "MARRIAGE", "AGE", TARGET]].copy()
    for n in candidates:
        preds[f"score_{n}"] = scores[n][1]
    preds.to_csv(PROCESSED_DIR / "test_predictions.csv", encoding="utf-8")
    print("\n  saved data/processed/test_predictions.csv (gitignored)")

    info = {
        "seed": SEED,
        "rows": {k: len(p) for k, p in parts.items()},
        "default_rate": {k: float(p[TARGET].mean()) for k, p in parts.items()},
        "group_audit_model": best,
        "group_audit_cutoff": cutoff,
        "group_audit_target_flag_share": train_default_rate,
        "xgboost_trees": int(xgb.best_iteration + 1),
        "lightgbm_trees": int(lgbm.best_iteration_),
        "grid_best": {n: s.best_params_ for n, s in searches.items()},
        "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                     "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
                     "lightgbm": lightgbm.__version__},
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print("  saved reports/run_info.json")

    step("Comparison table (test set)")
    show = all_results[["model", "cv_auc", "val_auc", "test_auc", "accuracy_at_0_5"]]
    print(show.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nDone in {time.time() - t0:.0f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
