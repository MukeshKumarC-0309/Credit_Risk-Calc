"""One shared evaluation function. Both people use it so numbers are comparable.

Plain-language definitions (see docs/06-glossary.md):
  * AUC: pick one customer who defaulted and one who did not. AUC is how often
    the model gives the defaulter the higher risk score. 0.5 = coin flip,
    1.0 = perfect. It only uses the ranking of scores, so it needs no threshold.
  * "Nobody defaults" accuracy: the accuracy you get by predicting "no default"
    for everyone. It looks high (most customers do not default) while catching
    zero defaulters, which is why we do not judge models on accuracy.

Usage:
    from src.evaluate import evaluate
    row = evaluate(y_test, model.predict_proba(X_test)[:, 1], name="Logistic Regression")
"""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import roc_auc_score


def evaluate(y_true, y_score, name: str = "model") -> dict:
    """Score one model on one set of customers.

    y_true  : actual outcome, 1 = defaulted, 0 = did not.
    y_score : the model's risk score for each customer (higher = riskier),
              usually predict_proba(X)[:, 1]. Do NOT pass 0/1 predictions:
              AUC needs the full scores to rank customers.
    name    : label for the results table.

    Returns a dict, so rows from several models can go straight into
    pd.DataFrame([...]) and then to reports/.
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score, dtype=float).ravel()

    if y_true.shape != y_score.shape:
        raise ValueError(f"y_true has {y_true.size} rows but y_score has {y_score.size}.")
    if not set(np.unique(y_true)) <= {0, 1}:
        raise ValueError("y_true must contain only 0 and 1.")
    if np.unique(y_true).size < 2:
        raise ValueError("y_true needs both defaulters and non-defaulters to compute AUC.")

    # A common slip: passing predict() (0/1 labels) instead of predict_proba().
    # A constant score (the "nobody defaults" baseline) is fine and gives AUC 0.5.
    unique_scores = np.unique(y_score)
    if unique_scores.size == 2 and set(unique_scores) <= {0.0, 1.0}:
        warnings.warn(f"[{name}] y_score looks like 0/1 labels. Pass predicted "
                      "probabilities (predict_proba(X)[:, 1]) for a meaningful AUC.")

    default_rate = y_true.mean()
    return {
        "model": name,
        "n_customers": int(y_true.size),
        "default_rate": float(default_rate),
        "auc": float(roc_auc_score(y_true, y_score)),
        # Accuracy of predicting "no default" for everyone = share who did not default.
        "nobody_defaults_accuracy": float(1 - default_rate),
        # The model's own accuracy at a fixed 0.5 cutoff (not tuned), shown next
        # to the line above to make the point that accuracy barely separates
        # a useful model from a useless one.
        "accuracy_at_0_5": float(((y_score >= 0.5).astype(int) == y_true).mean()),
    }
