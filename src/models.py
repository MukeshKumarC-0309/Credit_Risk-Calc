"""Model builders for the core (Logistic Regression, XGBoost) and Extension E (LightGBM,
grid search). Every model learns from the `fit` part only; the validation slice is used
for early stopping, never for learning weights; the test set is never seen here.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.config import SEED
from src.data import MODEL_FEATURES, TARGET

# EDUCATION and MARRIAGE are labels, not amounts ("3" is not "more" than "2"),
# so Logistic Regression gets them one-hot encoded. Tree models can split on the
# raw codes directly, so they get the columns as they are.
CATEGORICAL = ["EDUCATION", "MARRIAGE"]
NUMERIC = [c for c in MODEL_FEATURES if c not in CATEGORICAL]

EARLY_STOP_ROUNDS = 50   # stop adding trees after 50 rounds with no validation gain


def xy(part: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Model inputs and target for one data part. SEX is never in MODEL_FEATURES."""
    return part[MODEL_FEATURES], part[TARGET]


# ---------------------------------------------------------------- core models

def train_logreg(fit: pd.DataFrame) -> Pipeline:
    """Scale numbers and one-hot the two label columns inside one Pipeline,
    so the scaler and encoder only ever learn from training rows (no leakage)."""
    prep = ColumnTransformer([
        # drop="first": each label is compared with the first code (1),
        # which keeps the coefficients readable.
        ("cat", OneHotEncoder(drop="first"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    model = Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=2000)),
    ])
    X, y = xy(fit)
    return model.fit(X, y)


def train_xgboost(fit: pd.DataFrame, val: pd.DataFrame) -> XGBClassifier:
    """XGBoost with sensible defaults. Trees are added until validation AUC
    stops improving (early stopping), so we do not have to guess the count."""
    model = XGBClassifier(
        n_estimators=2000,          # upper limit; early stopping picks the real number
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        early_stopping_rounds=EARLY_STOP_ROUNDS,
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )
    X, y = xy(fit)
    Xv, yv = xy(val)
    return model.fit(X, y, eval_set=[(Xv, yv)], verbose=False)


# ------------------------------------------------------- Extension E models

def train_lightgbm(fit: pd.DataFrame, val: pd.DataFrame) -> lgb.LGBMClassifier:
    """LightGBM with sensible defaults and the same early-stopping rule as XGBoost."""
    model = lgb.LGBMClassifier(
        n_estimators=2000,
        learning_rate=0.05,
        num_leaves=31,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=SEED,
        verbose=-1,
    )
    X, y = xy(fit)
    Xv, yv = xy(val)
    return model.fit(
        X, y, eval_X=(Xv,), eval_y=(yv,), eval_metric="auc",
        callbacks=[lgb.early_stopping(EARLY_STOP_ROUNDS, verbose=False)],
    )


# Small grids on purpose: a handful of settings a beginner can explain.
XGB_GRID = {
    "max_depth": [3, 4, 5],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [200, 500],
}
LGBM_GRID = {
    "num_leaves": [15, 31, 63],
    "learning_rate": [0.03, 0.1],
    "n_estimators": [200, 500],
}


def grid_search(name: str, fit: pd.DataFrame) -> GridSearchCV:
    """Try every setting in the grid with 5-fold cross-validation INSIDE the
    training rows, scored on AUC. The best setting is then refit on all `fit` rows.
    The test set and the validation slice play no part in choosing."""
    if name == "xgboost":
        base = XGBClassifier(subsample=0.8, colsample_bytree=0.8, eval_metric="auc",
                             tree_method="hist", random_state=SEED, n_jobs=1)
        grid = XGB_GRID
    elif name == "lightgbm":
        base = lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                  random_state=SEED, verbose=-1, n_jobs=1)
        grid = LGBM_GRID
    else:
        raise ValueError(name)

    search = GridSearchCV(
        base, grid, scoring="roc_auc",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED),
        n_jobs=-1, refit=True,
    )
    X, y = xy(fit)
    return search.fit(X, y)


def risk_scores(model, part: pd.DataFrame) -> np.ndarray:
    """Predicted probability of default for every customer in `part`."""
    X, _ = xy(part)
    return model.predict_proba(X)[:, 1]
