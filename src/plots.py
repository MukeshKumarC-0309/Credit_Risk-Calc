"""Charts saved to reports/. Colors follow a fixed order per model, so a model has
the same color in every chart (and in the web page)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score, roc_curve  # noqa: E402

MODEL_COLORS = {
    "Logistic Regression": "#257de0",
    "XGBoost": "#f47230",
    "LightGBM": "#00b894",
}
NEUTRAL = "#8a8a8a"
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=12, color=TEXT, pad=10)
    ax.set_xlabel(xlabel, color=TEXT_2)
    ax.set_ylabel(ylabel, color=TEXT_2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=TEXT_2)


def roc_chart(y_true, scores: dict[str, np.ndarray], path) -> None:
    """Core chart: ROC curves. The closer a curve bends to the top-left, the better
    the model ranks defaulters above non-defaulters."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    ax.plot([0, 1], [0, 1], linestyle="--", color=NEUTRAL, linewidth=1.5,
            label="Baseline: nobody defaults / coin flip (AUC 0.500)")
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y_true, s)
        auc = roc_auc_score(y_true, s)
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], linewidth=2, label=f"{name} (AUC {auc:.3f})")
    _style(ax, "ROC curves on the test set", "False-positive rate (good customers flagged)",
           "True-positive rate (defaulters caught)")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def calibration_chart(cal: pd.DataFrame, path) -> None:
    """Upgrade A: average predicted risk vs actual default rate per risk bin."""
    fig, ax = plt.subplots(figsize=(6.4, 5.4), dpi=150)
    top = max(cal["mean_predicted_risk"].max(), cal["actual_default_rate"].max()) * 1.05
    ax.plot([0, top], [0, top], linestyle="--", color=NEUTRAL, linewidth=1.5,
            label="Perfect calibration")
    for name, g in cal.groupby("model", sort=False):
        ax.plot(g["mean_predicted_risk"], g["actual_default_rate"], color=MODEL_COLORS[name],
                linewidth=2, marker="o", markersize=5, label=name)
    _style(ax, "Calibration: predicted vs actual (10 equal-size risk bins)",
           "Average predicted risk in bin", "Share who actually defaulted")
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def explanation_chart(coefs: pd.DataFrame, importance: pd.DataFrame, path, top: int = 10) -> None:
    """Upgrade D: two panels, because a coefficient and a gain share are different
    measures and must not share an axis."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 5.2), dpi=150)

    c = coefs.head(top).iloc[::-1]
    a1.barh(c["feature"], c["coefficient"], color=MODEL_COLORS["Logistic Regression"], height=0.6)
    a1.axvline(0, color="#bdbdbd", linewidth=1)
    _style(a1, f"Logistic Regression: top {top} coefficients",
           "Coefficient (standardized). Right = higher risk, left = lower", "")

    i = importance.head(top).iloc[::-1]
    a2.barh(i["feature"], i["share_of_total_gain"], color=MODEL_COLORS["XGBoost"], height=0.6)
    a2.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    _style(a2, f"XGBoost: top {top} features by gain", "Share of total gain", "")

    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
