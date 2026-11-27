"""Matplotlib figures used by the pipeline and the notebooks."""
from __future__ import annotations

from pathlib import Path

import sys

import matplotlib

if "ipykernel" not in sys.modules:  # headless for scripts/CI, inline in notebooks
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

# Validated categorical order (blue, orange, aqua) + neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
SERIES = [BLUE, ORANGE, AQUA]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
LEGIT, FRAUD = BLUE, ORANGE

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
    "axes.edgecolor": TEXT_2, "axes.labelcolor": TEXT, "text.color": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, path: Path | None):
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def eda_overview(df: pd.DataFrame, path=None):
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))

    # 1. amount distribution by class (log x)
    bins = np.logspace(0, np.log10(df["amt"].max() + 1), 60)
    for label, color, name in [(0, LEGIT, "Legitimate"), (1, FRAUD, "Fraud")]:
        ax[0, 0].hist(df.loc[df.is_fraud == label, "amt"], bins=bins, density=True,
                      histtype="step", lw=2, color=color, label=name)
    ax[0, 0].set_xscale("log")
    ax[0, 0].set(title="Transaction amount by class", xlabel="Amount ($, log scale)",
                 ylabel="Density")
    ax[0, 0].legend()

    # 2. fraud rate by hour
    by_hour = df.groupby("hour")["is_fraud"].mean() * 100
    ax[0, 1].plot(by_hour.index, by_hour.values, color=FRAUD, marker="o", ms=4)
    ax[0, 1].set(title="Fraud rate by hour of day", xlabel="Hour", ylabel="Fraud rate (%)",
                 xticks=range(0, 24, 3))

    # 3. fraud rate by category
    by_cat = (df.groupby("category")["is_fraud"].mean() * 100).sort_values()
    ax[1, 0].barh(by_cat.index, by_cat.values, color=FRAUD, height=0.7)
    ax[1, 0].set(title="Fraud rate by merchant category", xlabel="Fraud rate (%)")
    ax[1, 0].grid(axis="y", visible=False)

    # 4. 24h card spend (velocity) by class
    bins = np.linspace(0, df["card_amt_24h_log"].quantile(0.999), 60)
    for label, color, name in [(0, LEGIT, "Legitimate"), (1, FRAUD, "Fraud")]:
        ax[1, 1].hist(df.loc[df.is_fraud == label, "card_amt_24h_log"], bins=bins,
                      density=True, histtype="step", lw=2, color=color, label=name)
    ax[1, 1].set(title="Card spend in previous 24h (SQL window)",
                 xlabel="log(1 + $ spent by card in last 24h)", ylabel="Density")
    ax[1, 1].legend()

    n, f = len(df), int(df.is_fraud.sum())
    fig.suptitle(f"{n:,} transactions, {f:,} fraud ({f / n:.2%})", fontsize=12,
                 fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    return _save(fig, path)


def cv_curves(y, oof: dict, path=None):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for (name, p), color in zip(oof.items(), SERIES):
        fpr, tpr, _ = roc_curve(y, p)
        prec, rec, _ = precision_recall_curve(y, p)
        ax[0].plot(fpr, tpr, color=color, label=name)
        ax[1].plot(rec, prec, color=color, label=name)
    ax[0].plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--")
    ax[0].set(title="ROC (out-of-fold, 5-fold stratified CV)",
              xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(y.mean(), color=TEXT_2, lw=1, ls="--")
    ax[1].set(title="Precision-recall (out-of-fold)", xlabel="Recall", ylabel="Precision")
    for a in ax:
        a.legend(loc="lower right" if a is ax[0] else "upper right")
    fig.tight_layout()
    return _save(fig, path)


def threshold_tradeoff(y, prob, chosen: float, model_name: str, path=None):
    prec, rec, thr = precision_recall_curve(y, prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(thr, prec[:-1], color=BLUE, label="Precision")
    ax.plot(thr, rec[:-1], color=ORANGE, label="Recall")
    ax.plot(thr, f1, color=AQUA, label="F1")
    ax.axvline(chosen, color=TEXT, lw=1, ls=":")
    ax.annotate(f"tuned threshold = {chosen:.2f}", (chosen, 0.04), xytext=(6, 0),
                textcoords="offset points", color=TEXT, fontsize=9)
    ax.axvline(0.5, color=TEXT_2, lw=1, ls="--")
    ax.annotate("default 0.50", (0.5, 0.12), xytext=(6, 0), textcoords="offset points",
                color=TEXT_2, fontsize=9)
    ax.set(title=f"Decision threshold tuning - {model_name} (out-of-fold)",
           xlabel="Decision threshold", ylabel="Score", xlim=(0, 1), ylim=(0, 1.02))
    ax.legend(loc="lower right", bbox_to_anchor=(0.9, 0.12))
    fig.tight_layout()
    return _save(fig, path)


def holdout_pr(y, scores: dict, path=None):
    """PR curves on the hold-out set; supervised vs unsupervised."""
    colors = SERIES + ["#6a4ce2", "#008a17"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for (name, s), color in zip(scores.items(), colors):
        prec, rec, _ = precision_recall_curve(y, s)
        ax.plot(rec, prec, color=color, label=name,
                ls="--" if "Forest" in name or "LOF" in name else "-")
    ax.axhline(y.mean(), color=TEXT_2, lw=1, ls=":")
    ax.set(title="Hold-out precision-recall: supervised (solid) vs anomaly detection (dashed)",
           xlabel="Recall", ylabel="Precision", ylim=(0, 1.02))
    ax.legend(loc="upper right")
    fig.tight_layout()
    return _save(fig, path)


def ablation(tables: dict[str, pd.DataFrame], path=None):
    """tables: {metric name: DataFrame(index=model, columns=configuration)}."""
    fig, axes = plt.subplots(1, len(tables), figsize=(6.5 * len(tables), 4.6))
    axes = np.atleast_1d(axes)
    for ax, (metric, table) in zip(axes, tables.items()):
        n = len(table.columns)
        width = 0.8 / n
        x = np.arange(len(table.index))
        for i, (col, color) in enumerate(zip(table.columns, SERIES)):
            bars = ax.bar(x + (i - (n - 1) / 2) * width, table[col], width * 0.92,
                          color=color, label=col)
            ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2, color=TEXT)
        ax.set(xticks=x, xticklabels=table.index, ylim=(0, 1.08), ylabel=f"CV {metric}",
               title=f"{metric}")
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels), bbox_to_anchor=(0.5, 1.0))
    fig.suptitle("Ablation (5-fold CV, development period)", fontsize=12, fontweight="bold",
                 x=0.01, ha="left", y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    return _save(fig, path)


def anomaly_score_dist(y, scores: dict, path=None):
    fig, ax = plt.subplots(1, len(scores), figsize=(6 * len(scores), 4.2))
    ax = np.atleast_1d(ax)
    for a, (name, s) in zip(ax, scores.items()):
        bins = np.linspace(np.quantile(s, 0.001), np.quantile(s, 0.999), 60)
        a.hist(s[y == 0], bins=bins, density=True, histtype="step", lw=2, color=LEGIT,
               label="Legitimate")
        a.hist(s[y == 1], bins=bins, density=True, histtype="step", lw=2, color=FRAUD,
               label="Fraud")
        a.set(title=f"{name} anomaly score (hold-out)", xlabel="Anomaly score (higher = more unusual)",
              ylabel="Density")
        a.legend()
    fig.tight_layout()
    return _save(fig, path)
