"""Supervised models with in-fold minority oversampling and stratified k-fold CV."""
from __future__ import annotations

import time

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from . import config


def make_pipeline(estimator, oversample: bool = True, seed: int = config.SEED,
                  smote_ratio: float = 0.10, undersample_ratio: float | None = None) -> Pipeline:
    """scale -> (optional random under-sampling) -> SMOTE minority -> model.

    Samplers in an imblearn Pipeline only act during ``fit``; validation and
    test data pass through untouched, so CV scores reflect the true imbalance.

    ``smote_ratio`` is the fraud:legit ratio after oversampling (0.10 = 1:10).
    Heavier ratios raise ROC AUC but cost precision (see the ablation in the
    README), so 1:10 is the default. ``undersample_ratio`` is only used for
    KNN, whose prediction cost grows with the size of the training set.
    """
    steps = [("scale", StandardScaler())]
    if undersample_ratio is not None:
        steps.append(("under", RandomUnderSampler(sampling_strategy=undersample_ratio,
                                                  random_state=seed)))
    if oversample:
        steps.append(("smote", SMOTE(sampling_strategy=smote_ratio, k_neighbors=5,
                                     random_state=seed)))
    steps.append(("clf", estimator))
    return Pipeline(steps)


def get_models(seed: int = config.SEED) -> dict[str, Pipeline]:
    return {
        "Logistic Regression": make_pipeline(
            LogisticRegression(C=0.5, max_iter=2000, random_state=seed), seed=seed),
        "KNN": make_pipeline(
            KNeighborsClassifier(n_neighbors=50, weights="distance", n_jobs=-1), seed=seed,
            undersample_ratio=0.05),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(max_depth=10, min_samples_leaf=25,
                                   random_state=seed), seed=seed),
    }


def cross_validate(X: np.ndarray, y: np.ndarray, models: dict | None = None,
                   n_splits: int = 5, seed: int = config.SEED, verbose: bool = True):
    """Stratified k-fold CV. Returns (summary dict, out-of-fold probabilities)."""
    models = models or get_models(seed)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = {name: np.zeros(len(y)) for name in models}
    fold_auc = {name: [] for name in models}
    fold_ap = {name: [] for name in models}

    for fold, (tr, va) in enumerate(skf.split(X, y), start=1):
        for name, pipe in models.items():
            t0 = time.time()
            m = clone(pipe).fit(X[tr], y[tr])
            p = m.predict_proba(X[va])[:, 1]
            oof[name][va] = p
            fold_auc[name].append(roc_auc_score(y[va], p))
            fold_ap[name].append(average_precision_score(y[va], p))
            if verbose:
                print(f"  fold {fold}/{n_splits}  {name:20s} ROC AUC={fold_auc[name][-1]:.4f}"
                      f"  PR AUC={fold_ap[name][-1]:.4f}  ({time.time() - t0:.1f}s)")

    summary = {
        name: {
            "roc_auc_mean": float(np.mean(fold_auc[name])),
            "roc_auc_std": float(np.std(fold_auc[name])),
            "pr_auc_mean": float(np.mean(fold_ap[name])),
            "pr_auc_std": float(np.std(fold_ap[name])),
            "roc_auc_folds": [float(v) for v in fold_auc[name]],
        }
        for name in models
    }
    summary["average_roc_auc"] = float(np.mean([summary[n]["roc_auc_mean"] for n in models]))
    return summary, oof


def fit_all(X: np.ndarray, y: np.ndarray, models: dict | None = None) -> dict:
    models = models or get_models()
    return {name: clone(pipe).fit(X, y) for name, pipe in models.items()}
