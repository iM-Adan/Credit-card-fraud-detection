"""Unsupervised anomaly detection: Isolation Forest and Local Outlier Factor.

Labels are never used to fit these models; they are only used afterwards to
measure how well "unusual" lines up with "fraudulent".
"""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler

from . import config


def fit_isolation_forest(X_train, seed: int = config.SEED, n_estimators: int = 300,
                         max_samples: int = 4096):
    scaler = StandardScaler().fit(X_train)
    iso = IsolationForest(n_estimators=n_estimators, max_samples=min(max_samples, len(X_train)),
                          contamination="auto", n_jobs=-1, random_state=seed)
    iso.fit(scaler.transform(X_train))
    return scaler, iso


def fit_lof(X_train, seed: int = config.SEED, n_neighbors: int = 50,
            max_train: int = 60_000):
    """LOF in novelty mode, fit on a random sample of the (unlabelled) training data."""
    rng = np.random.default_rng(seed)
    if len(X_train) > max_train:
        X_train = X_train[rng.choice(len(X_train), max_train, replace=False)]
    scaler = StandardScaler().fit(X_train)
    lof = LocalOutlierFactor(n_neighbors=n_neighbors, novelty=True, n_jobs=-1)
    lof.fit(scaler.transform(X_train))
    return scaler, lof


def anomaly_scores(scaler, model, X) -> np.ndarray:
    """Higher = more anomalous."""
    return -model.score_samples(scaler.transform(X))
