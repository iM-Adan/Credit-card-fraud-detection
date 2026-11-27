"""Metrics and precision-recall decision-threshold tuning."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score)


def threshold_metrics(y_true, y_prob, threshold: float) -> dict:
    pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
        "alerts": int(tp + fp),
    }


def tune_threshold(y_true, y_prob, strategy: str = "f1", min_recall: float = 0.80) -> float:
    """Pick a threshold on the precision-recall curve.

    strategy="f1"          -> maximise F1
    strategy="recall_floor" -> highest-precision threshold whose recall >= min_recall
    """
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    p, r = precision[:-1], recall[:-1]
    if strategy == "f1":
        f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
        return float(thresholds[int(np.argmax(f1))])
    if strategy == "recall_floor":
        ok = np.where(r >= min_recall)[0]
        if len(ok) == 0:
            return float(thresholds[0])
        return float(thresholds[ok[np.argmax(p[ok])]])
    raise ValueError(strategy)


def score_summary(y_true, y_prob) -> dict:
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
    }


def precision_at_k(y_true, scores, k: int) -> float:
    idx = np.argsort(-np.asarray(scores))[:k]
    return float(np.asarray(y_true)[idx].mean())
