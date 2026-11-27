"""Smoke tests for modelling utilities on small synthetic arrays."""
import numpy as np
from sklearn.datasets import make_classification

from fraud_detection import anomaly, evaluation, models


def data():
    return make_classification(n_samples=3000, n_features=8, weights=[0.97], flip_y=0,
                               random_state=0)


def test_smote_only_touches_training_data():
    X, y = data()
    pipe = models.get_models()["Logistic Regression"]
    Xr, yr = pipe.named_steps["smote"].fit_resample(X, y)
    assert yr.sum() > y.sum()                       # minority was oversampled
    assert len(pipe.fit(X, y).predict_proba(X)) == len(X)   # predict leaves rows untouched


def test_cross_validate_shapes():
    X, y = data()
    summary, oof = models.cross_validate(X, y, n_splits=3, verbose=False)
    assert set(oof) == {"Logistic Regression", "KNN", "Decision Tree"}
    assert all(len(p) == len(y) for p in oof.values())
    assert 0.5 < summary["average_roc_auc"] <= 1.0


def test_threshold_tuning():
    y = np.array([0] * 90 + [1] * 10)
    p = np.r_[np.linspace(0, 0.6, 90), np.linspace(0.5, 1, 10)]
    t = evaluation.tune_threshold(y, p, "f1")
    assert evaluation.threshold_metrics(y, p, t)["f1"] >= evaluation.threshold_metrics(y, p, 0.5)["f1"]
    t80 = evaluation.tune_threshold(y, p, "recall_floor", min_recall=0.8)
    assert evaluation.threshold_metrics(y, p, t80)["recall"] >= 0.8


def test_anomaly_scores_rank_outliers_higher():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(2000, 4))
    out = rng.normal(loc=8, size=(20, 4))
    for fit in (anomaly.fit_isolation_forest, anomaly.fit_lof):
        s_in = anomaly.anomaly_scores(*fit(X), X[:200])
        s_out = anomaly.anomaly_scores(*fit(X), out)
        assert s_out.mean() > s_in.mean()
