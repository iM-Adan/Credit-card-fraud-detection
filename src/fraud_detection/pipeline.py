"""End-to-end pipeline.

    python -m fraud_detection.pipeline --data data/raw/fraudTest.csv

Writes reports/metrics.json, reports/RESULTS.md and figures in reports/figures/.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from . import anomaly, config, evaluation, explain, features, models, plots


def _r(x, n=4):
    if isinstance(x, dict):
        return {k: _r(v, n) for k, v in x.items()}
    if isinstance(x, list):
        return [_r(v, n) for v in x]
    if isinstance(x, float):
        return round(x, n)
    return x


def run(data: Path = config.DEFAULT_DATA, n_splits: int = 5, sample: float | None = None,
        out: Path = config.REPORTS, seed: int = config.SEED) -> dict:
    t_start = time.time()
    figs = out / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    report: dict = {"data": str(Path(data).name)}

    # 1. SQL feature engineering ------------------------------------------------
    print("[1/7] SQL window-function feature engineering (DuckDB)...")
    df = features.build_features(data)
    if sample:
        df = df.sample(frac=sample, random_state=seed)
    print(f"      {len(df):,} rows x {len(config.FEATURES)} model features")

    # 2. EDA ----------------------------------------------------------------------
    print("[2/7] EDA...")
    plots.eda_overview(df, figs / "eda_overview.png")
    plt.close("all")
    report["eda"] = {
        "transactions": int(len(df)),
        "fraud": int(df.is_fraud.sum()),
        "fraud_rate": float(df.is_fraud.mean()),
        "date_range": [str(df.ts.min()), str(df.ts.max())],
        "cards": int(df.card_id.nunique()),
        "merchants": int(df.merchant.nunique()),
        "median_amt_legit": float(df.loc[df.is_fraud == 0, "amt"].median()),
        "median_amt_fraud": float(df.loc[df.is_fraud == 1, "amt"].median()),
    }

    dev, hold = features.time_split(df)
    X_dev, y_dev = features.xy(dev)
    X_hold, y_hold = features.xy(hold)
    report["split"] = {
        "development": {"rows": len(dev), "fraud": int(y_dev.sum()),
                        "from": str(dev.ts.min()), "to": str(dev.ts.max())},
        "holdout": {"rows": len(hold), "fraud": int(y_hold.sum()),
                    "from": str(hold.ts.min()), "to": str(hold.ts.max())},
    }

    # 3. Stratified k-fold CV + oversampling ---------------------------------------
    print(f"[3/7] {n_splits}-fold stratified CV with in-fold SMOTE...")
    cv, oof = models.cross_validate(X_dev, y_dev, n_splits=n_splits, seed=seed)
    report["cv"] = cv
    print(f"      average ROC AUC (LR, KNN, DT) = {cv['average_roc_auc']:.4f}")
    plots.cv_curves(y_dev, oof, figs / "cv_roc_pr.png")
    plt.close("all")

    print("      ablation: raw-row features only (no SQL windows)...")
    base_idx = [config.FEATURES.index(f) for f in config.BASELINE_FEATURES]
    cv_base, _ = models.cross_validate(X_dev[:, base_idx], y_dev, n_splits=n_splits,
                                       seed=seed, verbose=False)
    print("      ablation: no oversampling...")
    no_os = {
        "Logistic Regression": models.make_pipeline(
            LogisticRegression(C=0.5, max_iter=2000, random_state=seed), oversample=False),
        "Decision Tree": models.make_pipeline(
            DecisionTreeClassifier(max_depth=10, min_samples_leaf=25, random_state=seed),
            oversample=False),
        "KNN": models.make_pipeline(
            KNeighborsClassifier(n_neighbors=50, weights="distance", n_jobs=-1),
            oversample=False, undersample_ratio=0.05),
    }
    cv_noos, _ = models.cross_validate(X_dev, y_dev, models=no_os, n_splits=n_splits,
                                       seed=seed, verbose=False)
    names = ["Logistic Regression", "KNN", "Decision Tree"]
    configs = {"Full pipeline": cv, "Raw row features only": cv_base, "No oversampling": cv_noos}
    abl = {
        metric: pd.DataFrame({c: [res[n][key] for n in names] for c, res in configs.items()},
                             index=names)
        for metric, key in [("ROC AUC", "roc_auc_mean"), ("PR AUC", "pr_auc_mean")]
    }
    plots.ablation(abl, figs / "feature_ablation.png")
    plt.close("all")
    report["ablation"] = {
        "raw_features_only": {n: {"roc_auc": cv_base[n]["roc_auc_mean"],
                                  "pr_auc": cv_base[n]["pr_auc_mean"]} for n in names},
        "raw_features_only_average_roc_auc": cv_base["average_roc_auc"],
        "no_oversampling": {n: {"roc_auc": cv_noos[n]["roc_auc_mean"],
                                "pr_auc": cv_noos[n]["pr_auc_mean"]} for n in names},
    }

    # 4. Threshold tuning on out-of-fold probabilities -----------------------------
    print("[4/7] Precision-recall threshold tuning...")
    best = max(names, key=lambda n: cv[n]["pr_auc_mean"])
    thr_f1 = evaluation.tune_threshold(y_dev, oof[best], "f1")
    thr_r80 = evaluation.tune_threshold(y_dev, oof[best], "recall_floor", min_recall=0.80)
    plots.threshold_tradeoff(y_dev, oof[best], thr_f1, best, figs / "threshold_tuning.png")
    plt.close("all")
    report["threshold"] = {
        "model": best,
        "oof": {
            "default_0.5": evaluation.threshold_metrics(y_dev, oof[best], 0.5),
            "max_f1": evaluation.threshold_metrics(y_dev, oof[best], thr_f1),
            "recall_at_least_80": evaluation.threshold_metrics(y_dev, oof[best], thr_r80),
        },
    }
    print(f"      {best}: F1-optimal threshold = {thr_f1:.3f}")

    # 5. Refit on development, score untouched hold-out ----------------------------
    print("[5/7] Refit on development period, evaluate on hold-out period...")
    fitted = models.fit_all(X_dev, y_dev)
    hold_prob = {n: m.predict_proba(X_hold)[:, 1] for n, m in fitted.items()}
    report["holdout"] = {n: evaluation.score_summary(y_hold, p) for n, p in hold_prob.items()}
    report["holdout"]["average_roc_auc"] = float(np.mean(
        [report["holdout"][n]["roc_auc"] for n in names]))
    report["threshold"]["holdout"] = {
        "default_0.5": evaluation.threshold_metrics(y_hold, hold_prob[best], 0.5),
        "max_f1": evaluation.threshold_metrics(y_hold, hold_prob[best], thr_f1),
        "recall_at_least_80": evaluation.threshold_metrics(y_hold, hold_prob[best], thr_r80),
    }

    # 6. SHAP -----------------------------------------------------------------------
    print("[6/7] SHAP explanations (Decision Tree: TreeExplainer, LR: LinearExplainer)...")
    rng = np.random.default_rng(seed)
    idx = np.concatenate([np.where(y_hold == 1)[0],
                          rng.choice(np.where(y_hold == 0)[0], 3000, replace=False)])
    report["shap"] = {}
    for name, fname in [("Decision Tree", "shap_decision_tree.png"),
                        ("Logistic Regression", "shap_logistic_regression.png")]:
        ex = explain.shap_values(fitted[name], X_dev, X_hold[idx], config.FEATURES, seed)
        imp = explain.importance_table(ex)
        report["shap"][name] = imp.head(10).to_dict(orient="records")
        plt.figure()
        shap.plots.beeswarm(ex, max_display=15, show=False)
        plt.title(f"SHAP values - {name} (hold-out sample)", fontsize=11, fontweight="bold")
        plt.savefig(figs / fname, bbox_inches="tight", dpi=150)
        plt.close("all")

    # 7. Anomaly detection ------------------------------------------------------------
    print("[7/7] Isolation Forest & LOF (unsupervised)...")
    num_idx = [config.FEATURES.index(f) for f in config.NUMERIC_FEATURES]
    Xa_dev, Xa_hold = X_dev[:, num_idx], X_hold[:, num_idx]
    s_if = anomaly.anomaly_scores(*anomaly.fit_isolation_forest(Xa_dev, seed), Xa_hold)
    s_lof = anomaly.anomaly_scores(*anomaly.fit_lof(Xa_dev, seed), Xa_hold)
    k = int(y_hold.sum())
    report["anomaly"] = {}
    for name, s in [("Isolation Forest", s_if), ("Local Outlier Factor", s_lof)]:
        report["anomaly"][name] = {
            **evaluation.score_summary(y_hold, s),
            "precision_at_k": evaluation.precision_at_k(y_hold, s, k),
            "k": k,
        }
    report["anomaly"][f"{best} (supervised, for reference)"] = {
        **evaluation.score_summary(y_hold, hold_prob[best]),
        "precision_at_k": evaluation.precision_at_k(y_hold, hold_prob[best], k), "k": k,
    }
    plots.holdout_pr(y_hold, {**{n: hold_prob[n] for n in names},
                              "Isolation Forest": s_if, "LOF": s_lof},
                     figs / "holdout_pr.png")
    plots.anomaly_score_dist(y_hold, {"Isolation Forest": s_if, "LOF": s_lof},
                             figs / "anomaly_scores.png")
    plt.close("all")

    report["runtime_seconds"] = round(time.time() - t_start, 1)
    report = _r(report)
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "RESULTS.md").write_text(results_markdown(report), encoding="utf-8")
    print(f"Done in {report['runtime_seconds']}s -> {out}/metrics.json, {out}/RESULTS.md")
    return report


def results_markdown(r: dict) -> str:
    names = ["Logistic Regression", "KNN", "Decision Tree"]
    L = ["# Results", "", f"Generated by `python -m fraud_detection.pipeline` on `{r['data']}`.", ""]
    e, s = r["eda"], r["split"]
    L += [f"- {e['transactions']:,} transactions, {e['fraud']:,} fraud ({e['fraud_rate']:.2%}), "
          f"{e['cards']} cards, {e['merchants']} merchants",
          f"- Development (CV): {s['development']['rows']:,} rows / {s['development']['fraud']} fraud, "
          f"{s['development']['from'][:10]} to {s['development']['to'][:10]}",
          f"- Hold-out (later in time): {s['holdout']['rows']:,} rows / {s['holdout']['fraud']} fraud, "
          f"{s['holdout']['from'][:10]} to {s['holdout']['to'][:10]}", ""]
    L += ["## Supervised models", "",
          "| Model | CV ROC AUC | CV PR AUC | Hold-out ROC AUC | Hold-out PR AUC |",
          "|---|---|---|---|---|"]
    for n in names:
        c, h = r["cv"][n], r["holdout"][n]
        L.append(f"| {n} | {c['roc_auc_mean']:.4f} ± {c['roc_auc_std']:.4f} | {c['pr_auc_mean']:.4f} "
                 f"| {h['roc_auc']:.4f} | {h['pr_auc']:.4f} |")
    L.append(f"| **Average** | **{r['cv']['average_roc_auc']:.4f}** | | **{r['holdout']['average_roc_auc']:.4f}** | |")
    L += ["", "## Ablations (CV, development period)", "",
          "| Model | Full pipeline ROC / PR AUC | Raw row features only | No oversampling |",
          "|---|---|---|---|"]
    for n in names:
        c, b, o = r["cv"][n], r["ablation"]["raw_features_only"][n], r["ablation"]["no_oversampling"][n]
        L.append(f"| {n} | {c['roc_auc_mean']:.4f} / {c['pr_auc_mean']:.4f} | {b['roc_auc']:.4f} / {b['pr_auc']:.4f} "
                 f"| {o['roc_auc']:.4f} / {o['pr_auc']:.4f} |")
    L += ["", "## Decision threshold (" + r["threshold"]["model"] + ")", "",
          "| Threshold rule | Threshold | Precision | Recall | F1 | Alerts |", "|---|---|---|---|---|---|"]
    for split in ["oof", "holdout"]:
        for k, label in [("default_0.5", "default 0.50"), ("max_f1", "max F1"),
                         ("recall_at_least_80", "recall ≥ 80%")]:
            m = r["threshold"][split][k]
            L.append(f"| {split}: {label} | {m['threshold']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} "
                     f"| {m['f1']:.3f} | {m['alerts']:,} |")
    L += ["", "Thresholds are chosen on out-of-fold development predictions, then applied unchanged to the hold-out.",
          "", "## Anomaly detection (hold-out, unsupervised)", "",
          "| Method | ROC AUC | PR AUC | Precision@k |", "|---|---|---|---|"]
    for n, m in r["anomaly"].items():
        L.append(f"| {n} | {m['roc_auc']:.4f} | {m['pr_auc']:.4f} | {m['precision_at_k']:.3f} (k={m['k']}) |")
    L += ["", "## Top SHAP features (Decision Tree)", ""]
    for i, f in enumerate(r["shap"]["Decision Tree"][:8], 1):
        L.append(f"{i}. `{f['feature']}` (mean |SHAP| {f['mean_abs_shap']:.4f})")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=config.DEFAULT_DATA)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--sample", type=float, default=None, help="fraction of rows, for a quick run")
    ap.add_argument("--out", type=Path, default=config.REPORTS)
    a = ap.parse_args()
    run(a.data, a.folds, a.sample, a.out)


if __name__ == "__main__":
    main()
