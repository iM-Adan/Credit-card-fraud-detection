# Credit Card Fraud Detection

End-to-end fraud detection on **555,719 card transactions** (0.39% fraud). It covers EDA, **SQL window-function features** for card velocity and merchant risk, **minority oversampling** inside **stratified k-fold CV**, **logistic regression / KNN / decision trees**, **precision-recall threshold tuning**, **SHAP explainability**, and **Isolation Forest / Local Outlier Factor** anomaly detection.

| | |
|---|---|
| Average CV ROC AUC (LR, KNN, DT) | **0.974** (hold-out: 0.973) |
| Best CV PR AUC | **0.811** (decision tree) |
| Threshold tuning on hold-out (DT) | F1 **0.55 → 0.65**, precision 0.40 → 0.61, 46% fewer alerts |
| Isolation Forest, no labels | ROC AUC **0.907**, top 1% of scores contains 45% of fraud |

All numbers come from `reports/metrics.json`, written by the pipeline. Nothing is hard-coded.

![EDA overview](reports/figures/eda_overview.png)

---

## Dataset

[Credit Card Transactions Fraud Detection](https://www.kaggle.com/datasets/kartik2112/fraud-detection) (Kaggle, `kartik2112`), simulated with the Sparkov generator. Each row has a card number, timestamp, merchant, category, amount, customer demographics and home and merchant coordinates. This is what makes per-card velocity and per-merchant features possible. The anonymized PCA dataset (`mlg-ulb/creditcardfraud`) can't support them.

The results below use `fraudTest.csv` (21 Jun – 31 Dec 2020). The code also runs unchanged on `fraudTrain.csv` or on both files concatenated.

```bash
bash scripts/download_data.sh      # needs a Kaggle API token, or download manually into data/raw/
```

## How it works

```mermaid
flowchart LR
    A[fraudTest.csv] --> B[(DuckDB)]
    B -->|sql/feature_engineering.sql<br/>window functions| C[Velocity + merchant features]
    C --> D{Time split}
    D -->|first 70%| E[5-fold stratified CV<br/>scale → SMOTE in-fold → LR / KNN / DT]
    E --> F[Out-of-fold probs → PR threshold tuning]
    E --> G[SHAP: Tree & Linear explainers]
    D -->|last 30%| H[Hold-out evaluation]
    C --> I[Isolation Forest / LOF<br/>fit without labels]
    I --> H
    F --> H
```

### 1. SQL window-function features ([`sql/feature_engineering.sql`](sql/feature_engineering.sql))

| Group | Features | Window |
|---|---|---|
| Card velocity | `card_tx_1h`, `card_tx_24h`, `card_tx_7d`, `card_amt_24h`, `card_cat_tx_24h` | `RANGE BETWEEN INTERVAL … PRECEDING AND CURRENT ROW` per card |
| Recency | `secs_since_last_tx` | `LAG(ts) OVER (PARTITION BY card)` |
| Card baseline | `amt_to_card_avg`, `amt_zscore_card` | `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` |
| Merchant / category | `amt_to_merchant_avg`, `amt_to_category_avg` | past-only running averages |
| Merchant risk | `merchant_fraud_rate` (Bayesian-smoothed) | labels ≥ 7 days old only: `RANGE … AND INTERVAL 7 DAY PRECEDING` |
| Row-level | haversine `distance_km`, `age`, `hour`, `is_night`, category one-hots | – |

**No leakage, by construction and by test.** Every window ends at the current row or before it. Merchant fraud labels are delayed by 7 days, like real chargebacks. `tests/test_features.py::test_no_future_leakage` checks that appending future transactions never changes the features of earlier rows. Cumulative counts (`card_n_prior`, `merchant_tx_prior`) are computed but left out of the models, because they track calendar time and drift between periods.

### 2. Validation design
- **Time-based hold-out.** The last 30% of the timeline (20 Nov – 31 Dec, 369 frauds) is never seen during development.
- **Stratified 5-fold CV** on the first 70% (1,776 frauds). Each fold keeps the 0.46% fraud rate.
- **Oversampling inside the fold.** Each model is an `imblearn` pipeline: `StandardScaler → SMOTE(1:10) → model`. KNN also gets a random undersample of the legit class to 1:20 first, to keep prediction tractable. Samplers run only on training folds.

### 3. Results

| Model | CV ROC AUC | CV PR AUC | Hold-out ROC AUC | Hold-out PR AUC |
|---|---|---|---|---|
| Logistic Regression | 0.970 ± 0.005 | 0.504 | 0.954 | 0.368 |
| KNN (k=50, distance-weighted) | **0.986 ± 0.005** | 0.653 | **0.990** | 0.593 |
| Decision Tree (depth 10) | 0.966 ± 0.009 | **0.811** | 0.974 | **0.636** |
| **Average** | **0.974** | | **0.973** | |

![CV curves](reports/figures/cv_roc_pr.png)

**Ablations.** These show what each component is worth (CV ROC AUC / PR AUC):

| Model | Full pipeline | Raw row features only | No oversampling |
|---|---|---|---|
| Logistic Regression | 0.970 / 0.504 | 0.916 / 0.313 | 0.965 / 0.675 |
| KNN | 0.986 / 0.653 | 0.962 / 0.512 | 0.984 / 0.615 |
| Decision Tree | 0.966 / 0.811 | 0.972 / 0.782 | 0.939 / 0.822 |

- The **SQL features** add about 5 ROC AUC points and 19 PR AUC points for logistic regression, and about 2 and 14 points for KNN. The tree can rebuild part of the signal from amount × hour × category splits, so its gain shows up only in PR AUC.
- **SMOTE** raises ROC AUC (most for the tree: 0.939 → 0.966) but can lower PR AUC. Synthetic frauds push the decision boundary toward the legit class, which adds false positives at the top of the ranking. A moderate 1:10 ratio is the compromise, and threshold tuning (below) recovers the precision.

![Ablation](reports/figures/feature_ablation.png)

### 4. Precision-recall threshold tuning

Models trained on oversampled data give inflated fraud probabilities, so the 0.5 default fires too often. The threshold is picked on **out-of-fold** predictions (max F1) and then applied unchanged to the hold-out period:

| Decision Tree, hold-out | Threshold | Precision | Recall | F1 | Alerts |
|---|---|---|---|---|---|
| Default | 0.50 | 0.401 | 0.862 | 0.547 | 794 |
| Tuned (max F1 on OOF) | 0.94 | **0.607** | 0.710 | **0.654** | **432** |

A `recall_floor` strategy (highest precision at ≥ X% recall) is also available, for teams that must catch a fixed share of fraud.

![Threshold tuning](reports/figures/threshold_tuning.png)

### 5. SHAP explainability

`TreeExplainer` (decision tree) and `LinearExplainer` (logistic regression), run on a hold-out sample. Both models rank the card's **rolling 24h spend** first. The tree then relies on the amount and night-time activity, while logistic regression relies on the other velocity counts. Notebook 04 also shows a per-alert waterfall explanation.

![SHAP](reports/figures/shap_decision_tree.png)

### 6. Anomaly detection (no labels)

| Hold-out | ROC AUC | PR AUC | Precision@369 |
|---|---|---|---|
| Isolation Forest | **0.907** | 0.072 | 0.144 (≈65× random) |
| Local Outlier Factor (novelty mode) | 0.658 | 0.008 | 0.033 |
| Decision Tree (supervised, reference) | 0.974 | 0.636 | 0.648 |

Isolation Forest catches globally extreme behavior (large amounts, 24h spending bursts) without any labels. That makes it useful for cold start or as an extra feature. LOF struggles because the fraud here is globally extreme rather than locally sparse.

![Hold-out PR](reports/figures/holdout_pr.png)

---

## Repository layout

```
├── sql/feature_engineering.sql      # all window-function features (DuckDB SQL)
├── src/fraud_detection/
│   ├── config.py                    # paths, feature lists, constants
│   ├── features.py                  # runs the SQL, Python transforms, time split
│   ├── models.py                    # imblearn pipelines (SMOTE in-fold), stratified k-fold CV
│   ├── evaluation.py                # metrics, PR threshold tuning, precision@k
│   ├── explain.py                   # SHAP Tree/Linear explainers
│   ├── anomaly.py                   # Isolation Forest, LOF
│   ├── plots.py                     # figures
│   └── pipeline.py                  # end-to-end CLI -> reports/
├── notebooks/                       # executed notebooks, outputs included
│   ├── 01_eda.ipynb
│   ├── 02_sql_feature_engineering.ipynb
│   ├── 03_model_training_cv.ipynb
│   ├── 04_threshold_tuning_and_shap.ipynb
│   └── 05_anomaly_detection.ipynb
├── reports/                         # metrics.json, RESULTS.md, figures/
├── tests/                           # leakage & window-feature tests, model smoke tests
└── scripts/download_data.sh
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

bash scripts/download_data.sh                          # or put fraudTest.csv in data/raw/
python -m fraud_detection.pipeline                     # ~3-4 min on a laptop -> reports/
pytest                                                 # 10 tests, no dataset needed
```

Options: `--data path/to/fraudTrain.csv`, `--folds 10`, `--sample 0.2` (quick run).

## Limitations
- The data is simulated (Sparkov), so fraud patterns are cleaner than real-world fraud, and absolute scores are optimistic.
- The hold-out covers the holiday season. Recall drops from 0.81 (OOF) to 0.71 at the same threshold, a reminder that thresholds need re-tuning as fraud drifts.
- KNN ranks best, but it is slow to serve and has no exact SHAP explainer. The decision tree is the practical choice when alerts must be explained.
