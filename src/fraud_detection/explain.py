"""SHAP explanations for the fitted pipelines."""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap


def _split(pipe):
    return pipe.named_steps["scale"], pipe.named_steps["clf"]


def shap_values(pipe, X_background, X_explain, feature_names, seed: int = 42):
    """Return a shap.Explanation in the model's scaled feature space.

    Decision trees use TreeExplainer (exact); logistic regression uses
    LinearExplainer (exact for log-odds). Displayed feature values are the
    original, unscaled ones so plots stay readable.
    """
    scaler, clf = _split(pipe)
    Xe = scaler.transform(X_explain)
    if hasattr(clf, "tree_"):
        explainer = shap.TreeExplainer(clf)
        sv = explainer(Xe)
        sv = sv[..., 1] if sv.values.ndim == 3 else sv
    elif hasattr(clf, "coef_"):
        rng = np.random.default_rng(seed)
        bg = X_background[rng.choice(len(X_background), min(1000, len(X_background)), replace=False)]
        masker = shap.maskers.Independent(scaler.transform(bg), max_samples=len(bg))
        explainer = shap.LinearExplainer(clf, masker)
        sv = explainer(Xe)
    else:
        raise TypeError(f"No fast SHAP explainer for {type(clf).__name__}")
    return shap.Explanation(values=sv.values, base_values=sv.base_values,
                            data=np.asarray(X_explain), feature_names=list(feature_names))


def importance_table(expl) -> pd.DataFrame:
    return (pd.DataFrame({"feature": expl.feature_names,
                          "mean_abs_shap": np.abs(expl.values).mean(axis=0)})
            .sort_values("mean_abs_shap", ascending=False)
            .reset_index(drop=True))
