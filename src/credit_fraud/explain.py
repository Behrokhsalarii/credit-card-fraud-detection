"""Explainability with model-type dispatch (rule 10).

The original project crashed here: it forced ``TreeExplainer`` on
whichever model won — fine for a forest, fatal for Logistic
Regression.  Dispatch is by estimator type:

* tree ensembles (RF / XGBoost / LightGBM) -> ``TreeExplainer``
* linear models -> ``LinearExplainer``
* everything -> permutation importance as a model-agnostic cross-check

Binary-output shapes differ across shap versions/models; the
positive-class values are extracted explicitly and unit-tested for
both a linear and a tree branch.

Sample design: fraud behaviour is explained with frauds — all
available frauds up to a cap, matched legitimate rows, and predicted
positives.  A random 2,000-row sample (expected frauds ≈ 3.5) must
never be the design again.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TREE_TYPES = ("RandomForestClassifier", "HistGradientBoostingClassifier",
              "XGBClassifier", "LGBMClassifier")


def estimator_kind(estimator) -> str:
    name = type(estimator).__name__
    if name in TREE_TYPES:
        return "tree"
    return "linear_or_other"


def _positive_class_values(values) -> np.ndarray:
    """Extract positive-class SHAP values from supported output shapes."""
    v = np.asarray(values, dtype=np.float64)
    if v.ndim == 3 and v.shape[-1] == 2:          # (n, f, 2)
        return v[:, :, 1]
    if v.ndim == 2 and v.shape[1] == 2 and v.min() < 0:  # (n, 2) margins
        return v[:, 1]
    if v.ndim == 2:
        return v
    if v.ndim == 3 and v.shape[1] == 2:
        return v[:, 1, :]
    if v.ndim == 1:
        return v.reshape(1, -1)
    raise ValueError(f"unsupported SHAP output shape {v.shape}")


def shap_values_for(model, X: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Return (positive-class SHAP matrix, explainer_name)."""
    import shap

    est = model
    # unwrap calibrators / pipelines to the fitted estimator
    if hasattr(est, "calibrated_classifiers_"):
        est = est.calibrated_classifiers_[0].estimator
    if hasattr(est, "steps"):
        est = est.steps[-1][1]
    kind = estimator_kind(est)
    Xv = X.to_numpy(dtype=np.float64) if hasattr(X, "to_numpy") else np.asarray(X, dtype=np.float64)
    if kind == "tree":
        explainer = shap.TreeExplainer(est)
    else:
        explainer = shap.LinearExplainer(est, Xv)
    vals = explainer.shap_values(Xv)
    arr = _positive_class_values(vals)
    if arr.shape[0] != Xv.shape[0] or arr.shape[1] != Xv.shape[1]:
        # last resort: shap.Explainer generic API
        explainer2 = shap.Explainer(est, Xv)
        out = explainer2(Xv)
        arr = _positive_class_values(out.values)
    return arr, type(explainer).__name__


def build_explanation_sample(
    X: pd.DataFrame, y: np.ndarray, probs: np.ndarray,
    threshold: float, max_frauds: int = 400, n_legit: int = 1000, seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Fraud-enriched sample: all frauds to cap + matched legit + predicted positives."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    probs = np.asarray(probs, dtype=np.float64)
    fraud_idx = np.where(y == 1)[0]
    if len(fraud_idx) > max_frauds:
        fraud_idx = rng.choice(fraud_idx, max_frauds, replace=False)
    predicted_pos = np.where(probs >= threshold)[0]
    legit_idx = np.where(y == 0)[0]
    n_legit_use = min(n_legit, len(legit_idx))
    legit_idx = rng.choice(legit_idx, n_legit_use, replace=False)
    idx = np.unique(np.concatenate([fraud_idx, legit_idx, predicted_pos]))
    info = {
        "n_rows": int(len(idx)),
        "n_frauds": int(y[idx].sum()),
        "frauds_available": int((y == 1).sum()),
        "n_predicted_positive": int(len(predicted_pos)),
        "design": "all frauds up to cap + sampled legitimate + all predicted positives",
    }
    return X.iloc[idx].reset_index(drop=True), info


def global_importance(shap_matrix: np.ndarray, feature_names: list[str]) -> pd.DataFrame:
    imp = np.abs(np.asarray(shap_matrix)).mean(axis=0)
    order = np.argsort(imp)[::-1]
    return pd.DataFrame({
        "feature": [feature_names[i] for i in order],
        "mean_abs_shap": [float(imp[i]) for i in order],
    })


def permutation_importance_table(model, X: pd.DataFrame, y: np.ndarray, n_repeats: int = 5, seed: int = 42) -> pd.DataFrame:
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import average_precision_score

    r = permutation_importance(
        model, X, y, n_repeats=n_repeats, random_state=seed,
        scoring=lambda est, Xx, yy: average_precision_score(yy, est.predict_proba(Xx)[:, 1]),
    )
    order = np.argsort(r.importances_mean)[::-1]
    return pd.DataFrame({
        "feature": [X.columns[i] for i in order],
        "ap_drop_mean": [float(r.importances_mean[i]) for i in order],
        "ap_drop_std": [float(r.importances_std[i]) for i in order],
    })
