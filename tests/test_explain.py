"""Explainer dispatch: BOTH branches tested (linear AND tree).

Regression guard for the original crash: shap.TreeExplainer forced on
a LogisticRegression winner raised InvalidModelError.  Dispatch must
route by estimator type and extract positive-class values correctly.
"""

import numpy as np

from credit_fraud.explain import (
    build_explanation_sample,
    estimator_kind,
    global_importance,
    permutation_importance_table,
    shap_values_for,
)
from credit_fraud.features import build_features
from credit_fraud.pipelines import make_pipeline
from credit_fraud.tune import fit_pipeline
from tests.fixtures import small_frame, split_frame


def _fit(fam, params):
    df = small_frame(3000)
    tr, va = split_frame(df)
    Xtr, ytr = build_features(tr), tr["Class"].to_numpy()
    Xva, yva = build_features(va), va["Class"].to_numpy()
    pipe = make_pipeline(fam, "none", params, seed=42)
    out = fit_pipeline(pipe, Xtr, ytr, 42)
    return out["pipeline"], Xva, yva


def test_linear_branch_shap():
    pipe, Xva, yva = _fit("logistic", {"C": 0.1, "max_iter": 200})
    assert estimator_kind(pipe.steps[-1][1]) == "linear_or_other"
    vals, name = shap_values_for(pipe, Xva.head(50))
    assert vals.shape == (50, Xva.shape[1])
    assert np.isfinite(vals).all()


def test_tree_branch_shap():
    pipe, Xva, yva = _fit("random_forest",
                          {"n_estimators": 30, "max_depth": 6, "random_state": 42})
    assert estimator_kind(pipe.steps[-1][1]) == "tree"
    vals, name = shap_values_for(pipe, Xva.head(50))
    assert vals.shape == (50, Xva.shape[1])
    assert np.isfinite(vals).all()


def test_gbdt_branch_shap_lightgbm():
    pipe, Xva, yva = _fit("lightgbm", {"n_estimators": 60, "num_leaves": 15, "verbose": -1})
    vals, name = shap_values_for(pipe, Xva.head(40))
    assert vals.shape == (40, Xva.shape[1])


def test_global_importance_table():
    pipe, Xva, yva = _fit("random_forest",
                          {"n_estimators": 30, "max_depth": 6, "random_state": 42})
    vals, _ = shap_values_for(pipe, Xva.head(80))
    tbl = global_importance(vals, list(Xva.columns))
    assert len(tbl) == Xva.shape[1]
    assert tbl["mean_abs_shap"].is_monotonic_decreasing


def test_permutation_importance_runs_without_feature_importances():
    pipe, Xva, yva = _fit("logistic", {"C": 0.1, "max_iter": 200})
    tbl = permutation_importance_table(pipe, Xva, yva, n_repeats=2)
    assert len(tbl) == Xva.shape[1]
    assert tbl["ap_drop_mean"].notna().all()


def test_explanation_sample_is_fraud_enriched():
    pipe, Xva, yva = _fit("random_forest",
                          {"n_estimators": 30, "max_depth": 6, "random_state": 42})
    probs = pipe.predict_proba(Xva)[:, 1]
    sample, info = build_explanation_sample(Xva, yva, probs, threshold=0.5,
                                            max_frauds=100, n_legit=200)
    assert info["frauds_available"] == int(yva.sum())
    assert info["n_frauds"] == min(int(yva.sum()), 100)
    assert info["n_rows"] == len(sample)
