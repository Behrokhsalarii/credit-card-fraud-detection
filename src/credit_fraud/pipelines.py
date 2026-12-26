"""Leakage-proof pipelines: preprocessing + optional resampling + model.

One builder per model family.  The preprocessor is a
``ColumnTransformer`` fitted only on training folds (it lives *inside*
the imblearn ``Pipeline``, so cross-validation refits it per fold and
resampling likewise sees training rows only).  Separate transformers
per column group make the classic "one scaler refit on a second
variable" bug impossible by construction.

Strategies (the imbalance experiment, rule 5): ``none``,
``weighted`` (class weights / ``scale_pos_weight`` computed from the
fold's own training labels), ``rus`` (RandomUnderSampler), ``smote``.
"""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.pipeline import Pipeline as SkPipeline
from xgboost import XGBClassifier

from .features import FEATURE_COLUMNS, V_FEATURES

FAMILIES = ("logistic", "random_forest", "xgboost", "lightgbm")
STRATEGIES = ("none", "weighted", "rus", "smote")


def _preprocessor(family: str):
    if family == "logistic":
        return ColumnTransformer(
            [
                ("v", StandardScaler(), V_FEATURES),
                ("amt", RobustScaler(), ["AmountLog"]),
                ("hour", "passthrough", ["HourSin", "HourCos"]),
            ]
        )
    # Trees: no scaling needed; passthrough keeps column order explicit.
    return ColumnTransformer([("all", "passthrough", FEATURE_COLUMNS)])


def _resampler(strategy: str, seed: int, n_minority: int | None = None):
    if strategy == "rus":
        return RandomUnderSampler(sampling_strategy="auto", random_state=seed)
    if strategy == "smote":
        k = 5 if n_minority is None else max(1, min(5, n_minority - 1))
        return SMOTE(sampling_strategy="auto", k_neighbors=k, random_state=seed)
    return None


def _estimator(family: str, strategy: str, params: dict, seed: int, y_fit=None):
    weighted = strategy == "weighted"
    p = dict(params)
    p.pop("random_state", None)  # seed is owned by the pipeline builder (rule 2)
    if family == "logistic":
        p.setdefault("max_iter", 1000)
        return LogisticRegression(class_weight="balanced" if weighted else None, random_state=seed, **p)
    if family == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            class_weight="balanced_subsample" if weighted else None,
            n_jobs=2,
            random_state=seed,
            **p,
        )
    if family == "xgboost":
        spw = 1.0
        if weighted and y_fit is not None:
            y_arr = np.asarray(y_fit)
            spw = float((y_arr == 0).sum() / max(int((y_arr == 1).sum()), 1))
        return XGBClassifier(
            scale_pos_weight=spw,
            eval_metric="logloss",
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
            **params,
        )
    if family == "lightgbm":
        return LGBMClassifier(
            class_weight="balanced" if weighted else None,
            n_jobs=2,
            random_state=seed,
            verbosity=-1,
            **params,
        )
    raise ValueError(f"unknown family {family!r}; expected one of {FAMILIES}")


def make_pipeline(family: str, strategy: str, params: dict, seed: int = 42, y_fit=None):
    """Build (unfitted) imblearn Pipeline for one fold-level fit."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}")
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
    n_minority = None
    if y_fit is not None:
        y_arr = np.asarray(y_fit)
        n_minority = int(min((y_arr == 0).sum(), (y_arr == 1).sum()))
    steps: list[tuple[str, object]] = [("prep", _preprocessor(family))]
    resampler = _resampler(strategy, seed, n_minority)
    if resampler is not None:
        steps.append(("resample", resampler))
    steps.append(("model", _estimator(family, strategy, dict(params), seed, y_fit)))
    return ImbPipeline(steps)


def sklearn_pipeline_view(pipeline) -> SkPipeline:
    """A plain sklearn Pipeline view for estimators without a resampler."""
    return pipeline  # imblearn Pipeline subclasses sklearn semantics for predict


def final_estimator(pipeline):
    return pipeline.steps[-1][1]
