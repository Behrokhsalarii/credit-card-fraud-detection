"""Equal, logged tuning budget per model family (rule 6).

``fit_pipeline`` is the single fitting path used by tuning, CV and the
final refit, so behaviour cannot drift between phases:

* prep (scaling) is fitted on the training fold only;
* resampling (if any) sees transformed training rows only;
* GBDT early stopping uses an inner validation carve-out of the
  training fold — never the outer validation fold, never the test set;
* for the final refit, ``refit_full=True`` retrains on 100% of trainval
  with the early-stopped round count (recorded in metadata).

Tuning uses ``ParameterSampler`` draws scored by mean AP over
``tune_folds`` folds; every trial is returned for the reports table.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split

from .pipelines import make_pipeline


def _ap(y, p) -> float:
    from sklearn.metrics import average_precision_score

    return float(average_precision_score(y, p)) if len(np.unique(y)) > 1 else float("nan")


def fit_pipeline(pipe, Xtr, ytr, seed: int, early_stopping_rounds: int | None = 100,
                 refit_full: bool = False) -> dict:
    """Fit an imblearn pipeline; returns info incl. best_iteration if any."""
    ytr = np.asarray(ytr)
    est = pipe.steps[-1][1]
    name = type(est).__name__
    is_gbdt = name in ("XGBClassifier", "LGBMClassifier")
    prep = pipe.steps[0][1]
    Xtr_t = prep.fit_transform(Xtr, ytr)
    resampler = pipe.steps[1][1] if len(pipe.steps) == 3 else None
    info: dict = {"best_iteration": None}

    def _fit_est(X_fit, y_fit, X_eval=None, y_eval=None, n_est_override=None):
        if n_est_override is not None:
            est.set_params(n_estimators=int(n_est_override))
        if name == "XGBClassifier":
            if X_eval is not None:
                est.set_params(early_stopping_rounds=early_stopping_rounds)
                est.fit(X_fit, y_fit, eval_set=[(X_eval, y_eval)], verbose=False)
            else:
                est.set_params(early_stopping_rounds=None)
                est.fit(X_fit, y_fit, verbose=False)
            info["best_iteration"] = getattr(est, "best_iteration", None)
        elif name == "LGBMClassifier":
            if X_eval is not None:
                import lightgbm as lgb

                est.fit(X_fit, y_fit, eval_X=X_eval, eval_y=y_eval,
                        callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)])
            else:
                est.fit(X_fit, y_fit)
            info["best_iteration"] = getattr(est, "best_iteration_", None)
        else:
            est.fit(X_fit, y_fit)
        return est

    if is_gbdt and early_stopping_rounds:
        idx_in, idx_es = train_test_split(
            np.arange(len(Xtr)), test_size=0.15, random_state=seed, stratify=ytr)
        X_in_t, y_in = Xtr_t[idx_in], ytr[idx_in]
        X_es_t, y_es = Xtr_t[idx_es], ytr[idx_es]
        if resampler is not None:
            X_in_t, y_in = resampler.fit_resample(X_in_t, y_in)
        _fit_est(X_in_t, y_in, X_es_t, y_es)
        bi = info["best_iteration"]
        if refit_full and bi:
            # retrain on 100% of the fold with the early-stopped round count
            from sklearn.base import clone

            pipe2 = make_pipeline_from(pipe, clone(est))
            prep2 = pipe2.steps[0][1]
            X_full_t = prep2.fit_transform(Xtr, ytr)
            y_full = ytr
            if len(pipe2.steps) == 3:
                X_full_t, y_full = pipe2.steps[1][1].fit_resample(X_full_t, y_full)
            est2 = pipe2.steps[-1][1]
            est2.set_params(n_estimators=int(bi) + 1 if name == "XGBClassifier" else int(bi))
            if name == "XGBClassifier":
                est2.set_params(early_stopping_rounds=None)
            est2.fit(X_full_t, y_full, verbose=False) if name == "XGBClassifier" else est2.fit(X_full_t, y_full)
            return {"pipeline": pipe2, "best_iteration": int(bi), "refit_full": True}
        return {"pipeline": pipe, "best_iteration": (int(bi) if bi is not None else None), "refit_full": False}

    # non-GBDT or no early stopping: plain fit through the imblearn pipeline
    # (prep already fitted above; refit via pipeline for consistent state)
    pipe.fit(Xtr, ytr)
    return {"pipeline": pipe, "best_iteration": None, "refit_full": False}


def make_pipeline_from(template_pipe, estimator):
    """Rebuild an imblearn pipeline with `estimator` as the final step."""
    from imblearn.pipeline import Pipeline as ImbPipeline
    from sklearn.base import clone

    steps = []
    for name, step in template_pipe.steps:
        if name == "model":
            steps.append((name, estimator))
        else:
            steps.append((name, clone(step)))
    return ImbPipeline(steps)


def tune_family(family: str, X, y, space: dict, n_trials: int, cv_folds: int,
                seed: int, base_params: dict) -> dict:
    """Randomized search for one family (strategy 'none'); returns best + trials."""
    keys = [k for k in (space or {}) if space[k]]
    if not keys or n_trials <= 0:
        return {"best_params": dict(base_params), "best_score_ap": float("nan"),
                "trials": [], "n_trials": 0, "wall_time_s": 0.0}
    sampler = ParameterSampler({k: space[k] for k in keys}, n_iter=n_trials, random_state=seed)
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    y_arr = np.asarray(y)
    trials: list[dict] = []
    best = {"score": -np.inf, "params": dict(base_params)}
    t_all = time.time()
    for i, cand in enumerate(sampler):
        params = {**base_params, **{k: v for k, v in cand.items()}}
        ap_folds, t0 = [], time.time()
        for fold, (tr_idx, va_idx) in enumerate(cv.split(X, y_arr)):
            pipe = make_pipeline(family, "none", params, seed=seed + fold)
            out = fit_pipeline(pipe, X.iloc[tr_idx], y_arr[tr_idx], seed + fold)
            p = out["pipeline"].predict_proba(X.iloc[va_idx])[:, 1]
            ap_folds.append(_ap(y_arr[va_idx], p))
        score = float(np.nanmean(ap_folds))
        row = {"trial": i, "mean_ap": score, "std_ap": float(np.nanstd(ap_folds)),
               "wall_time_s": float(time.time() - t0)}
        row.update({f"param__{k}": v for k, v in cand.items()})
        trials.append(row)
        if score > best["score"]:
            best = {"score": score, "params": params}
    return {"best_params": best["params"], "best_score_ap": float(best["score"]),
            "trials": trials, "n_trials": len(trials), "wall_time_s": float(time.time() - t_all)}
