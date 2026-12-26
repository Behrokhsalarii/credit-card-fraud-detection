"""Recalibration (rule 9), cross-fitted honestly.

Whatever imbalance strategy wins, its probabilities are wrong until
recalibrated — a model trained on a 50%-resampled matrix outputs
~0.5-mean probabilities on a 0.17%-prevalence population.

Method selection (sigmoid/Platt vs isotonic) is done by cross-fitting
both calibrators on the *out-of-fold* scores from selection CV: each
calibrator is fitted on 4/5 of the OOF scores and scored on the held
fifth, so the comparison never sees its own fitting labels.

The shipped artefact is ``CalibratedClassifierCV(pipeline, cv=5)``
fitted on trainval — internally it refits the base pipeline per fold
and calibrates on held-out folds, so calibration is cross-fitted by
construction.  The before/after report uses the cross-fitted OOF
calibrated probabilities from method selection.
"""

from __future__ import annotations

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedKFold

from .evaluate import ece, prob_metrics


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def _fit_platt(p: np.ndarray, y: np.ndarray) -> LogisticRegression:
    lr = LogisticRegression(solver="lbfgs", max_iter=200)
    lr.fit(_logit(p).reshape(-1, 1), y)
    return lr


def _apply_platt(lr: LogisticRegression, p: np.ndarray) -> np.ndarray:
    return lr.predict_proba(_logit(p).reshape(-1, 1))[:, 1]


def crossfit_calibrated_oof(y, p_oof, seed: int = 42, n_splits: int = 5) -> dict:
    """Cross-fitted Platt and isotonic calibrations of OOF scores.

    Returns per-method held-out calibrated probabilities plus the
    chosen method (lowest Brier + ECE).
    """
    y = np.asarray(y)
    p = np.asarray(p_oof, dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = {"sigmoid": np.full(len(y), np.nan), "isotonic": np.full(len(y), np.nan)}
    for tr_idx, va_idx in skf.split(p.reshape(-1, 1), y):
        lr = _fit_platt(p[tr_idx], y[tr_idx])
        out["sigmoid"][va_idx] = _apply_platt(lr, p[va_idx])
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        iso.fit(p[tr_idx], y[tr_idx])
        out["isotonic"][va_idx] = iso.predict(p[va_idx])

    def score(pr):
        return float(brier_score_loss(y, pr) + ece(y, pr))

    chosen = min(out, key=lambda m: score(out[m]))
    return {
        "chosen": chosen,
        "scores": {m: score(out[m]) for m in out},
        "probs": out,
        "before": prob_metrics(y, p),
        "after": prob_metrics(y, out[chosen]),
        "note": "probabilities from a resampled model are not fraud probabilities until recalibrated",
    }


def fit_shipped_calibrated(pipeline, X, y, method: str, cv: int = 5):
    """Shipped artefact: cross-fitted calibrated pipeline."""
    cal = CalibratedClassifierCV(pipeline, method=method, cv=cv)
    cal.fit(X, y)
    return cal
