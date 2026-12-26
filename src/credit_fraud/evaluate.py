"""Metrics, calibration quality, EUR costs and bootstrap uncertainty.

Primary ranking metric: average precision (AP) — the exact
``sklearn.metrics.average_precision_score`` estimator (a weighted mean
of precisions at each threshold), *not* trapezoidal ``auc(recall,
precision)``.  The prevalence baseline on a PR plot is AP = 0.00173.

Business metrics are computed at a locked threshold with an explicit
EUR cost model (see ``threshold.py``): a missed fraud costs its
Amount (times a configurable multiplier) plus a chargeback fee, a
false alarm costs analyst time.  Amount-weighted FN cost is always
reported alongside counts so a missed EUR 5,000 fraud cannot hide
inside a recall number.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    matthews_corrcoef,
    roc_auc_score,
)


def safe_ap(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(average_precision_score(y, p))


def ece(y: np.ndarray, p: np.ndarray, n_bins: int = 15) -> float:
    """Expected calibration error with quantile bins (robust near p~0)."""
    y = np.asarray(y, dtype=np.float64)
    p = np.asarray(p, dtype=np.float64)
    try:
        edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))
    except Exception:
        return float("nan")
    edges = np.unique(edges)
    if len(edges) < 3:
        return float(abs(y.mean() - p.mean()))
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, len(edges) - 2)
    total = 0.0
    for b in range(len(edges) - 1):
        sel = idx == b
        if sel.sum() == 0:
            continue
        total += sel.mean() * abs(y[sel].mean() - p[sel].mean())
    return float(total)


def prob_metrics(y, p) -> dict:
    y = np.asarray(y)
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return {
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p)),
        "ece": ece(y, p),
        "mean_pred_prob": float(p.mean()),
        "prevalence": float(y.mean()),
    }


def expected_cost(y, amounts, pred_binary, fp_cost: float, fn_multiplier: float, fee: float) -> dict:
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=np.float64)
    pred = np.asarray(pred_binary).astype(int)
    fp = (pred == 1) & (y == 0)
    fn = (pred == 0) & (y == 1)
    tp = (pred == 1) & (y == 1)
    tn = (pred == 0) & (y == 0)
    fn_amount = float(amounts[fn].sum())
    cost = float(fp.sum() * fp_cost + fn_amount * fn_multiplier + fn.sum() * fee)
    all_legit_cost = float(amounts[y == 1].sum() * fn_multiplier + (y == 1).sum() * fee)
    return {
        "tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum()), "tn": int(tn.sum()),
        "fn_amount_eur": fn_amount,
        "expected_cost_eur": cost,
        "all_legitimate_cost_eur": all_legit_cost,
        "cost_saved_eur": all_legit_cost - cost,
        "alerts_per_10k": float(pred.mean() * 10_000),
    }


def metrics_at_threshold(y, p, amounts, threshold: float, costs: dict) -> dict:
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    pred = (p >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    spec = tn / (tn + fp) if (tn + fp) else 0.0
    out = {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "specificity": float(spec),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)) if len(np.unique(y)) > 1 else float("nan"),
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 else 0.0,
        "alerts_per_10k": float(pred.mean() * 10_000),
    }
    out.update(expected_cost(y, amounts, pred, costs["false_positive_eur"],
                             costs["fn_amount_multiplier"], costs["chargeback_fee_eur"]))
    return out


def ranking_metrics(y, p) -> dict:
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    out = {"average_precision": safe_ap(y, p)}
    out["prevalence"] = float(y.mean())
    out["roc_auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else float("nan")
    out.update(prob_metrics(y, p))
    return out


def bootstrap_ci(
    y: np.ndarray,
    amounts: np.ndarray,
    probs_a: np.ndarray,
    threshold: float,
    costs: dict,
    n_resamples: int = 1000,
    seed: int = 42,
    probs_b: np.ndarray | None = None,
) -> dict:
    """Percentile bootstrap CIs for AP and thresholded metrics (+ paired AP diff)."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    amounts = np.asarray(amounts, dtype=np.float64)
    probs_a = np.asarray(probs_a, dtype=np.float64)
    n = len(y)
    aps_a, precs, recs, costs_v, diffs = [], [], [], [], []
    for _ in range(n_resamples):
        idx = rng.integers(0, n, n)
        yb, pb = y[idx], probs_a[idx]
        if len(np.unique(yb)) < 2:
            continue
        aps_a.append(safe_ap(yb, pb))
        m = metrics_at_threshold(yb, pb, amounts[idx], threshold, costs)
        precs.append(m["precision"])
        recs.append(m["recall"])
        costs_v.append(m["expected_cost_eur"])
        if probs_b is not None:
            diffs.append(safe_ap(yb, pb) - safe_ap(yb, np.asarray(probs_b, dtype=np.float64)[idx]))

    def ci(vals):
        if not vals:
            return [float("nan"), float("nan")]
        lo, hi = np.percentile(vals, [2.5, 97.5])
        return [float(lo), float(hi)]

    out = {
        "n_resamples": int(n_resamples),
        "average_precision": ci(aps_a),
        "precision_at_threshold": ci(precs),
        "recall_at_threshold": ci(recs),
        "expected_cost_eur": ci(costs_v),
    }
    if diffs:
        out["paired_ap_diff_vs_runner_up"] = ci(diffs)
        out["paired_ap_diff_median"] = float(np.median(diffs))
    return out
