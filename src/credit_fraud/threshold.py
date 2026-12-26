"""Threshold = a business decision, not a max-F1 reflex.

The operating threshold minimises expected EUR cost on out-of-fold
(OOF) calibrated probabilities, subject to an alert-capacity
constraint (alerts per 10,000 transactions).  The cost model is an
explicit, labelled ASSUMPTION in config:

* a false positive costs analyst review time plus customer friction
  (``false_positive_eur``);
* a missed fraud costs its Amount times ``fn_amount_multiplier`` plus
  a fixed chargeback fee.

Max-F1 is reported as a reference point only — never relabelled
"business optimal" without the cost model behind it.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve

from .evaluate import metrics_at_threshold


def candidate_thresholds(p: np.ndarray, grid: int = 200) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=np.float64), 0, 1)
    # quantile grid concentrates candidates where the mass is; union with a
    # dense linear grid near 0 keeps low-threshold optima reachable.
    qs = np.quantile(p, np.linspace(0.5, 0.99995, grid))
    lin = np.linspace(0.0001, 0.5, 200)
    return np.unique(np.concatenate([qs, lin, [0.5]]))


def choose_threshold_oof(y, p, amounts, costs: dict, capacity_per_10k: float | None = None) -> dict:
    """Pick the cost-minimising threshold on OOF probabilities.

    Returns the chosen threshold plus the full sensitivity table the
    README publishes.  This function must never receive test labels —
    its provenance is asserted by the leakage tests.
    """
    y = np.asarray(y)
    p = np.asarray(p, dtype=np.float64)
    cap = costs["capacity_alerts_per_10k"] if capacity_per_10k is None else capacity_per_10k
    rows = []
    for t in candidate_thresholds(p):
        m = metrics_at_threshold(y, p, amounts, float(t), costs)
        feasible = m["alerts_per_10k"] <= cap
        rows.append({
            "threshold": float(t),
            "expected_cost_eur": m["expected_cost_eur"],
            "alerts_per_10k": m["alerts_per_10k"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
            "feasible": bool(feasible),
        })
    feas = [r for r in rows if r["feasible"]]
    pool = feas if feas else rows
    best = min(pool, key=lambda r: r["expected_cost_eur"])
    # max-F1 reference (arrays from precision_recall_curve are thresholds+1 long)
    prec, rec, thr = precision_recall_curve(y, p)
    f1s = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    # align: f1s has len(thr)+1; drop the last point (threshold=+inf convention)
    idx = int(np.argmax(f1s[:-1])) if len(f1s) > 1 else 0
    max_f1_thr = float(thr[idx]) if len(thr) else 0.5
    m_f1 = metrics_at_threshold(y, p, amounts, max_f1_thr, costs)
    chosen = metrics_at_threshold(y, p, amounts, best["threshold"], costs)
    out = {
        "threshold": float(best["threshold"]),
        "threshold_source": "oof_validation",
        "capacity_alerts_per_10k": float(cap),
        "capacity_feasible": bool(feas),
        "costs_used": dict(costs),
        "at_chosen_threshold": chosen,
        "max_f1_reference": {
            "threshold": max_f1_thr,
            "metrics": m_f1,
            "note": "reference point only; not the business-optimal threshold",
        },
        "curve": rows,
    }
    # sensitivity: chosen threshold across plausible cost assumptions
    sens = []
    for fp_cost in costs.get("sensitivity_fp_costs", []):
        for mult in costs.get("sensitivity_fn_multipliers", []):
            c2 = dict(costs, false_positive_eur=float(fp_cost), fn_amount_multiplier=float(mult))
            sub = choose_threshold_oof_inner(y, p, amounts, c2, cap)
            sens.append({
                "false_positive_eur": float(fp_cost),
                "fn_amount_multiplier": float(mult),
                "threshold": sub["threshold"],
                "expected_cost_eur": sub["expected_cost_eur"],
                "alerts_per_10k": sub["alerts_per_10k"],
            })
    out["sensitivity"] = sens
    return out


def choose_threshold_oof_inner(y, p, amounts, costs: dict, cap: float) -> dict:
    best = None
    for t in candidate_thresholds(p):
        m = metrics_at_threshold(y, p, amounts, float(t), costs)
        if m["alerts_per_10k"] > cap:
            continue
        if best is None or m["expected_cost_eur"] < best["expected_cost_eur"]:
            best = {"threshold": float(t), **m}
    if best is None:  # capacity infeasible everywhere: fall back to min cost
        for t in candidate_thresholds(p):
            m = metrics_at_threshold(y, p, amounts, float(t), costs)
            if best is None or m["expected_cost_eur"] < best["expected_cost_eur"]:
                best = {"threshold": float(t), **m}
    return best


def threshold_curves(y, p, amounts, costs: dict) -> list[dict]:
    """Cost-vs-threshold and alerts-vs-threshold series for plotting."""
    rows = []
    for t in candidate_thresholds(np.asarray(p)):
        m = metrics_at_threshold(y, p, amounts, float(t), costs)
        rows.append({
            "threshold": float(t),
            "expected_cost_eur": m["expected_cost_eur"],
            "alerts_per_10k": m["alerts_per_10k"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1": m["f1"],
        })
    return rows
