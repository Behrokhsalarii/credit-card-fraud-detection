"""Training harness with a locked test (protocol in README).

Stages (each writes its artefacts, so a stage can be rerun or audited
independently; run them as separate processes to bound peak memory):

    python -m credit_fraud.train --config config/config.yaml --stage tune
    python -m credit_fraud.train --config config/config.yaml --stage cv
    python -m credit_fraud.train --config config/config.yaml --stage final

``--stage all`` runs everything in one process, and ``--fast`` swaps in
the reduced CI budget (same code paths).  The locked test is touched
exactly once, inside ``final``, after the threshold and calibration
method have been frozen from OOF predictions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from .calibrate import crossfit_calibrated_oof, fit_shipped_calibrated
from .config import Config, load_config
from .data import load_creditcard, sha256_file
from .evaluate import bootstrap_ci, metrics_at_threshold, ranking_metrics
from .features import build_features
from .pipelines import FAMILIES, STRATEGIES, make_pipeline
from .threshold import choose_threshold_oof
from .tune import fit_pipeline, tune_family

ROOT = Path(__file__).resolve().parents[2]


def _paths(cfg: Config) -> dict:
    return {
        "data": ROOT / "data/raw/creditcard.csv",
        "reports": ROOT / "reports",
        "models": ROOT / "models",
        "tuned": ROOT / "reports/tuned_params.json",
        "cv_state": ROOT / "reports/cv_state.json",
    }


def _load_split(cfg: Config):
    paths = _paths(cfg)
    df = load_creditcard(paths["data"], check_fingerprint=False)
    X_all = build_features(df)
    y_all = df["Class"].to_numpy()
    amounts_all = df["Amount"].to_numpy(np.float64)
    times_all = df["Time"].to_numpy(np.float64)
    idx_tr, idx_te = train_test_split(
        np.arange(len(df)), test_size=float(cfg.get("test_size", 0.2)),
        random_state=cfg.seed, stratify=y_all)
    return df, X_all, y_all, amounts_all, times_all, idx_tr, idx_te


def _git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                           capture_output=True, text=True, timeout=10)
        return r.stdout.strip() or None
    except Exception:
        return None


# ---------------------------------------------------------------- tune
def stage_tune(cfg: Config) -> dict:
    paths = _paths(cfg)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    _, X_all, y_all, _, _, idx_tr, _ = _load_split(cfg)
    X_tv, y_tv = X_all.iloc[idx_tr], y_all[idx_tr]
    tuned = {}
    if paths["tuned"].exists():
        try:
            tuned = json.loads(paths["tuned"].read_text())
        except Exception:
            tuned = {}
    trial_rows = []
    if (paths["reports"] / "tuning_trials.csv").exists():
        trial_rows = pd.read_csv(paths["reports"] / "tuning_trials.csv").to_dict("records")
    families = cfg.get("models", list(FAMILIES))
    spaces = cfg.get("search_spaces", {})
    defaults = cfg.get("default_params", {})
    for fam in families:
        print(f"[tune] {fam} ...", flush=True)
        res = tune_family(
            fam, X_tv, y_tv, space=spaces.get(fam, {}),
            n_trials=int(cfg.get("tune_trials", 6)), cv_folds=int(cfg.get("tune_folds", 3)),
            seed=cfg.seed, base_params=dict(defaults.get(fam, {})))
        tuned[fam] = {"params": res["best_params"], "best_score_ap": res["best_score_ap"],
                      "n_trials": res["n_trials"], "wall_time_s": res["wall_time_s"]}
        for row in res["trials"]:
            trial_rows.append({"family": fam, **row})
        # persist incrementally so a killed stage never loses finished families
        paths["tuned"].write_text(json.dumps(tuned, indent=2, default=str))
        pd.DataFrame(trial_rows).to_csv(paths["reports"] / "tuning_trials.csv", index=False)
        print(f"[tune] {fam} best AP={res['best_score_ap']:.4f} params={res['best_params']}", flush=True)
    pd.DataFrame(trial_rows).to_csv(paths["reports"] / "tuning_trials.csv", index=False)
    paths["tuned"].write_text(json.dumps(tuned, indent=2, default=str))
    return tuned


# ------------------------------------------------------------------ cv
def stage_cv(cfg: Config) -> dict:
    paths = _paths(cfg)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    tuned = json.loads(paths["tuned"].read_text()) if paths["tuned"].exists() else {}
    _, X_all, y_all, amounts_all, _, idx_tr, _ = _load_split(cfg)
    X_tv, y_tv = X_all.iloc[idx_tr], y_all[idx_tr]
    amt_tv = amounts_all[idx_tr]
    families = cfg.get("models", list(FAMILIES))
    strategies = cfg.get("strategies", list(STRATEGIES))
    defaults = cfg.get("default_params", {})
    seeds = list(cfg.get("cv_seeds", [cfg.seed]))
    n_splits = int(cfg.get("cv_folds", 5))
    costs = cfg.costs

    rows, oof_store = [], {}
    for fam in families:
        params = tuned.get(fam, {}).get("params") or defaults.get(fam, {})
        for strat in strategies:
            t0 = time.time()
            ap_list: list[float] = []
            # OOF predictions from the first repeat (each row predicted once)
            oof = np.full(len(y_tv), np.nan)
            rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=len(seeds), random_state=seeds[0])
            # RepeatedStratifiedKFold yields repeats sequentially; track repeat idx.
            for k, (tr_idx, va_idx) in enumerate(rskf.split(X_tv, y_tv)):
                rep = k // n_splits
                fold_seed = seeds[rep] * 1000 + (k % n_splits)
                pipe = make_pipeline(fam, strat, dict(params), seed=fold_seed, y_fit=y_tv[tr_idx])
                out = fit_pipeline(pipe, X_tv.iloc[tr_idx], y_tv[tr_idx], fold_seed)
                p = out["pipeline"].predict_proba(X_tv.iloc[va_idx])[:, 1]
                ap_list.append(float(average_precision_score(y_tv[va_idx], p)))
                if rep == 0:
                    oof[va_idx] = p
            # calibration + cost on OOF (cross-fitted scores)
            cal = crossfit_calibrated_oof(y_tv, oof, seed=cfg.seed)
            p_cal = cal["probs"][cal["chosen"]]
            thr = choose_threshold_oof(y_tv, p_cal, amt_tv, costs)
            m_thr = thr["at_chosen_threshold"]
            key = f"{fam}__{strat}"
            oof_store[key] = oof
            rows.append({
                "family": fam, "strategy": strat,
                "ap_mean": float(np.mean(ap_list)), "ap_std": float(np.std(ap_list)),
                "ap_min": float(np.min(ap_list)), "ap_max": float(np.max(ap_list)),
                "n_folds": len(ap_list),
                "oof_ap": float(average_precision_score(y_tv, oof)),
                "brier_before": cal["before"]["brier"], "ece_before": cal["before"]["ece"],
                "brier_after": cal["after"]["brier"], "ece_after": cal["after"]["ece"],
                "calibration_method": cal["chosen"],
                "oof_threshold": thr["threshold"],
                "oof_expected_cost_eur": m_thr["expected_cost_eur"],
                "oof_cost_saved_eur": m_thr["cost_saved_eur"],
                "oof_alerts_per_10k": m_thr["alerts_per_10k"],
                "oof_precision": m_thr["precision"], "oof_recall": m_thr["recall"],
                "wall_time_s": float(time.time() - t0),
            })
            print(f"[cv] {fam}/{strat} AP={rows[-1]['ap_mean']:.4f}±{rows[-1]['ap_std']:.4f} "
                  f"cost={m_thr['expected_cost_eur']:,.0f} ({rows[-1]['wall_time_s']:.0f}s)", flush=True)
    cv_df = pd.DataFrame(rows).sort_values("ap_mean", ascending=False)
    cv_df.to_csv(paths["reports"] / "cv_results.csv", index=False)
    cv_df.to_csv(paths["reports"] / "imbalance_experiment.csv", index=False)
    np.savez_compressed(paths["reports"] / "oof_predictions.npz", y=y_tv, amounts=amt_tv, **oof_store)
    winner = cv_df.iloc[0]
    runner = cv_df.iloc[1] if len(cv_df) > 1 else None
    state = {
        "winner": {"family": winner["family"], "strategy": winner["strategy"],
                   "ap_mean": float(winner["ap_mean"]), "ap_std": float(winner["ap_std"])},
        "runner_up": ({"family": runner["family"], "strategy": runner["strategy"],
                       "ap_mean": float(runner["ap_mean"])} if runner is not None else None),
        "tuned_params_file": "reports/tuned_params.json",
        "cv_wall_time_s": float(cv_df["wall_time_s"].sum()),
    }
    paths["cv_state"].write_text(json.dumps(state, indent=2))
    print(f"[cv] winner={state['winner']} runner={state['runner_up']}", flush=True)
    return state


# --------------------------------------------------------------- final
def stage_final(cfg: Config) -> dict:
    import joblib
    import sklearn
    import xgboost as xgb_mod
    import lightgbm as lgb_mod
    import shap

    paths = _paths(cfg)
    paths["reports"].mkdir(parents=True, exist_ok=True)
    paths["models"].mkdir(parents=True, exist_ok=True)
    tuned = json.loads(paths["tuned"].read_text()) if paths["tuned"].exists() else {}
    cv_state = json.loads(paths["cv_state"].read_text())
    winner = cv_state["winner"]
    runner = cv_state.get("runner_up")
    costs = cfg.costs

    df, X_all, y_all, amounts_all, times_all, idx_tr, idx_te = _load_split(cfg)
    X_tv, y_tv = X_all.iloc[idx_tr], y_all[idx_tr]
    amt_tv, amt_te = amounts_all[idx_tr], amounts_all[idx_te]
    X_te, y_te = X_all.iloc[idx_te], y_all[idx_te]
    time_te = times_all[idx_te]

    # --- OOF threshold & calibration method (test still locked) ---
    oof_data = np.load(paths["reports"] / "oof_predictions.npz")
    wkey = f"{winner['family']}__{winner['strategy']}"
    oof_winner = oof_data[wkey]
    cal = crossfit_calibrated_oof(y_tv, oof_winner, seed=cfg.seed)
    p_oof_cal = cal["probs"][cal["chosen"]]
    thr = choose_threshold_oof(y_tv, p_oof_cal, amt_tv, costs)
    locked_threshold = float(thr["threshold"])
    print(f"[final] locked threshold={locked_threshold:.6f} (source=oof) "
          f"calibration={cal['chosen']}", flush=True)

    # --- refit winner on all trainval, then cross-fitted calibration ---
    params = tuned.get(winner["family"], {}).get("params") or cfg.get("default_params", {}).get(winner["family"], {})
    base_pipe = make_pipeline(winner["family"], winner["strategy"], dict(params),
                              seed=cfg.seed, y_fit=y_tv)
    t0 = time.time()
    tracemalloc.start()
    cal_model = fit_shipped_calibrated(base_pipe, X_tv, y_tv, method=cal["chosen"], cv=5)
    train_wall = float(time.time() - t0)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # latency on 10k rows
    X10k = X_te.head(10_000)
    t1 = time.time()
    cal_model.predict_proba(X10k)
    latency_10k = float(time.time() - t1)

    # --- locked test opened ONCE here ---
    p_test = cal_model.predict_proba(X_te)[:, 1]
    rank = ranking_metrics(y_te, p_test)
    at_thr = metrics_at_threshold(y_te, p_test, amt_te, locked_threshold, costs)
    pred_te = (p_test >= locked_threshold).astype(int)

    # runner-up for paired bootstrap (refit + same calibration protocol)
    paired = None
    p_test_runner = None
    if runner:
        rkey = f"{runner['family']}__{runner['strategy']}"
        oof_runner = oof_data[rkey]
        cal_r = crossfit_calibrated_oof(y_tv, oof_runner, seed=cfg.seed)
        rparams = tuned.get(runner["family"], {}).get("params") or cfg.get("default_params", {}).get(runner["family"], {})
        rpipe = make_pipeline(runner["family"], runner["strategy"], dict(rparams),
                              seed=cfg.seed, y_fit=y_tv)
        rmodel = fit_shipped_calibrated(rpipe, X_tv, y_tv, method=cal_r["chosen"], cv=5)
        p_test_runner = rmodel.predict_proba(X_te)[:, 1]
        paired = {"runner_up_family": runner["family"], "runner_up_strategy": runner["strategy"],
                  "runner_up_test_ap": float(average_precision_score(y_te, p_test_runner))}

    boots = bootstrap_ci(y_te, amt_te, p_test, locked_threshold, costs,
                         n_resamples=int(cfg.get("bootstrap_resamples", 1000)),
                         seed=cfg.seed, probs_b=p_test_runner)

    # error analysis by Amount / Hour bands at locked threshold (test, reporting)
    err = _error_analysis(y_te, pred_te, amt_te, time_te)

    # temporal sensitivity (secondary; raw pipeline, no test peeking at selection)
    temporal = _temporal_sensitivity(df, winner, tuned, cfg)

    data_hash = None
    try:
        data_hash = sha256_file(paths["data"])
    except Exception:
        pass

    metadata = {
        "model_family": winner["family"],
        "imbalance_strategy": winner["strategy"],
        "params": {k: (float(v) if isinstance(v, float) else v) for k, v in dict(params).items()},
        "feature_order": list(X_all.columns),
        "pipeline": f"ColumnTransformer(scaling per family) -> optional resampler ({winner['strategy']}) -> {winner['family']}",
        "calibration_method": cal["chosen"],
        "calibration_before": cal["before"],
        "calibration_after_oof": cal["after"],
        "locked_threshold": locked_threshold,
        "threshold_source": "oof_validation",
        "thresholds_frozen_before_test": True,
        "cost_assumptions": costs,
        "oof_at_locked_threshold": thr["at_chosen_threshold"],
        "max_f1_reference_oof": thr["max_f1_reference"],
        "threshold_sensitivity": thr["sensitivity"],
        "cv_winner": winner,
        "cv_runner_up": runner,
        "test_metrics": {**rank, **at_thr},
        "test_bootstrap_ci": boots,
        "paired_vs_runner_up": paired,
        "n_train": int(len(y_tv)), "n_test": int(len(y_te)),
        "n_fraud_train": int(y_tv.sum()), "n_fraud_test": int(y_te.sum()),
        "train_wall_time_s": train_wall,
        "peak_memory_mb": float(peak / 1e6) if peak else None,
        "predict_latency_10k_s": latency_10k,
        "data_sha256": data_hash,
        "git_commit": _git_commit(),
        "versions": {
            "python": sys.version.split()[0],
            "sklearn": sklearn.__version__,
            "xgboost": xgb_mod.__version__,
            "lightgbm": lgb_mod.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
        },
        "seed": cfg.seed,
        "temporal_sensitivity": temporal,
        "error_analysis_test": err,
    }
    bundle = {"model": cal_model, "metadata": metadata}
    model_path = paths["models"] / "fraud_model.joblib"
    joblib.dump(bundle, model_path, compress=3)
    (paths["models"] / "model_metadata.json").write_text(json.dumps(metadata, indent=2, default=str))

    metrics = {
        "winner": winner, "runner_up": runner,
        "locked_threshold": locked_threshold,
        "threshold_source": "oof_validation",
        "calibration": {"method": cal["chosen"], "before": cal["before"], "after_oof": cal["after"]},
        "oof_at_locked_threshold": thr["at_chosen_threshold"],
        "test": {**rank, **at_thr},
        "test_bootstrap_ci": boots,
        "paired_vs_runner_up": paired,
        "n_fraud_test": int(y_te.sum()),
        "temporal_sensitivity": temporal,
        "error_analysis_test": err,
        "train_wall_time_s": train_wall,
        "predict_latency_10k_s": latency_10k,
        "data_sha256": data_hash,
    }
    (paths["reports"] / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    _save_test_predictions(paths, y_te, p_test, amt_te, time_te, locked_threshold,
                           p_test_runner)
    _figures(paths, y_te, p_test, thr, costs, cal, oof_data[wkey], y_tv)
    print(f"[final] test AP={rank['average_precision']:.4f} ROC={rank['roc_auc']:.4f} "
          f"P={at_thr['precision']:.4f} R={at_thr['recall']:.4f} cost={at_thr['expected_cost_eur']:,.0f}", flush=True)
    return metrics


def _error_analysis(y, pred, amounts, times) -> dict:
    y, pred = np.asarray(y), np.asarray(pred)
    amounts = np.asarray(amounts, dtype=np.float64)
    hour = ((np.asarray(times) // 3600) % 24).astype(int)
    def band_table(vals, edges, labels):
        rows = []
        for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
            sel = (vals >= lo) & (vals < hi)
            fn = sel & (y == 1) & (pred == 0)
            fp = sel & (y == 0) & (pred == 1)
            tp = sel & (y == 1) & (pred == 1)
            rows.append({"band": lab, "n": int(sel.sum()), "frauds": int((sel & (y == 1)).sum()),
                         "fn": int(fn.sum()), "fn_amount_eur": float(amounts[fn].sum()),
                         "fp": int(fp.sum()), "tp": int(tp.sum())})
        return rows
    amt_edges = [0, 10, 50, 100, 500, 2000, np.inf]
    return {
        "by_amount": band_table(amounts, amt_edges, ["0-10", "10-50", "50-100", "100-500", "500-2000", "2000+"]),
        "by_hour": band_table(hour, list(range(0, 25)), [str(h) for h in range(24)]),
        "missed_fraud_total_eur": float(amounts[(y == 1) & (pred == 0)].sum()),
        "missed_fraud_count": int(((y == 1) & (pred == 0)).sum()),
    }


def _temporal_sensitivity(df, winner, tuned, cfg) -> dict:
    """Train on the earlier segment, evaluate on the later segment (reported, not selection)."""
    d = df.sort_values("Time").reset_index(drop=True)
    cut = int(len(d) * 0.7)
    early, late = d.iloc[:cut], d.iloc[cut:]
    params = tuned.get(winner["family"], {}).get("params") or cfg.get("default_params", {}).get(winner["family"], {})
    X_e, y_e = build_features(early), early["Class"].to_numpy()
    X_l, y_l = build_features(late), late["Class"].to_numpy()
    pipe = make_pipeline(winner["family"], winner["strategy"], dict(params), seed=cfg.seed, y_fit=y_e)
    out = fit_pipeline(pipe, X_e, y_e, cfg.seed)
    p = out["pipeline"].predict_proba(X_l)[:, 1]
    from sklearn.metrics import average_precision_score
    return {
        "protocol": "train first 70% by Time, test last 30% (secondary, not used for selection)",
        "n_fraud_early": int(y_e.sum()), "n_fraud_late": int(y_l.sum()),
        "temporal_ap": float(average_precision_score(y_l, p)) if len(np.unique(y_l)) > 1 else float("nan"),
        "prevalence_late": float(y_l.mean()),
        "note": "2-day snapshot; temporal AP is a drift preview, not a deployment estimate",
    }


def _save_test_predictions(paths, y, p, amounts, times, threshold, p_runner=None):
    df = pd.DataFrame({
        "y_true": y, "fraud_probability": p, "amount_eur": amounts, "time_s": times,
        "decision": (p >= threshold).astype(int),
    })
    if p_runner is not None:
        df["runner_up_probability"] = p_runner
    df.to_csv(paths["reports"] / "test_predictions.csv", index=False)


def _figures(paths, y_te, p_te, thr, costs, cal, oof_winner, y_tv):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve, auc

    figdir = paths["reports"] / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    prev = float(np.mean(y_te))
    prec, rec, _ = precision_recall_curve(y_te, p_te)
    plt.figure(figsize=(7, 5))
    plt.plot(rec, prec, label="shipped model (locked test)")
    plt.axhline(prev, ls="--", color="grey", label=f"prevalence baseline = {prev:.5f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision–recall (locked test)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figdir / "pr_curve.png", dpi=130)
    plt.close()

    fpr, tpr, _ = roc_curve(y_te, p_te)
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc(fpr, tpr):.4f} (secondary)")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("ROC (secondary view)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figdir / "roc_curve.png", dpi=130)
    plt.close()

    curve = pd.DataFrame(thr["curve"])
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(curve["threshold"], curve["expected_cost_eur"], color="tab:red", label="expected cost (EUR)")
    ax1.axvline(thr["threshold"], color="tab:red", ls=":")
    ax1.set_xlabel("threshold")
    ax1.set_ylabel("expected Eur cost (OOF)", color="tab:red")
    ax2 = ax1.twinx()
    ax2.plot(curve["threshold"], curve["alerts_per_10k"], color="tab:blue", label="alerts/10k")
    ax2.axhline(costs["capacity_alerts_per_10k"], color="tab:blue", ls="--", label="capacity")
    ax2.set_ylabel("alerts per 10k (OOF)", color="tab:blue")
    ax1.set_xscale("log")
    ax2.set_yscale("log")
    ax1.set_title("Cost & alert volume vs threshold (OOF, locked = dotted)")
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper right")
    plt.tight_layout()
    plt.savefig(figdir / "cost_curves.png", dpi=130)
    plt.close()

    # reliability on OOF
    p_cal = cal["probs"][cal["chosen"]]
    plt.figure(figsize=(6, 5))
    bins = np.quantile(p_cal, np.linspace(0, 1, 11))
    bins = np.unique(bins)
    idx = np.clip(np.digitize(p_cal, bins[1:-1]), 0, len(bins) - 2)
    xs, ys = [], []
    for b in range(len(bins) - 1):
        sel = idx == b
        if sel.sum() > 0:
            xs.append(p_cal[sel].mean())
            ys.append(y_tv[sel].mean())
    plt.plot(xs, ys, "o-", label=f"calibrated ({cal['chosen']})")
    plt.plot([0, 1], [0, 1], "--", color="grey", label="perfect")
    plt.xlabel("mean predicted probability (OOF)")
    plt.ylabel("observed fraud rate")
    plt.title("Reliability diagram (OOF, after calibration)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(figdir / "reliability.png", dpi=130)
    plt.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fraud-detection training harness (locked test).")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--stage", default="all", choices=["tune", "cv", "final", "all"])
    parser.add_argument("--fast", action="store_true", help="reduced CI budget (fixtures)")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.fast:
        from .config import fast_config

        cfg = fast_config(cfg)
    if args.stage in ("tune", "all"):
        stage_tune(cfg)
    if args.stage in ("cv", "all"):
        stage_cv(cfg)
    if args.stage in ("final", "all"):
        stage_final(cfg)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
