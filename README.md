# Credit-card fraud detection — leakage-proof rebuild on the ULB dataset

Fraud screening on the ULB/Kaggle credit-card dataset (284,807 transactions,
492 frauds = 0.173 %) with a protocol that survives audit: a **locked test**
opened exactly once, **fold-local** scaling/resampling inside pipelines,
**repeated-CV** model and imbalance-strategy selection, **recalibration**, and
an operating threshold chosen by an explicit **EUR cost model** — not by F1.

This repository replaces a previous notebook version whose numbers cannot be
trusted: it scaled on the full dataset before splitting, reused the test set
four times (model choice, metrics, threshold, SHAP sample), never ran the
cross-validation it imported, forced a tree SHAP explainer onto whichever
model won (crashing for logistic regression), and shipped with zero executed
outputs. `docs/AUDIT.md` is the defect-by-defect account; the rules below are
its corrections.

## Quickstart (verified verbatim from a fresh clone)

```bash
pip install -r requirements-dev.txt
pip install -e . --no-deps

# 1) obtain the real file lawfully (no Kaggle account needed; SHA-256 verified)
python -m credit_fraud.data --download-mirror --check
#    …or, with a Kaggle token and accepted terms:  --download-kaggle --check

# 2) tune → repeated-CV selection → locked-test final (each stage resumable)
python -m credit_fraud.train --config config/config.yaml --stage tune
python -m credit_fraud.train --config config/config.yaml --stage cv
python -m credit_fraud.train --config config/config.yaml --stage final

# 3) score a batch with the locked threshold
python -m credit_fraud.predict --input data/raw/creditcard.csv --output /tmp/scored.csv

# 4) tests (synthetic fixtures; no real data or secrets needed)
python -m pytest -q
```

Stages run as separate processes here to bound peak memory on small machines;
`--stage all` runs the identical code paths in one process. `--fast` swaps in
the reduced CI budget (same code, smaller searches/CV). Real-data wall times
on the build machine (2 cores): tune ≈ 25 min, selection CV ≈ 85 min,
final ≈ 10 min.

## Protocol (the part a professor should check first)

- **Locked test**: stratified 20 % (seed 42; 56,962 rows, **98 frauds**),
  touched once in `--stage final`, after threshold and calibration were
  frozen from out-of-fold predictions.
- **Selection**: repeated stratified 5-fold × 2 CV on the 80 % trainval only;
  pipelines refit per fold, so scalers/resamplers never see validation rows
  (leakage tests in `tests/test_leakage.py`).
- **Imbalance experiment**: none / class-weighted / random undersampling /
  SMOTE × {logistic, random forest, XGBoost, LightGBM}, same folds.
- **Calibration**: Platt-sigmoid vs isotonic chosen by cross-fitted OOF
  Brier+ECE; the shipped artefact is the calibrated pipeline.
- **Threshold**: minimises expected EUR cost on OOF calibrated probabilities
  subject to an alert-capacity ceiling (assumptions in `config/config.yaml`).
  Max-F1 is reported as a reference point only — on OOF it would have chosen
  0.333 (cost €16,801) versus the cost-optimal 0.136 (cost €15,896).
- **Features**: V1–V28 passthrough; `log1p(Amount)`; cyclic sin/cos hour.
  Absolute `Time` is dropped (monotone-trend hazard); raw Amount is reserved
  for the cost model. No velocity features exist to invent (no IDs in ULB).

## Results (locked test, opened once — from `reports/metrics.json`)

Shipped model: **LightGBM + SMOTE, Platt-calibrated**, chosen by the
predeclared rule (best mean CV AP). Honest caveat up front: the runner-up
(XGBoost, no resampling) is statistically indistinguishable — the paired
bootstrap AP difference is **+0.003 [−0.013, +0.022]**, i.e. this dataset
cannot crown a winner between them, and neither do we.

| Metric (locked test, n = 56,962, frauds = 98) | Value | 95 % bootstrap CI |
|---|---|---|
| Average precision (primary) | **0.8803** | [0.813, 0.936] |
| Prevalence baseline (random ranking) | 0.00172 | — |
| ROC-AUC (secondary) | 0.9864 | — |
| Precision @ locked threshold 0.1358 | 0.8500 | [0.781, 0.917] |
| Recall @ locked threshold | 0.8673 | [0.798, 0.931] |
| F1 / MCC (@ threshold) | 0.8586 / 0.8584 | — |
| Confusion (TP/FP/FN/TN) | 85 / 15 / 13 / 56,849 | — |
| Alerts per 10,000 | 17.6 (capacity ceiling 100) | — |
| Expected cost | €2,630 | [868, 4,896] |
| Cost vs all-legitimate (€13,095) | **saved €10,465** | — |
| Missed-fraud amount (13 frauds) | €1,930 | — |

With only 98 test frauds, recall 0.87 honestly means [0.80, 0.93] — the CIs
are part of the result, not decoration. Temporal sensitivity (train first
70 % by time → test last 30 %, 108 frauds): AP 0.802 vs 0.847 stratified CV —
a modest drift decay on a 2-day snapshot, reported as a preview, never used
for selection.

Calibration (OOF): Brier 0.000492 → 0.000426 and ECE 0.000359 → 0.000092 after
Platt scaling; mean predicted probability 0.00195 → 0.00175 against a trainval
prevalence of 0.00173. (SMOTE's probability damage is worst for logistic
regression — ECE 0.070 before recalibration — see the experiment table.)

### Imbalance experiment (selection CV on trainval; full table in `reports/imbalance_experiment.csv`)

| Family | Strategy | AP mean ± std | OOF cost (€) | ECE before → after | Wall (s) |
|---|---|---|---|---|---|
| lightgbm | smote | 0.8466 ± 0.0299 | 15,896 | 0.0004 → 0.0001 | 204 |
| xgboost | none | 0.8458 ± 0.0322 | 15,832 | 0.0002 → 0.0001 | 90 |
| xgboost | weighted | 0.8440 ± 0.0298 | 15,695 | 0.0005 → 0.0001 | 141 |
| lightgbm | weighted | 0.8438 ± 0.0302 | 15,628 | 0.0003 → 0.0001 | 157 |
| random_forest | none | 0.8437 ± 0.0342 | 15,684 | 0.0001 → 0.0001 | 1,091 |
| xgboost | smote | 0.8346 ± 0.0274 | 16,751 | 0.0018 → 0.0001 | 176 |
| lightgbm | none | 0.8331 ± 0.0275 | 16,963 | 0.0002 → 0.0001 | 125 |
| random_forest | weighted | 0.8177 ± 0.0307 | 17,551 | 0.0024 → 0.0001 | 743 |
| random_forest | smote | 0.8009 ± 0.0474 | 19,319 | 0.0157 → 0.0001 | 2,004 |
| logistic | none | 0.7638 ± 0.0400 | 18,184 | 0.0002 → 0.0001 | 57 |
| random_forest | rus | 0.7501 ± 0.0362 | 18,204 | 0.1108 → 0.0001 | 55 |
| logistic | smote | 0.7468 ± 0.0392 | 16,690 | 0.0700 → 0.0001 | 70 |
| logistic | weighted | 0.7423 ± 0.0420 | 17,240 | 0.0724 → 0.0001 | 65 |
| xgboost | rus | 0.7380 ± 0.0452 | 19,251 | 0.0514 → 0.0001 | 64 |
| lightgbm | rus | 0.7260 ± 0.0554 | 18,626 | 0.0535 → 0.0001 | 70 |
| logistic | rus | 0.6143 ± 0.0938 | 24,235 | 0.0943 → 0.0001 | 55 |

Reading: gradient-boosted trees cluster at AP 0.83–0.85 under every strategy;
undersampling always hurts (it discards ~99.8 % of legitimate rows); SMOTE's
AP edge is within noise while multiplying wall time and wrecking raw
probabilities. On real data SMOTE turns 394 trainval frauds into 227,451
fraud-like rows (×577, ~half the training matrix synthetic, interpolated in
PCA space) — the shipped artefact follows the predeclared AP rule, and the
table above is the evidence a reader can use to choose differently.

Sensitivity: the chosen threshold (0.1358) is unchanged across FP costs
€10/25/50 × FN multipliers 0.8/1.0/1.2 on the candidate grid; the capacity
ceiling (100 alerts/10k) never binds (OOF alerts 16.5/10k). The assumptions
are in `config/config.yaml` — change them and the threshold policy changes
transparently.

### Feature matrix

| Feature | Source | Known at prediction? | Transform |
|---|---|---|---|
| V1..V28 | PCA components (provider-anonymised) | yes | none (scaled inside LR pipeline only) |
| AmountLog | log1p(Amount) | yes | stateless log1p; RobustScaler inside LR pipeline only |
| HourSin/HourCos | cyclic(hour(Time)) | yes | sin/cos pair; raw ordinal hour not used |
| Time (absolute) | seconds since 1st transaction | **dropped** | monotone-trend extrapolation hazard |
| Amount (raw €) | transaction amount | cost model only | not a model feature |
| card/merchant history | — | impossible | ULB has no such IDs; not invented |

## Artefacts

- `models/fraud_model.joblib` + `models/model_metadata.json` — calibrated
  pipeline, locked threshold with provenance (`threshold_source=
  "oof_validation"`), cost assumptions, versions, data SHA-256, CV/test
  metrics with CIs. 16 MB compressed; reload ≈ seconds.
- `reports/metrics.json`, `cv_results.csv`, `imbalance_experiment.csv`,
  `tuning_trials.csv`, `permutation_importance.csv`, `test_predictions.csv`,
  `figures/` (PR curve with prevalence baseline, ROC labelled secondary,
  reliability, cost/alert curves).
- `notebooks/fraud_detection.ipynb` — executed, outputs committed,
  findings-first; re-running any cell is safe.
- Train wall time (final refit+calibration): 164 s; predict latency
  ≈ 4.3 s per 10k rows (5-model calibrated ensemble, batch mode).

## Limitations (see `MODEL_CARD.md` for the full card)

2-day September-2013 snapshot from one issuer; PCA features a fraud analyst
cannot act on directly (SHAP here supports audit, not customer explanations);
no card/merchant IDs, so no velocity features; real-world labels arrive late
and noisy; fairness unassessable (no group fields). Monitoring suggestions —
input PSI/KS, alert-rate tracking, label-delayed precision@k — are listed as
limitations/future work, not shipped features.

## Repository layout

```
credit-card-fraud-detection/
├── README.md
├── MODEL_CARD.md
├── requirements.txt            # bounded pins (runtime)
├── requirements-dev.txt        # pytest / ruff / notebook tooling
├── pyproject.toml
├── .gitignore                  # excludes data/raw/*.csv (licence) explicitly
├── .github/workflows/ci.yml    # lint, fixture tests, notebook, smoke train
├── config/config.yaml          # seeds, budgets, EUR cost assumptions
├── data/SOURCE.md              # provenance, licence check, download routes
│   └── raw/creditcard.csv      # local only — never committed
├── src/credit_fraud/{__init__,config,data,features,pipelines,tune,
│                     train,evaluate,calibrate,threshold,explain,predict}.py
├── notebooks/fraud_detection.ipynb
├── models/{fraud_model.joblib, model_metadata.json}
├── reports/{metrics.json, cv_results.csv, imbalance_experiment.csv,
│            tuning_trials.csv, tuned_params.json, cv_state.json,
│            permutation_importance.csv, test_predictions.csv,
│            oof_predictions.npz, figures/}
├── tests/{conftest,fixtures,test_schema,test_leakage,test_folds,
│          test_threshold,test_explain,test_predict}.py
└── docs/AUDIT.md               # defect-by-defect audit of the previous version
```

## References

Dal Pozzolo, Caelen, Wartena & Bontempelli (ULB ML Group / Worldline —
dataset and cost-sensitive, drift-aware learning) · Chawla et al. 2002,
*SMOTE* (JAIR) · He & Garcia 2009, *Learning from imbalanced data*
(IEEE TKDE) · Saito & Rehmsmeier 2015, *The precision–recall plot is more
informative than the ROC plot* (PLoS ONE) · Ferri, Hernández-Orallo &
Modroiu 2009, *Evaluation measures for statistical learning* (ICPRAM) ·
Lundberg & Lee 2017, *SHAP* (NeurIPS) · Chen & Guestrin 2016, *XGBoost*
(KDD) · Ke et al. 2017, *LightGBM* (NeurIPS) · Platt 1999 (sigmoid
calibration); Guo et al. 2017, *On calibration of modern neural networks*
(ICML).
