# Model card — ULB fraud detector (shipped artefact)

## Intended use

Batch scoring of credit-card transactions that match the ULB schema
(`Time`, `V1`–`V28`, `Amount`) for **triage**: ranking transactions so
analysts review the highest-risk ones first, at a locked alert
threshold with an explicit EUR cost model. Suitable as a teaching and
benchmark artefact, and as a structurally sound starting point for a
production screen.

## Out of scope

- Real-time authorisation decisions (no latency/availability
  guarantees; batch CLI only).
- Any claim about named customers, merchants or regions — the data
  carries none of those fields.
- Case-level customer explanations (see Limitations).

## Training data limits (hard limits, not disclaimers)

- **2-day 2013 snapshot** (September 2013, one European issuer):
  fraud patterns drift; the temporal sensitivity analysis in the
  notebook shows how performance decays when train precedes test in
  time. Do not deploy on current traffic without retraining.
- **PCA opacity**: `V1`–`V28` are provider-fitted principal components.
  SHAP ranks anonymised axes — useful for audit and model debugging,
  not actionable by a fraud analyst per transaction.
- **No card/merchant/account IDs**: velocity and history features are
  impossible in this dataset by construction.
- **Labels**: in real operations fraud labels arrive late (chargebacks)
  and are themselves noisy; here they are given and final.
- **Fairness**: no demographic or group fields exist, so fairness
  cannot be assessed from this data — absence of evidence, stated
  plainly.

## How it was trained (summary; details in README)

Locked stratified test (20 %) touched once. All selection by repeated
stratified CV on the 80 % trainval split with fold-local scaling and
resampling. Threshold and calibration frozen from out-of-fold
predictions before the test was opened. Shipped artefact:
`models/fraud_model.joblib` (calibrated pipeline + metadata).

## Key numbers (from `reports/metrics.json`, locked test opened once)

- **Model**: LightGBM + SMOTE pipeline, Platt-calibrated (cross-fitted).
  Selected by best mean repeated-CV AP on trainval; the runner-up
  (XGBoost, no resampling) is statistically tied — paired bootstrap AP
  difference +0.003 [−0.013, +0.022].
- **Locked threshold**: 0.1358, from OOF EUR-cost minimisation
  (`threshold_source = "oof_validation"`), frozen before the test opened.
- **Locked test** (56,962 rows, 98 frauds): average precision **0.880**
  [0.813, 0.936]; precision 0.850, recall 0.867 at the locked threshold;
  expected cost €2,630 vs €13,095 all-legitimate (€10,465 saved);
  17.6 alerts per 10,000 transactions.
- **Calibration (OOF)**: Brier 0.00049 → 0.00043, ECE 0.00036 → 0.00009.
- **Temporal sensitivity**: AP 0.802 when trained on the first 70 % by
  time and tested on the last 30 % (108 frauds) — drift preview only.

## Monitoring suggestions (limitations & future work, not features)

- Input drift: PSI/KS on `Amount` and each `V*` feature vs the
  training distribution; alert on shift.
- Output drift: alert rate per 10k vs the capacity the threshold was
  chosen under; precision@k once delayed labels arrive.
- Retraining triggers: sustained alert-rate deviation, label-delayed
  precision drop, or calendar cadence (fraud patterns rotate).

## Ethical note

A false alarm freezes a customer's transaction. The EUR cost model's
false-positive term is meant to price exactly that friction plus
analyst time — it is an explicit assumption in `config/config.yaml`,
changeable and auditable, not a hidden constant.
