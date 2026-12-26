# Audit of the previous notebook (github.com/Behrokhsalarii/credit-card-fraud-detection, HEAD 01e85f2)

The previous project was a single notebook with a README, four
requirements lines, and one web-upload commit. It scored 35/100 as a
teaching artefact. The defects below are ordered by their effect on
the validity of the reported numbers. Each maps to the fix in this
rebuild (rule numbers refer to the rebuild specification).

| # | Defect (verified in audit) | Why it invalidates results | Fix here |
|---|---|---|---|
| P0-1 | `RobustScaler` fitted on the **full dataset**, then split | Test rows' amounts shape training features | Scaler inside pipeline, fitted per fold (rule 3); leakage tests (rule 12) |
| P0-2 | One scaler instance refitted: Amount, then reused for Time | Second `fit` silently overwrites the first; inconsistent scaling | Separate `ColumnTransformer` groups; one scaler per variable by construction |
| P0-3 | Test set used **four times**: model choice ("best_model"), reported metrics, threshold = max F1 on test, SHAP sample drawn from test | Every headline number is test-tuned; nothing is an honest estimate | Locked test touched once (rule 4); threshold from OOF (rule 8); SHAP on validation (rule 10) |
| P0-4 | No cross-validation anywhere (imports present, never called) | 98 test frauds: recall 0.80 carries a Wilson CI of roughly [0.71, 0.87] — model ranking is noise | Repeated stratified 5×2 CV on trainval (rule 4); bootstrap CIs on test (rule 7) |
| P0-5 | `shap.TreeExplainer(best_model)` unconditionally | Crash (`InvalidModelError`) whenever Logistic Regression wins — reproduced in audit | Type dispatch: Tree vs Linear explainer, both branches unit-tested (rule 10) |
| P0-6 | 34 cells, zero outputs; README with no numbers; data absent | Irreproducible: no execution evidence, no data path | Executed notebook, idempotent cells (rule 11); `data/SOURCE.md` + scripts/downloads (rule 1) |
| P1-1 | SMOTE (default k=5, ×577) applied by default | 227,451 fraud-like rows on 394 real frauds; ~50 % of the training matrix synthetic; probabilities destroyed (mean predicted ≈ 0.17 vs prevalence 0.0017) | Imbalance **experiment** inside folds: none / weighted / RUS / SMOTE (rule 5); recalibration (rule 9) |
| P1-2 | Raw ordinal `Hour` (0–23); `Time_scaled` absolute trend kept as feature | Hour 23 and 0 treated as maximally distant; monotone trend extrapolated | Cyclic sin/cos hour; absolute Time dropped (rule 3), tested by temporal split (rule 4) |
| P1-3 | Magic hyperparameters; dead XGBoost `use_label_encoder=False` hidden by `warnings.filterwarnings('ignore')` | Untuned comparison crowns a "best model" without evidence; warnings silenced wholesale | Equal logged tuning budget per family (rule 6); named warnings only (rule 2) |
| P1-4 | Threshold = max F1 on test, never applied to any decision | Max-F1 optimises a symmetric count metric, not analyst capacity or EUR loss | EUR cost model + capacity constraint on OOF (rule 8); max-F1 demoted to reference |
| P1-5 | SHAP on a random 2,000-row sample (≈ 3.5 expected frauds) | Explanation of fraud behaviour without frauds | Fraud-enriched sample: all frauds to cap + matched legit + predicted positives (rule 10) |
| P1-6 | EDA: plots without findings; correlation annotated as insight | PCA components are orthogonal by construction — "V1 uncorrelated with V2" is not a finding | Findings-first EDA: rate-by-Amount, rate-by-Hour, univariate AP ranking (rule 11) |
| P1-7 | Notebook mutates frames in place (`.drop`) | Re-running a cell raises `KeyError` | Copy-on-write cells; restart-and-run-all verified (rule 11) |
| P1-8 | Five dead imports | Import theatre signalling unused machinery (CV, GridSearch) | ruff clean, zero dead imports (rule 2) |
| P2-1 | Unbounded `>=` requirements | Install tomorrow ≠ install today; results drift silently | Bounded pins in requirements + pyproject (rule 2) |
| P2-2 | Generic `.gitignore`; `creditcard.csv` not excluded | 144 MB dataset + licence exposure one `git add .` away | Explicit data/artefact policy (rule 1) |
| P2-3 | Single web-upload commit, no tests, no CI | No review surface; regressions invisible | Tests + CI on fixtures (rule 12); staged git history |

## What was conceptually right

The original notebook grasped the correct instincts — scaling Amount,
resampling for imbalance, comparing several models, thresholding, and
explaining frauds with SHAP. The rebuild keeps those instincts and
makes each one methodologically safe: fold-local fitting, CV-evidenced
strategy choice, locked test, cost-based threshold, dispatched
explainers. Nothing in the rebuild requires new ideas — it requires
the old ideas to be done inside the split.

## Addendum — compute envelope during the rebuild

Measured on the build machine (2 cores, ~1.9 GB RAM): a depth-12,
200-tree RandomForest fit on a 227k-row fold costs ~150 s; unbounded
depth does not finish within the envelope. The rebuild therefore caps
the RF search space at depth ≤ 12 / ≤ 150 trees (config.yaml comment),
keeping RF a fair (if deliberately small) baseline while XGBoost and
LightGBM — with inner-split early stopping — carry the deep-tree
comparison. This is recorded here rather than silently narrowing the
protocol: the family is still run, tuned, and reported through the
same folds as every other model.
