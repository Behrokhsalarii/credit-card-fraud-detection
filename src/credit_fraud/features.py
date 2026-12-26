"""Feature construction — stateless transforms only.

Everything here is a pure per-row function (no fitted statistics), so it
cannot leak across a split by construction.  Fitted preprocessing
(scaling) lives in ``pipelines.py`` inside CV folds.

Decisions, each justified in the README feature matrix:

* ``Time`` (absolute seconds since an arbitrary first transaction) is
  **dropped**: a monotone trend a model can only extrapolate badly.
  Its cyclic component is kept as ``HourSin``/``HourCos`` — hour 23 and
  hour 0 are neighbours, which a raw ordinal 0–23 cannot express.
* ``Amount`` enters as ``AmountLog = log1p(Amount)`` (heavy right skew:
  median EUR 22, max EUR 25,691).  The raw Amount is retained
  separately for the EUR cost model, where magnitudes matter.
* ``V1..V28`` pass through untouched (already PCA components).
* No velocity/history features are invented: ULB rows carry no card,
  merchant or account identifier, so such features are impossible here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

V_FEATURES = [f"V{i}" for i in range(1, 29)]
FEATURE_COLUMNS = V_FEATURES + ["AmountLog", "HourSin", "HourCos"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the 31-column model matrix for raw ULB rows."""
    missing = [c for c in (["Time", "Amount"] + V_FEATURES) if c not in df.columns]
    if missing:
        raise ValueError(f"build_features: missing input column(s) {missing}")
    out = pd.DataFrame(index=df.index)
    for c in V_FEATURES:
        out[c] = pd.to_numeric(df[c], errors="raise").astype(np.float32)
    out["AmountLog"] = np.log1p(pd.to_numeric(df["Amount"], errors="raise").to_numpy(np.float64)).astype(np.float32)
    hour = ((pd.to_numeric(df["Time"], errors="raise").to_numpy(np.float64) // 3600) % 24)
    angle = 2 * np.pi * hour / 24.0
    out["HourSin"] = np.sin(angle).astype(np.float32)
    out["HourCos"] = np.cos(angle).astype(np.float32)
    return out[FEATURE_COLUMNS]


def feature_matrix() -> list[dict]:
    """Human-readable feature contract (used by README/notebook)."""
    rows = [
        {"feature": "V1..V28", "source": "PCA components (provider-anonymised)",
         "known_at_prediction": "yes", "transform": "none (scaled only inside the LR pipeline)"},
        {"feature": "AmountLog", "source": "log1p(Amount)",
         "known_at_prediction": "yes", "transform": "stateless log1p; RobustScaler inside LR pipeline only"},
        {"feature": "HourSin/HourCos", "source": "cyclic(hour(Time))",
         "known_at_prediction": "yes", "transform": "stateless sin/cos; raw ordinal hour deliberately not used"},
        {"feature": "Time (absolute)", "source": "seconds since first transaction",
         "known_at_prediction": "yes, but dropped", "transform": "excluded: monotone-trend extrapolation hazard"},
        {"feature": "Amount (raw EUR)", "source": "transaction amount",
         "known_at_prediction": "yes", "transform": "not a model feature; used by the EUR cost model"},
        {"feature": "card/merchant history", "source": "velocity features",
         "known_at_prediction": "n/a", "transform": "impossible: ULB carries no card/merchant/account ID"},
    ]
    return rows
