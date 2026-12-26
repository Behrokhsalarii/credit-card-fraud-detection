"""Fold hygiene: locked split shape, OOF coverage, no test rows in trainval."""

import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split

from credit_fraud.features import build_features
from tests.fixtures import small_frame


def test_locked_split_counts():
    df = small_frame(10_000, seed=42)
    y = df["Class"].to_numpy()
    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=0.2,
                                      random_state=42, stratify=y)
    assert len(te_idx) == 2000
    assert abs(y[te_idx].mean() - y.mean()) < 0.01
    assert len(set(tr_idx) & set(te_idx)) == 0


def test_repeated_cv_covers_each_row_once_per_repeat():
    df = small_frame(2000, seed=42)
    y = df["Class"].to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
    counts = np.zeros(len(y), dtype=int)
    per_repeat = [np.zeros(len(y), dtype=int) for _ in range(2)]
    for k, (_, va_idx) in enumerate(rskf.split(df, y)):
        counts[va_idx] += 1
        per_repeat[k // 5][va_idx] += 1
    assert (counts == 2).all()
    for rep in per_repeat:
        assert (rep == 1).all()


def test_features_are_stateless_and_drop_time():
    df = small_frame(100)
    X = build_features(df)
    assert "Time" not in X.columns
    assert "HourSin" in X.columns and "HourCos" in X.columns
    # cyclic identity: hour 23 and hour 0 are adjacent on the circle

    frame = df.head(2).copy()
    frame.loc[frame.index[0], "Time"] = 23 * 3600
    frame.loc[frame.index[1], "Time"] = 0
    X2 = build_features(frame)
    d = np.hypot(X2["HourSin"].iloc[0] - X2["HourSin"].iloc[1],
                 X2["HourCos"].iloc[0] - X2["HourCos"].iloc[1])
    assert d < 0.27  # one hour apart on the unit circle = 2*pi/24 ≈ 0.261
