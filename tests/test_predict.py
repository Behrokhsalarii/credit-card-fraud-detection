"""Predict smoke: schema errors are clear, outputs in [0,1], threshold locked."""

import pytest

from credit_fraud.features import build_features
from credit_fraud.pipelines import make_pipeline
from credit_fraud.predict import predict_batch
from credit_fraud.tune import fit_pipeline
from tests.fixtures import small_frame, split_frame


@pytest.fixture(scope="module")
def fitted():
    df = small_frame(3000)
    tr, va = split_frame(df)
    Xtr, ytr = build_features(tr), tr["Class"].to_numpy()
    pipe = make_pipeline("lightgbm", "weighted",
                         {"n_estimators": 60, "num_leaves": 31, "verbose": -1}, seed=42, y_fit=ytr)
    out = fit_pipeline(pipe, Xtr, ytr, 42)
    meta = {"locked_threshold": 0.07}
    return out["pipeline"], meta, va


def test_predict_batch_columns_and_range(fitted):
    model, meta, va = fitted
    scored = predict_batch(va.drop(columns=["Class"]), model, meta)
    assert "fraud_probability" in scored.columns
    assert "decision" in scored.columns
    assert scored["fraud_probability"].between(0, 1).all()
    assert set(scored["decision"].unique()) <= {0, 1}
    assert (scored["locked_threshold"] == 0.07).all()
    # decision must equal probability >= locked threshold
    assert (scored["decision"].to_numpy()
            == (scored["fraud_probability"].to_numpy() >= 0.07).astype(int)).all()


def test_predict_batch_refuses_bad_schema(fitted):
    model, meta, va = fitted
    bad = va.drop(columns=["Amount"])
    with pytest.raises(ValueError, match="Amount"):
        predict_batch(bad, model, meta)


def test_predict_batch_accepts_optional_class(fitted):
    model, meta, va = fitted
    scored = predict_batch(va, model, meta)  # Class present is fine
    assert len(scored) == len(va)
