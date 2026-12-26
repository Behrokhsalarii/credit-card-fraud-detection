"""Inference: load the shipped artefact, validate, score, decide.

The artefact is a joblib bundle ``{"model": calibrated_pipeline,
"metadata": {...}}``.  ``predict_batch`` refuses silently-mismatched
columns (named error + the expected schema) instead of scoring garbage.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .data import validate_schema
from .features import build_features


def save_artefact(bundle: dict, path: str | Path) -> Path:
    import joblib

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, p, compress=3)
    return p


def load_artefact(path: str | Path | None = None):
    import joblib

    p = Path(path) if path is not None else Path(
        os.environ.get("FRAUD_MODEL_PATH", "models/fraud_model.joblib"))
    if not p.exists():
        raise FileNotFoundError(f"model artefact not found at {p}; run training first")
    bundle = joblib.load(p)
    return bundle["model"], bundle.get("metadata", {})


def predict_batch(df: pd.DataFrame, model, metadata: dict) -> pd.DataFrame:
    validate_schema(df, require_class=False)
    X = build_features(df)
    probs = model.predict_proba(X)[:, 1]
    threshold = float(metadata.get("locked_threshold", 0.5))
    out = df.copy()
    out["fraud_probability"] = np.clip(probs, 0.0, 1.0)
    out["decision"] = (out["fraud_probability"] >= threshold).astype(int)
    out["locked_threshold"] = threshold
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Score a batch CSV with the locked threshold.")
    parser.add_argument("--input", required=True, help="CSV with Time, V1..V28, Amount (Class optional)")
    parser.add_argument("--output", default=None, help="Where to write scored CSV (stdout if omitted)")
    parser.add_argument("--model", default=None)
    parser.add_argument("--metadata", default=None)
    args = parser.parse_args(argv)
    model, metadata = load_artefact(args.model)
    if args.metadata:
        metadata = json.loads(Path(args.metadata).read_text())
    df = pd.read_csv(args.input)
    scored = predict_batch(df, model, metadata)
    if args.output:
        scored.to_csv(args.output, index=False)
        print(f"wrote {len(scored)} rows -> {args.output} "
              f"(threshold={metadata.get('locked_threshold')}, alerts={int(scored['decision'].sum())})")
    else:
        print(scored.head().to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
