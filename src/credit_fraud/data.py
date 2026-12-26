"""Data contract for the ULB credit-card dataset.

The dataset is *not* committed to this repository (144 MB, and the
ULB/Kaggle terms do not permit casual redistribution — see
``data/SOURCE.md``).  ``validate_schema`` is the single gate every row
must pass before any modelling: it names the exact problem instead of
letting a ``KeyError`` surface inside a plot three cells later.

Acquisition, in order of preference:
1. Kaggle API (needs a free account, accepted competition terms, and
   ``KAGGLE_API_TOKEN``).
2. The public TensorFlow mirror of the identical file (no account),
   accepted only if shape, fraud count and SHA-256 all match the
   fingerprints pinned below.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount", "Class"]
FEATURE_INPUT_COLUMNS = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]
EXPECTED_ROWS = 284_807
EXPECTED_FRAUDS = 492
EXPECTED_SHA256 = "76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89"
MIRROR_URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def validate_schema(df: pd.DataFrame, require_class: bool = True) -> None:
    """Raise ValueError naming the first contract violation found."""
    expected = EXPECTED_COLUMNS if require_class else FEATURE_INPUT_COLUMNS
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"missing required column(s): {missing}; got columns {list(df.columns)}")
    extra = [c for c in df.columns if c not in expected]
    if not require_class:
        # Prediction batches may carry Class (ignored) but nothing else.
        extra = [c for c in extra if c != "Class"]
    if extra:
        raise ValueError(f"unexpected column(s): {extra}; expected exactly {expected}")
    if df[expected].isna().any().any():
        bad = df[expected].columns[df[expected].isna().any()].tolist()
        raise ValueError(f"null values present in column(s): {bad}")
    if require_class and not set(df["Class"].unique()) <= {0, 1}:
        raise ValueError(f"Class must be subset of {{0, 1}}, got {sorted(df['Class'].unique())[:5]}")
    if (df["Time"] < 0).any():
        raise ValueError("Time must be >= 0 (seconds since first transaction)")
    if (df["Amount"] < 0).any():
        raise ValueError("Amount must be >= 0 (EUR)")
    if not np.isfinite(df[expected].to_numpy(dtype=np.float64)).all():
        raise ValueError("non-finite values present")


def verify_fingerprint(df: pd.DataFrame) -> dict:
    """Check the known ULB fingerprints; returns measured stats."""
    stats = {
        "rows": int(len(df)),
        "frauds": int(df["Class"].sum()),
        "time_max": float(df["Time"].max()),
        "amount_median": float(df["Amount"].median()),
        "amount_max": float(df["Amount"].max()),
    }
    if stats["rows"] != EXPECTED_ROWS or stats["frauds"] != EXPECTED_FRAUDS:
        raise ValueError(
            f"fingerprint mismatch: rows={stats['rows']} (expected {EXPECTED_ROWS}), "
            f"frauds={stats['frauds']} (expected {EXPECTED_FRAUDS}). "
            "This is not the ULB file this project pins."
        )
    return stats


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_creditcard(path: str | Path, check_fingerprint: bool = False) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(
            f"creditcard.csv not found at {p}. "
            "Run `python -m credit_fraud.data --download` or place the file there "
            "(see data/SOURCE.md)."
        )
    df = pd.read_csv(p)
    validate_schema(df)
    if check_fingerprint:
        verify_fingerprint(df)
    return df


def download_mirror(dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".csv.part")
    import urllib.request

    print(f"downloading {MIRROR_URL} -> {tmp} (144 MB) ...")
    urllib.request.urlretrieve(MIRROR_URL, tmp)
    digest = sha256_file(tmp)
    if digest != EXPECTED_SHA256:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"mirror download failed the pinned SHA-256 check ({digest} != {EXPECTED_SHA256}); "
            "refusing to use an unverified file. Try the Kaggle route instead."
        )
    tmp.replace(dest)
    print(f"verified SHA-256 {digest[:16]}... -> {dest}")
    return dest


def download_kaggle(dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        subprocess.run([sys.executable, "-m", "kaggle", "--version"],
                       check=True, capture_output=True, timeout=60)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError):
        raise RuntimeError(
            "the `kaggle` package is not installed or not authenticated. Install it "
            "(`pip install kaggle`), set KAGGLE_API_TOKEN from "
            "https://www.kaggle.com/settings, accept the competition terms, and retry — "
            "or use --download-mirror (no account needed)."
        ) from None
    subprocess.run(
        [sys.executable, "-m", "kaggle", "competitions", "download",
         "-c", "creditcardfraud", "-p", str(dest.parent)],
        check=True,
    )
    for cand in (dest.parent / "creditcard.csv",):
        if cand.exists():
            return cand
    raise RuntimeError("kaggle download finished but creditcard.csv not found where expected")


def synthetic_frame(n: int = 12_000, fraud_rate: float = 0.015, seed: int = 42) -> pd.DataFrame:
    """Schema-identical SYNTHETIC fixture for tests/CI. Never real data.

    Fraud rows get shifted V1/V2/V14, a smaller Amount distribution and
    night-hour concentration so pipelines exercise real code paths.
    Every caller must label outputs SYNTHETIC.
    """
    rng = np.random.default_rng(seed)
    is_fraud = rng.random(n) < fraud_rate
    time = np.sort(rng.uniform(0, 172_800, n))
    hour = (time // 3600) % 24
    data: dict[str, np.ndarray] = {"Time": time}
    for i in range(1, 29):
        v = rng.normal(0, 1, n)
        if i == 1:
            v = v + is_fraud * 2.0
        elif i == 2:
            v = v - is_fraud * 1.5
        elif i == 14:
            v = v + is_fraud * 1.2
        data[f"V{i}"] = v
    amount = np.where(is_fraud, rng.lognormal(mean=2.2, sigma=0.9, size=n),
                      rng.lognormal(mean=3.1, sigma=1.1, size=n))
    night_boost = np.where(np.isin(hour, [0, 1, 2, 3]), 1.6, 1.0)
    is_fraud = is_fraud & (rng.random(n) < (0.75 + 0.25 * night_boost) / 1.25) | (
        is_fraud & (rng.random(n) < 0.3)
    )
    data["Amount"] = np.round(amount, 2)
    df = pd.DataFrame(data)
    df["Class"] = is_fraud.astype(int)
    # enforce exact schema order
    df = df[EXPECTED_COLUMNS]
    validate_schema(df)
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Obtain or verify creditcard.csv (ULB).")
    parser.add_argument("--dest", default="data/raw/creditcard.csv")
    parser.add_argument("--download-mirror", action="store_true", help="Fetch the pinned TF mirror (no Kaggle account).")
    parser.add_argument("--download-kaggle", action="store_true", help="Fetch via Kaggle API (token required).")
    parser.add_argument("--check", action="store_true", help="Validate an existing local file.")
    args = parser.parse_args(argv)
    if args.download_kaggle:
        download_kaggle(args.dest)
    elif args.download_mirror:
        download_mirror(args.dest)
    if args.check or not (args.download_mirror or args.download_kaggle):
        df = load_creditcard(args.dest, check_fingerprint=True)
        stats = verify_fingerprint(df)
        print(f"OK {stats} sha256={sha256_file(args.dest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
