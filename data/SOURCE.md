# Data provenance — ULB credit-card fraud dataset

## What it is

Two days of European credit-card transactions (September 2013) from the
ULB Machine Learning Group / Worldline study by Dal Pozzolo, Caelen,
Wartena & Bontempelli. 284,807 rows × 31 columns: `Time` (seconds since
the first transaction), 28 anonymised PCA components (`V1`–`V28`),
`Amount` (EUR), and `Class` (1 = fraud). Fraud prevalence is
492/284,807 = **0.173 %**. Rows carry **no card, merchant or account
identifier** — velocity/history features are therefore impossible here,
and this project does not invent them.

## Licence check (dated)

- Checked 2026-12-24 against the Kaggle dataset page
  ("Credit Card Fraud Detection", MLG-ULB) and the original ULB page.
- The data is released by ULB under the **Database Contents License
  (DbCL) v1.0**. The Kaggle mirror adds its own terms; typical
  competition terms restrict redistribution.
- **Decision: the CSV is NOT committed to this repository** (144 MB,
  and redistribution is not clearly permitted). `.gitignore` excludes
  `data/raw/*.csv`. The shipped model artefact and all metrics in the
  README were produced from a locally held copy verified by SHA-256.

## How to obtain the identical file (pick one)

**Route A — public mirror, no account (what the shipped run used):**

```bash
python -m credit_fraud.data --download-mirror --check
```

Downloads `https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`
to `data/raw/creditcard.csv`, then accepts it **only** if its SHA-256
equals the pinned value below and the fingerprints match
(284,807 rows, 492 frauds). A mismatched file is deleted, never used.

**Route B — Kaggle API (needs a free account):**

1. Create an account at kaggle.com, accept the competition terms for
   "creditcardfraud", and download an API token
   (`KAGGLE_API_TOKEN`) from kaggle.com/settings.
2. `pip install kaggle`, then:

```bash
python -m credit_fraud.data --download-kaggle --check
```

## Fingerprints of the file this project pins

| Property | Value |
|---|---|
| File | `creditcard.csv` (144 MB) |
| SHA-256 | `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89` |
| Rows × columns | 284,807 × 31 |
| Frauds (`Class` sum) | 492 (0.173 %) |
| `Time` range | 0 – 172,792 s (≈ 48 h) |
| `Amount` median / max | €22.00 / €25,691.16 |

`credit_fraud.data.validate_schema` enforces the column contract
(names, no nulls, `Class ∈ {0,1}`, non-negative `Time`/`Amount`) and
raises an error naming the exact problem. The SHA-256 of the local
file used for the shipped run is recorded in
`models/model_metadata.json` — never fabricated.

## Synthetic fixture (tests/CI only)

`tests/fixtures.py` generates schema-identical **SYNTHETIC** rows
(fixed seed) so CI runs without the real file or any secrets. Synthetic
rows are labelled as such wherever they appear and are never used for
reported results.
