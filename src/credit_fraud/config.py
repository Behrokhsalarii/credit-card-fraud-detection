"""Configuration for the fraud-detection pipeline.

Everything an examiner might ask "where did this number come from?" —
seeds, the locked-test fraction, CV layout, search budgets and the EUR
cost assumptions — lives in ``config/config.yaml`` so a change is a
visible git diff, never a magic constant buried in a notebook cell.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "seed": 42,
    "test_size": 0.20,
    "cv_folds": 5,
    "cv_repeats": 2,
    "cv_seeds": [42, 43],
    "tune_trials": 6,
    "tune_folds": 3,
    "bootstrap_resamples": 1000,
    "costs": {
        "false_positive_eur": 25.0,
        "fn_amount_multiplier": 1.0,
        "chargeback_fee_eur": 25.0,
        "capacity_alerts_per_10k": 100.0,
        "sensitivity_fp_costs": [10.0, 25.0, 50.0],
        "sensitivity_fn_multipliers": [0.8, 1.0, 1.2],
    },
    "models": ["logistic", "random_forest", "xgboost", "lightgbm"],
    "strategies": ["none", "weighted", "rus", "smote"],
    "default_params": {
        "logistic": {"C": 1.0, "max_iter": 1000},
        "random_forest": {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 1, "max_features": "sqrt"},
        "xgboost": {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.1,
             "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0},
        "lightgbm": {"n_estimators": 300, "num_leaves": 63, "learning_rate": 0.1,
              "min_child_samples": 20, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0},
    },
    "search_spaces": {
        "logistic": {"C": [0.01, 0.03, 0.1, 0.3, 1.0]},
        "random_forest": {
            "n_estimators": [200, 300],
            "max_depth": [8, 12, 16, None],
            "min_samples_leaf": [1, 2, 5],
            "max_features": ["sqrt", 0.3],
        },
        "xgboost": {
            "n_estimators": [400, 900, 1500],
            "max_depth": [4, 6, 8],
            "learning_rate": [0.03, 0.06, 0.1],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": [0.5, 1.0, 5.0],
        },
        "lightgbm": {
            "n_estimators": [400, 1000, 2000],
            "num_leaves": [31, 63, 127],
            "learning_rate": [0.02, 0.05, 0.1],
            "min_child_samples": [20, 50, 100],
            "subsample": [0.7, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
            "reg_lambda": [0.0, 1.0, 5.0],
        },
    },
    "gbdt_early_stopping_rounds": 100,
    "shap_max_frauds": 400,
    "shap_legit_sample": 1000,
}


@dataclass
class Config:
    raw: dict = field(default_factory=lambda: dict(DEFAULTS))

    def __post_init__(self):
        # deep-merge file values over defaults (one level for nested dicts)
        base = DEFAULTS
        merged = dict(base)
        for k, v in (self.raw or {}).items():
            if isinstance(v, dict) and isinstance(base.get(k), dict):
                m = dict(base[k])
                m.update(v)
                merged[k] = m
            else:
                merged[k] = v
        self.raw = merged

    @property
    def seed(self) -> int:
        return int(self.raw["seed"])

    @property
    def costs(self) -> dict:
        return self.raw["costs"]

    def get(self, key, default=None):
        return self.raw.get(key, default)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        return Config()
    p = Path(path)
    if not p.exists():
        return Config()
    raw = yaml.safe_load(p.read_text()) or {}
    # search_spaces values may contain None (YAML null) - yaml handles that natively.
    return Config(raw=raw)


def fast_config(cfg: Config) -> Config:
    """Reduced-budget config for CI/fixtures (same code paths, less compute)."""
    raw = json_deepcopy(cfg.raw)
    raw["cv_repeats"] = 1
    raw["cv_folds"] = 3
    raw["tune_trials"] = 2
    raw["tune_folds"] = 2
    raw["bootstrap_resamples"] = 200
    raw["default_params"] = {
        "logistic": {"C": 1.0, "max_iter": 300},
        "random_forest": {"n_estimators": 40, "max_depth": 8, "min_samples_leaf": 1, "max_features": "sqrt"},
        "xgboost": {"n_estimators": 60, "max_depth": 4, "learning_rate": 0.1,
             "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0},
        "lightgbm": {"n_estimators": 60, "num_leaves": 31, "learning_rate": 0.1,
              "min_child_samples": 20, "subsample": 0.9, "colsample_bytree": 0.9, "reg_lambda": 1.0},
    }
    return Config(raw=raw)


def json_deepcopy(obj):
    import copy

    return copy.deepcopy(obj)
