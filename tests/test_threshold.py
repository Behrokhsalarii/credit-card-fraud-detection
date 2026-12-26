"""Threshold provenance: OOF-sourced, capacity-constrained, never test-fit."""

import numpy as np

from credit_fraud.config import load_config
from credit_fraud.threshold import choose_threshold_oof
from tests.fixtures import small_frame


def _synthetic_oof(n=8000):
    df = small_frame(n)
    y = df["Class"].to_numpy()
    rng = np.random.default_rng(0)
    p = rng.beta(0.6, 30, n) + y * rng.uniform(0.05, 0.4, n)
    p = np.clip(p, 0, 1)
    return y, p, df["Amount"].to_numpy(np.float64)


def test_threshold_source_is_oof():
    cfg = load_config("config/config.yaml")
    y, p, amt = _synthetic_oof()
    out = choose_threshold_oof(y, p, amt, cfg.costs)
    assert out["threshold_source"] == "oof_validation"
    assert 0.0 < out["threshold"] < 1.0
    assert out["at_chosen_threshold"]["alerts_per_10k"] <= cfg.costs["capacity_alerts_per_10k"] + 1e-9


def test_capacity_constraint_binds_when_tight():
    cfg = load_config("config/config.yaml")
    y, p, amt = _synthetic_oof()
    tight = dict(cfg.costs, capacity_alerts_per_10k=5.0)
    out = choose_threshold_oof(y, p, amt, tight)
    assert out["at_chosen_threshold"]["alerts_per_10k"] <= 5.0 + 1e-9


def test_sensitivity_table_complete():
    cfg = load_config("config/config.yaml")
    y, p, amt = _synthetic_oof(4000)
    out = choose_threshold_oof(y, p, amt, cfg.costs)
    exp = len(cfg.costs["sensitivity_fp_costs"]) * len(cfg.costs["sensitivity_fn_multipliers"])
    assert len(out["sensitivity"]) == exp
    for row in out["sensitivity"]:
        assert 0.0 < row["threshold"] < 1.0


def test_max_f1_is_reference_not_chosen():
    cfg = load_config("config/config.yaml")
    y, p, amt = _synthetic_oof()
    out = choose_threshold_oof(y, p, amt, cfg.costs)
    # reference must be present and labelled as such
    assert "max_f1_reference" in out
    assert out["max_f1_reference"]["note"].startswith("reference point only")
