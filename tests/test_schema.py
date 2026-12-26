"""Schema gate: errors must name the problem, never a deep KeyError."""

import numpy as np
import pytest

from credit_fraud.data import EXPECTED_COLUMNS, validate_schema
from tests.fixtures import small_frame


def test_valid_synthetic_passes():
    validate_schema(small_frame(500))  # no raise


def test_missing_column_named():
    df = small_frame(500).drop(columns=["V7"])
    with pytest.raises(ValueError, match="V7"):
        validate_schema(df)


def test_extra_column_named():
    df = small_frame(500)
    df["MerchantName"] = "x"
    with pytest.raises(ValueError, match="MerchantName"):
        validate_schema(df)


def test_bad_class_values_named():
    df = small_frame(500)
    df.loc[df.index[0], "Class"] = 2
    with pytest.raises(ValueError, match="Class"):
        validate_schema(df)


def test_nulls_named():
    df = small_frame(500)
    df.loc[df.index[0], "Amount"] = np.nan
    with pytest.raises(ValueError, match="Amount"):
        validate_schema(df)


def test_negative_amount_named():
    df = small_frame(500)
    df.loc[df.index[0], "Amount"] = -1.0
    with pytest.raises(ValueError, match="Amount"):
        validate_schema(df)


def test_columns_exact_order_contract():
    assert EXPECTED_COLUMNS[:2] == ["Time", "V1"]
    assert EXPECTED_COLUMNS[-2:] == ["Amount", "Class"]
    assert len(EXPECTED_COLUMNS) == 31
