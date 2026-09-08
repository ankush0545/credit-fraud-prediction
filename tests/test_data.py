"""
Unit tests for data generation, validation, and splitting.
"""

import pandas as pd
import pytest

from src.fraud_detection.data import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    generate_synthetic_credit_data,
    validate_credit_data,
)
from src.fraud_detection.preprocessing import split_fraud_data


def test_synthetic_data_schema():
    """Verify synthetic dataset matches Kaggle credit card schema and size."""
    df = generate_synthetic_credit_data(n_samples=2000, fraud_ratio=0.01, random_state=42)
    assert len(df) == 2000
    assert list(df.columns) == ALL_COLUMNS
    assert df["Class"].isin([0, 1]).all()
    assert df["Class"].sum() == 20
    assert (df["Amount"] >= 0).all()
    assert (df["Time"] >= 0).all()


def test_validate_credit_data_success():
    """Test validation succeeds on well-formed data."""
    df = generate_synthetic_credit_data(n_samples=500, random_state=42)
    assert validate_credit_data(df) is True


def test_validate_credit_data_missing_column():
    """Test validation fails when a required feature is missing."""
    df = generate_synthetic_credit_data(n_samples=100, random_state=42)
    df_missing = df.drop(columns=["V14"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_credit_data(df_missing)


def test_validate_credit_data_nulls():
    """Test validation fails when null values exist."""
    df = generate_synthetic_credit_data(n_samples=100, random_state=42)
    df.loc[0, "Amount"] = None
    with pytest.raises(ValueError, match="Null values detected"):
        validate_credit_data(df)


def test_stratified_split_preserves_ratio():
    """Test stratified split maintains class ratio across train and test sets."""
    df = generate_synthetic_credit_data(n_samples=5000, fraud_ratio=0.02, random_state=42)
    X_train, X_test, y_train, y_test = split_fraud_data(df, test_size=0.2, random_state=42)

    total_ratio = df["Class"].mean()
    train_ratio = y_train.mean()
    test_ratio = y_test.mean()

    assert abs(train_ratio - total_ratio) < 0.005
    assert abs(test_ratio - total_ratio) < 0.005
    assert len(X_train) == 4000
    assert len(X_test) == 1000
