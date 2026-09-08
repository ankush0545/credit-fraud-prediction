"""
Unit tests for preprocessing, cost-sensitive optimization, evaluation, and inference.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.fraud_detection.data import generate_synthetic_credit_data
from src.fraud_detection.models import CostSensitiveOptimizer, ModelEvaluator
from src.fraud_detection.preprocessing import FraudDataPreprocessor


def test_preprocessor_fit_transform():
    """Verify FraudDataPreprocessor scales Amount/Time and preserves matrix dimensions."""
    df = generate_synthetic_credit_data(n_samples=500, random_state=42)
    X = df.drop(columns=["Class"])

    preprocessor = FraudDataPreprocessor()
    X_transformed = preprocessor.fit_transform(X)

    # 30 columns total: scaled_time, V1..V28, scaled_amount
    assert X_transformed.shape == (500, 30)
    assert preprocessor.is_fitted is True


def test_preprocessor_serialization(tmp_path: Path):
    """Test saving and loading the preprocessor preserves transformation accuracy."""
    df = generate_synthetic_credit_data(n_samples=200, random_state=42)
    X = df.drop(columns=["Class"])

    preprocessor = FraudDataPreprocessor()
    X_orig = preprocessor.fit_transform(X)

    save_path = tmp_path / "scaler.joblib"
    preprocessor.save(save_path)

    loaded_preprocessor = FraudDataPreprocessor.load(save_path)
    X_loaded = loaded_preprocessor.transform(X)

    np.testing.assert_allclose(X_orig, X_loaded, rtol=1e-5)


def test_cost_sensitive_optimizer():
    """Test cost-sensitive threshold search operates within [0.01, 0.99] bounds."""
    rng = np.random.default_rng(42)
    y_true = np.zeros(1000, dtype=int)
    y_true[:20] = 1  # 20 fraud cases

    # Simulated probabilities with good separation
    y_proba = rng.uniform(0.0, 0.2, size=1000)
    y_proba[:20] = rng.uniform(0.6, 0.95, size=20)

    optimizer = CostSensitiveOptimizer(cost_fn=250.0, cost_fp=5.0)
    optimizer.fit(y_true, y_proba)
    summary = optimizer.get_summary()

    assert 0.01 <= summary["optimal_threshold"] <= 0.99
    assert summary["optimal_cost"] <= summary["zero_system_cost"]
    assert summary["savings_vs_zero_detection"] >= 0


def test_model_evaluator_metrics():
    """Test ModelEvaluator outputs all required performance keys."""
    y_true = np.array([0, 0, 0, 1, 1])
    y_proba = np.array([0.1, 0.2, 0.3, 0.8, 0.9])

    metrics = ModelEvaluator.evaluate(y_true, y_proba, threshold=0.5)

    assert "accuracy" in metrics
    assert "precision" in metrics
    assert "recall" in metrics
    assert "f1" in metrics
    assert "roc_auc" in metrics
    assert "pr_auc" in metrics
    assert metrics["accuracy"] == 1.0
    assert metrics["f1"] == 1.0


def test_fraud_predictor_single():
    """Test real-time inference on a single transaction with risk tiering."""
    from src.fraud_detection.predict import FraudPredictor

    predictor = FraudPredictor()
    sample_df = generate_synthetic_credit_data(n_samples=1, random_state=42)
    sample_tx = sample_df.drop(columns=["Class"]).iloc[0].to_dict()

    result = predictor.predict_single(sample_tx)

    assert "fraud_probability" in result
    assert "decision" in result
    assert "risk_tier" in result
    assert "recommended_action" in result
    assert 0.0 <= result["fraud_probability"] <= 1.0
    assert result["decision"] in ["APPROVE", "DECLINE"]
    assert result["risk_tier"] in ["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    assert result["recommended_action"] in ["APPROVE", "STEP_UP_AUTH", "MANUAL_REVIEW", "IMMEDIATE_BLOCK"]


def test_fraud_predictor_batch():
    """Test batch transaction inference and enriched column structure."""
    from src.fraud_detection.predict import FraudPredictor

    predictor = FraudPredictor()
    sample_df = generate_synthetic_credit_data(n_samples=25, random_state=42).drop(columns=["Class"])

    batch_res = predictor.predict_batch(sample_df)

    expected_cols = [
        "fraud_probability",
        "risk_percentage",
        "is_fraud_predicted",
        "risk_tier",
        "recommended_action",
    ]
    for col in expected_cols:
        assert col in batch_res.columns

    assert len(batch_res) == 25
    assert (batch_res["fraud_probability"] >= 0.0).all() and (batch_res["fraud_probability"] <= 1.0).all()


def test_fraud_predictor_custom_threshold():
    """Test dynamic threshold override affects classification decision."""
    from src.fraud_detection.predict import FraudPredictor

    predictor = FraudPredictor()
    df = generate_synthetic_credit_data(n_samples=50, random_state=42)
    fraud_tx = df[df["Class"] == 1].drop(columns=["Class"]).iloc[0].to_dict()

    # Low threshold should flag as fraud
    strict_res = predictor.predict_single(fraud_tx, custom_threshold=0.20)
    assert strict_res["is_fraud"] is True
    assert strict_res["decision"] == "DECLINE"

    # Permissive threshold above transaction probability should approve
    permissive_res = predictor.predict_single(fraud_tx, custom_threshold=0.50)
    assert permissive_res["is_fraud"] is False
    assert permissive_res["decision"] == "APPROVE"


