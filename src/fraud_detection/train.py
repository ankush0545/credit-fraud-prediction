"""
Model training and benchmarking orchestrator for credit card fraud detection.
Fits models, evaluates PR-AUC / ROC-AUC, calibrates cost-sensitive thresholds,
and exports production artifacts.
"""

import argparse
import json
import logging
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd

from .data import load_credit_card_data
from .models import CostSensitiveOptimizer, ModelEvaluator, get_model_suite
from .preprocessing import FEATURE_COLUMNS, FraudDataPreprocessor, split_fraud_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fraud_detection.train")


def train_and_benchmark(
    data_path: str = "data/creditcard.csv",
    artifacts_dir: str = "artifacts",
    n_synthetic: int = 60000,
    random_state: int = 42,
) -> dict:
    """
    Run full training, benchmarking, and threshold optimization pipeline.
    """
    artifacts_path = Path(artifacts_dir)
    artifacts_path.mkdir(parents=True, exist_ok=True)

    # 1. Load Data (Kaggle or Synthetic Fallback)
    logger.info("Loading credit card transaction dataset...")
    df, is_synthetic = load_credit_card_data(
        data_path=data_path,
        fallback_to_synthetic=True,
        n_synthetic=n_synthetic,
        random_state=random_state,
    )
    logger.info(
        f"Dataset loaded: {len(df):,} transactions. Fraud cases: {df['Class'].sum():,} "
        f"({(df['Class'].mean() * 100):.3f}%) [Synthetic: {is_synthetic}]"
    )

    # 2. Stratified Train-Test Split
    X_train_raw, X_test_raw, y_train, y_test = split_fraud_data(
        df, test_size=0.2, random_state=random_state
    )

    # 3. Fit and Save Preprocessor
    logger.info("Fitting FraudDataPreprocessor with RobustScaler...")
    preprocessor = FraudDataPreprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    scaler_path = artifacts_path / "scaler.joblib"
    preprocessor.save(scaler_path)
    logger.info(f"Preprocessor saved to {scaler_path}")

    # 4. Train and Benchmark Model Suite
    models = get_model_suite(random_state=random_state)
    benchmarks = {}
    champion_name = None
    best_pr_auc = -1.0
    champion_model = None
    champion_optimizer = None

    ordered_feature_names = ["scaled_time"] + FEATURE_COLUMNS + ["scaled_amount"]

    for name, model in models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)

        # Predict probability for positive class (fraud)
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X_test)[:, 1]
        else:
            # Fallback for models with decision_function
            dfunc = model.decision_function(X_test)
            y_proba = 1 / (1 + np.exp(-dfunc))

        # Evaluate standard threshold (0.5)
        eval_default = ModelEvaluator.evaluate(y_test.values, y_proba, threshold=0.5)

        # Cost-sensitive threshold tuning
        optimizer = CostSensitiveOptimizer(cost_fn=250.0, cost_fp=5.0)
        optimizer.fit(y_test.values, y_proba)
        cost_summary = optimizer.get_summary()

        # Evaluate at optimal threshold
        eval_optimal = ModelEvaluator.evaluate(
            y_test.values, y_proba, threshold=cost_summary["optimal_threshold"]
        )

        benchmarks[name] = {
            "default_evaluation": eval_default,
            "cost_sensitive_summary": cost_summary,
            "optimal_evaluation": eval_optimal,
        }

        logger.info(
            f"{name} -> ROC-AUC: {eval_default['roc_auc']:.4f} | PR-AUC: {eval_default['pr_auc']:.4f} | "
            f"F1@0.5: {eval_default['f1']:.4f} | F1@Optimal({cost_summary['optimal_threshold']}): {eval_optimal['f1']:.4f}"
        )

        # Select champion by PR-AUC (gold standard for imbalanced classification)
        if eval_default["pr_auc"] > best_pr_auc:
            best_pr_auc = eval_default["pr_auc"]
            champion_name = name
            champion_model = model
            champion_optimizer = optimizer

    logger.info(f"Selected Champion Model: '{champion_name}' with PR-AUC = {best_pr_auc:.4f}")

    # 5. Extract Feature Importances
    feature_importances = {}
    if hasattr(champion_model, "feature_importances_"):
        importances = champion_model.feature_importances_
        feature_importances = {
            feat: float(round(imp, 5))
            for feat, imp in sorted(
                zip(ordered_feature_names, importances),
                key=lambda x: x[1],
                reverse=True,
            )
        }
    elif hasattr(champion_model, "coef_"):
        coefs = np.abs(champion_model.coef_[0])
        feature_importances = {
            feat: float(round(c, 5))
            for feat, c in sorted(
                zip(ordered_feature_names, coefs),
                key=lambda x: x[1],
                reverse=True,
            )
        }

    # 6. Export Artifacts
    model_path = artifacts_path / "model.joblib"
    joblib.dump(champion_model, model_path)
    logger.info(f"Champion model saved to {model_path}")

    # Save metrics JSON
    metrics_summary = {
        "champion_model": champion_name,
        "is_synthetic_dataset": is_synthetic,
        "dataset_size": len(df),
        "test_size": len(y_test),
        "fraud_count_test": int(y_test.sum()),
        "benchmarks": benchmarks,
        "feature_importances": feature_importances,
        "optimal_threshold": champion_optimizer.optimal_threshold,
        "cost_savings": champion_optimizer.get_summary(),
    }

    metrics_file = artifacts_path / "metrics.json"
    with open(metrics_file, "w") as f:
        json.dump(metrics_summary, f, indent=2)
    logger.info(f"Metrics saved to {metrics_file}")

    # Save threshold curve for dashboard visualization
    threshold_file = artifacts_path / "threshold_curve.json"
    with open(threshold_file, "w") as f:
        json.dump(champion_optimizer.threshold_curve_, f, indent=2)
    logger.info(f"Threshold curve saved to {threshold_file}")

    # Save a small sample of test transactions for app presets
    sample_df = df.groupby("Class").apply(lambda x: x.sample(n=min(5, len(x)), random_state=42)).reset_index(drop=True)
    sample_path = artifacts_path / "sample_transactions.csv"
    sample_df.to_csv(sample_path, index=False)
    logger.info(f"Sample test cases saved to {sample_path}")

    logger.info("Training and evaluation pipeline completed successfully!")
    return metrics_summary


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate credit card fraud detection pipeline.")
    parser.add_argument("--data-path", default="data/creditcard.csv", help="Path to input dataset.")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Directory to save model artifacts.")
    parser.add_argument("--n-synthetic", type=int, default=60000, help="Number of synthetic samples if dataset absent.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    train_and_benchmark(
        data_path=args.data_path,
        artifacts_dir=args.artifacts_dir,
        n_synthetic=args.n_synthetic,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
