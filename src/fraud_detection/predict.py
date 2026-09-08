"""
Real-time and batch fraud inference engine with calibrated risk tiers.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import json
import joblib
import numpy as np
import pandas as pd

from .preprocessing import FraudDataPreprocessor


class FraudPredictor:
    """
    High-performance fraud inference engine.
    Applies the production pipeline, calculates calibrated fraud probabilities,
    and assigns actionable risk tiers.
    """

    RISK_TIERS = {
        "LOW": {"color": "#10B981", "action": "APPROVE", "description": "Normal transaction activity"},
        "MEDIUM": {"color": "#F59E0B", "action": "STEP_UP_AUTH", "description": "Elevated anomaly, trigger 2FA"},
        "HIGH": {"color": "#EF4444", "action": "MANUAL_REVIEW", "description": "High probability fraud, route to analyst"},
        "CRITICAL": {"color": "#991B1B", "action": "IMMEDIATE_BLOCK", "description": "Severe fraud pattern detected, decline and freeze card"},
    }

    def __init__(
        self,
        model_path: Union[str, Path] = "artifacts/model.joblib",
        scaler_path: Union[str, Path] = "artifacts/scaler.joblib",
        metrics_path: Optional[Union[str, Path]] = "artifacts/metrics.json",
        default_threshold: Optional[float] = None,
    ):
        self.model_path = Path(model_path)
        self.scaler_path = Path(scaler_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Trained model not found at {self.model_path}. Please train the model first."
            )
        if not self.scaler_path.exists():
            raise FileNotFoundError(
                f"Preprocessor not found at {self.scaler_path}. Please train the model first."
            )

        self.model = joblib.load(self.model_path)
        self.preprocessor = FraudDataPreprocessor.load(self.scaler_path)

        # Load optimal threshold if available
        self.threshold = default_threshold
        if self.threshold is None and metrics_path and Path(metrics_path).exists():
            try:
                with open(metrics_path) as f:
                    metrics = json.load(f)
                    self.threshold = float(metrics.get("optimal_threshold", 0.5))
            except Exception:
                self.threshold = 0.5
        elif self.threshold is None:
            self.threshold = 0.5

    def _determine_risk_tier(self, probability: float) -> str:
        """Categorize continuous probability into actionable operational risk tiers."""
        if probability >= 0.80:
            return "CRITICAL"
        elif probability >= self.threshold:
            return "HIGH"
        elif probability >= max(0.10, self.threshold * 0.4):
            return "MEDIUM"
        return "LOW"

    def predict_single(
        self,
        transaction: Union[Dict[str, float], pd.Series, pd.DataFrame],
        custom_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Run inference on a single transaction.

        Args:
            transaction: Feature dictionary or row.
            custom_threshold: Optional threshold override.

        Returns:
            dict with probability, decision, tier, and recommended action.
        """
        threshold = custom_threshold if custom_threshold is not None else self.threshold

        # Transform features
        X_mat = self.preprocessor.transform(transaction)

        # Predict probability
        if hasattr(self.model, "predict_proba"):
            prob = float(self.model.predict_proba(X_mat)[0, 1])
        else:
            dfunc = float(self.model.decision_function(X_mat)[0])
            prob = float(1 / (1 + np.exp(-dfunc)))

        is_fraud = bool(prob >= threshold)
        tier = self._determine_risk_tier(prob)
        tier_info = self.RISK_TIERS[tier]

        return {
            "fraud_probability": round(prob, 4),
            "fraud_percentage": round(prob * 100, 2),
            "is_fraud": is_fraud,
            "decision": "DECLINE" if is_fraud else "APPROVE",
            "risk_tier": tier,
            "recommended_action": tier_info["action"],
            "tier_description": tier_info["description"],
            "threshold_used": round(threshold, 2),
        }

    def predict_batch(
        self,
        df: pd.DataFrame,
        custom_threshold: Optional[float] = None,
    ) -> pd.DataFrame:
        """
        Run batch inference across an entire DataFrame of transactions.

        Args:
            df: DataFrame containing required transaction columns.
            custom_threshold: Optional threshold override.

        Returns:
            pd.DataFrame: Original DataFrame enriched with risk metrics.
        """
        threshold = custom_threshold if custom_threshold is not None else self.threshold
        X_mat = self.preprocessor.transform(df)

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_mat)[:, 1]
        else:
            dfunc = self.model.decision_function(X_mat)
            probs = 1 / (1 + np.exp(-dfunc))

        results_df = df.copy()
        results_df["fraud_probability"] = np.round(probs, 4)
        results_df["risk_percentage"] = np.round(probs * 100, 2)
        results_df["is_fraud_predicted"] = (probs >= threshold).astype(int)
        results_df["risk_tier"] = [self._determine_risk_tier(p) for p in probs]
        results_df["recommended_action"] = [self.RISK_TIERS[t]["action"] for t in results_df["risk_tier"]]

        return results_df
