"""
Model architectures, evaluation metrics, and cost-sensitive threshold optimization
specifically designed for highly imbalanced fraud detection.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def get_model_suite(random_state: int = 42) -> Dict[str, Any]:
    """
    Get a dictionary of competitive classification models pre-configured with
    imbalance-aware weighting for fraud detection.
    """
    return {
        "Logistic Regression (Baseline)": LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        ),
        "Random Forest (Balanced)": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            max_depth=12,
            min_samples_split=5,
            random_state=random_state,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=100,
            class_weight="balanced",
            random_state=random_state,
        ),
    }


class CostSensitiveOptimizer:
    """
    Cost-sensitive threshold optimizer for financial fraud systems.

    In financial transactions:
    - False Negative (FN): Undetected fraud incurs full financial loss + chargeback penalty (~$250).
    - False Positive (FP): Legitimate transaction falsely flagged/declined incurs customer friction (~$5).
    - True Negative (TN) & True Positive (TP): Cost is $0 (or fraud prevented).

    Cost Function:
        Total Cost = (FN * cost_fn) + (FP * cost_fp)
    """

    def __init__(self, cost_fn: float = 250.0, cost_fp: float = 5.0):
        self.cost_fn = cost_fn
        self.cost_fp = cost_fp
        self.optimal_threshold = 0.5
        self.optimal_cost = float("inf")
        self.default_cost = float("inf")
        self.threshold_curve_: List[Dict[str, float]] = []

    def fit(self, y_true: np.ndarray, y_proba: np.ndarray) -> "CostSensitiveOptimizer":
        """
        Sweep decision thresholds from 0.01 to 0.99 and determine the optimal
        cost-minimizing threshold.
        """
        thresholds = np.linspace(0.01, 0.99, 99)
        best_cost = float("inf")
        best_thresh = 0.5
        curve = []

        total_positives = int(np.sum(y_true == 1))
        # Baseline cost with zero detection system (all frauds missed)
        self.zero_system_cost = total_positives * self.cost_fn

        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

            total_cost = (fn * self.cost_fn) + (fp * self.cost_fp)
            prec = precision_score(y_true, y_pred, zero_division=0)
            rec = recall_score(y_true, y_pred, zero_division=0)
            f1 = f1_score(y_true, y_pred, zero_division=0)

            curve.append({
                "threshold": float(round(thresh, 2)),
                "cost": float(total_cost),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "precision": float(round(prec, 4)),
                "recall": float(round(rec, 4)),
                "f1": float(round(f1, 4)),
            })

            if total_cost < best_cost:
                best_cost = total_cost
                best_thresh = thresh

            if abs(thresh - 0.5) < 0.005:
                self.default_cost = total_cost

        self.optimal_threshold = float(round(best_thresh, 2))
        self.optimal_cost = float(best_cost)
        self.threshold_curve_ = curve
        return self

    def get_summary(self) -> Dict[str, Any]:
        """
        Return cost savings and summary metrics.
        """
        savings_vs_default = max(0.0, self.default_cost - self.optimal_cost)
        savings_vs_zero = max(0.0, self.zero_system_cost - self.optimal_cost)

        return {
            "optimal_threshold": self.optimal_threshold,
            "optimal_cost": self.optimal_cost,
            "default_cost_at_0_5": self.default_cost,
            "zero_system_cost": self.zero_system_cost,
            "savings_vs_default_threshold": savings_vs_default,
            "savings_vs_zero_detection": savings_vs_zero,
            "cost_fn": self.cost_fn,
            "cost_fp": self.cost_fp,
        }


class ModelEvaluator:
    """
    Comprehensive evaluation suite for imbalanced credit card fraud classification.
    """

    @staticmethod
    def evaluate(
        y_true: np.ndarray,
        y_proba: np.ndarray,
        threshold: float = 0.5,
    ) -> Dict[str, Any]:
        """
        Compute precision, recall, F1, ROC-AUC, PR-AUC, and confusion matrix.
        """
        y_pred = (y_proba >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

        roc_auc = roc_auc_score(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)

        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc),
            "pr_auc": float(pr_auc),
            "threshold_used": float(threshold),
            "confusion_matrix": {
                "true_negatives": int(tn),
                "false_positives": int(fp),
                "false_negatives": int(fn),
                "true_positives": int(tp),
            },
        }
