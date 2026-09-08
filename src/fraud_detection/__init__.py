"""
Credit Card Fraud Detection Package
===================================
A production-grade machine learning system for real-time transaction fraud scoring,
class imbalance handling, and cost-sensitive threshold calibration.
"""

__version__ = "1.0.0"
__author__ = "Ankush Pal"

from .data import load_credit_card_data, generate_synthetic_credit_data
from .preprocessing import FraudDataPreprocessor
from .models import ModelEvaluator, CostSensitiveOptimizer
from .predict import FraudPredictor

__all__ = [
    "load_credit_card_data",
    "generate_synthetic_credit_data",
    "FraudDataPreprocessor",
    "ModelEvaluator",
    "CostSensitiveOptimizer",
    "FraudPredictor",
]
