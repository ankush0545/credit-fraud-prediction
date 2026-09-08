"""
Data preprocessing, robust scaling, and stratified splitting for imbalanced fraud datasets.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

FEATURE_COLUMNS = [f"V{i}" for i in range(1, 29)]
SCALED_COLUMNS = ["Time", "Amount"]
ALL_FEATURES = ["Time"] + FEATURE_COLUMNS + ["Amount"]


class FraudDataPreprocessor:
    """
    Robust data preprocessor tailored for credit card fraud data.
    - Scales skewed 'Time' and 'Amount' features using RobustScaler (resilient to outliers).
    - Preserves PCA-transformed features V1-V28 in their calibrated coordinate space.
    - Ensures feature ordering and column consistency between training and inference.
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.is_fitted = False
        self.feature_names = ALL_FEATURES

    def fit(self, X: pd.DataFrame) -> "FraudDataPreprocessor":
        """
        Fit the RobustScaler on 'Time' and 'Amount'.

        Args:
            X: Training features DataFrame.

        Returns:
            self: Fitted preprocessor.
        """
        for col in SCALED_COLUMNS:
            if col not in X.columns:
                raise ValueError(f"Required column '{col}' missing from DataFrame.")

        self.scaler.fit(X[SCALED_COLUMNS])
        self.is_fitted = True
        return self

    def transform(self, X: Union[pd.DataFrame, Dict[str, float]]) -> np.ndarray:
        """
        Transform features by robustly scaling 'Time' and 'Amount' while preserving V1-V28.

        Args:
            X: Input DataFrame or dictionary of transaction features.

        Returns:
            np.ndarray: Transformed 2D numpy array ready for model inference.
        """
        if not self.is_fitted:
            raise RuntimeError("FraudDataPreprocessor must be fitted before calling transform.")

        if isinstance(X, dict):
            X = pd.DataFrame([X])
        elif isinstance(X, pd.Series):
            X = X.to_frame().T
        else:
            X = X.copy()

        # Verify all features exist
        missing = [col for col in self.feature_names if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required features in input: {missing}")

        # Ensure consistent column ordering
        X_ordered = X[self.feature_names].copy()

        # Transform scaled columns
        scaled_vals = self.scaler.transform(X_ordered[SCALED_COLUMNS])
        X_ordered["scaled_time"] = scaled_vals[:, 0]
        X_ordered["scaled_amount"] = scaled_vals[:, 1]

        # Assemble final matrix: scaled_time, V1..V28, scaled_amount
        ordered_cols = ["scaled_time"] + FEATURE_COLUMNS + ["scaled_amount"]
        return X_ordered[ordered_cols].to_numpy()

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        Fit preprocessor and transform features in a single step.
        """
        return self.fit(X).transform(X)

    def save(self, filepath: Union[str, Path]) -> None:
        """
        Save the fitted preprocessor to disk.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, filepath: Union[str, Path]) -> "FraudDataPreprocessor":
        """
        Load a fitted preprocessor from disk.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Preprocessor file not found at: {path}")
        return joblib.load(path)


def split_fraud_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Perform stratified train-test split preserving the critical fraud class ratio.

    Args:
        df: Full dataset with features and 'Class'.
        test_size: Proportion of dataset allocated to test set.
        random_state: Random state for reproducibility.

    Returns:
        X_train, X_test, y_train, y_test
    """
    if "Class" not in df.columns:
        raise ValueError("DataFrame must contain 'Class' column for splitting.")

    X = df.drop(columns=["Class"])
    y = df["Class"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    return X_train, X_test, y_train, y_test
