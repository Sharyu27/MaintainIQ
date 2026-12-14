"""Reusable preprocessing and feature engineering utilities for MaintainIQ."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Project paths (relative to project root)
RAW_DATA_PATH = Path("data/raw/ai4i2020.csv")
PROCESSED_DIR = Path("data/processed")

# Approved predictive features and target
CATEGORICAL_FEATURES = ["Type"]
NUMERICAL_FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
ENGINEERED_FEATURES = [
    "Temperature Difference [K]",
    "Power [W]",
]
FEATURE_COLS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COL = "Machine failure"
DROP_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


class DomainFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add deterministic domain-specific features without modifying raw data.

    Features added when ``include_engineered=True``:
    - Temperature Difference [K] = Process temperature [K] - Air temperature [K]
    - Power [W] = Torque [Nm] * (2 * pi * Rotational speed [rpm] / 60)
    """

    def __init__(self, include_engineered: bool = True):
        self.include_engineered = include_engineered

    def fit(self, X: pd.DataFrame, y=None):
        """Stateless transformer; records input column names for Scikit-learn."""
        self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of X with engineered features appended if enabled."""
        X_out = X.copy()
        if self.include_engineered:
            X_out["Temperature Difference [K]"] = (
                X_out["Process temperature [K]"] - X_out["Air temperature [K]"]
            )
            angular_velocity_rad_s = (2.0 * np.pi * X_out["Rotational speed [rpm]"]) / 60.0
            X_out["Power [W]"] = X_out["Torque [Nm]"] * angular_velocity_rad_s
        return X_out

    def get_feature_names_out(self, input_features=None):
        """Return output feature names for downstream ColumnTransformer."""
        base = list(self.feature_names_in_) if input_features is None else list(input_features)
        if self.include_engineered:
            return np.asarray(base + ENGINEERED_FEATURES, dtype=object)
        return np.asarray(base, dtype=object)


def build_preprocessor(
    include_engineered: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Build a model-agnostic Scikit-learn preprocessing pipeline.

    Parameters
    ----------
    include_engineered : bool, default=True
        Whether to add Temperature Difference [K] and Power [W].
    scale_numeric : bool, default=True
        Whether to apply StandardScaler to numerical features.
        Set True for linear/distance-based models, False for tree-based models.
    """
    num_cols = NUMERICAL_FEATURES + (ENGINEERED_FEATURES if include_engineered else [])
    num_transformer = StandardScaler() if scale_numeric else "passthrough"

    column_transformer = ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineering", DomainFeatureEngineer(include_engineered=include_engineered)),
            ("encoding_and_scaling", column_transformer),
        ]
    )


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the original AI4I 2020 dataset from CSV (read-only)."""
    return pd.read_csv(path)


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Select only the 6 approved predictive features and target column."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].copy()
    return X, y


def make_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """Perform an 80:20 stratified train-test split."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )


def save_raw_splits(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    output_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Save reproducible raw train/test feature splits and targets to CSV."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = {
        "X_train_raw": output_dir / "X_train_raw.csv",
        "X_test_raw": output_dir / "X_test_raw.csv",
        "y_train": output_dir / "y_train.csv",
        "y_test": output_dir / "y_test.csv",
    }

    X_train.to_csv(paths["X_train_raw"], index=False)
    X_test.to_csv(paths["X_test_raw"], index=False)
    y_train.to_frame(name=TARGET_COL).to_csv(paths["y_train"], index=False)
    y_test.to_frame(name=TARGET_COL).to_csv(paths["y_test"], index=False)

    return paths
