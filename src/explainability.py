"""Reusable SHAP explainability helpers for MaintainIQ."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline

DEFAULT_MODEL_PATH = Path("models/best_model.joblib")
DEFAULT_THRESHOLD = 0.39


def load_model_pipeline(model_path: Path = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load the saved Scikit-learn Pipeline without retraining."""
    return joblib.load(Path(model_path))


def transform_with_names(pipeline: Pipeline, X: pd.DataFrame) -> pd.DataFrame:
    """Transform raw 6-column input features using the fitted preprocessor and preserve names."""
    preprocessor = pipeline.named_steps["preprocessor"]
    X_transformed = preprocessor.transform(X)
    feature_names = list(
        preprocessor.named_steps["encoding_and_scaling"].get_feature_names_out()
    )
    return pd.DataFrame(X_transformed, columns=feature_names, index=X.index)


def build_tree_explainer(pipeline: Pipeline) -> shap.TreeExplainer:
    """Create a SHAP TreeExplainer around the fitted RandomForestClassifier."""
    classifier = pipeline.named_steps["classifier"]
    return shap.TreeExplainer(classifier)


def compute_class1_shap(
    pipeline: Pipeline,
    X: pd.DataFrame,
    explainer: shap.TreeExplainer | None = None,
) -> tuple[shap.Explanation, pd.DataFrame]:
    """Compute class-1 (Machine failure) SHAP Explanation and transformed feature DataFrame."""
    if explainer is None:
        explainer = build_tree_explainer(pipeline)

    X_transformed_df = transform_with_names(pipeline, X)
    shap_exp = explainer(X_transformed_df)

    # For binary classifiers, shap_exp has shape (n_samples, n_features, 2).
    # Slice index 1 to explain positive-class (Machine failure = 1) probability shifts.
    if shap_exp.values.ndim == 3:
        shap_exp_class1 = shap_exp[:, :, 1]
    else:
        shap_exp_class1 = shap_exp

    return shap_exp_class1, X_transformed_df


def explain_single_prediction(
    pipeline: Pipeline,
    X_row: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
    explainer: shap.TreeExplainer | None = None,
) -> dict[str, Any]:
    """Explain an individual prediction (1-row DataFrame) using class-1 SHAP values."""
    if len(X_row) != 1:
        raise ValueError(f"Expected a 1-row DataFrame, got {len(X_row)} rows.")

    shap_exp_class1, X_transformed_df = compute_class1_shap(
        pipeline, X_row, explainer=explainer
    )
    row_exp = shap_exp_class1[0]

    prob_failure = float(pipeline.predict_proba(X_row)[0, 1])
    pred_label = int(prob_failure >= threshold)
    base_value = float(row_exp.base_values)
    shap_vals = np.asarray(row_exp.values, dtype=float)

    contrib_df = pd.DataFrame(
        {
            "Feature": X_transformed_df.columns,
            "Feature Value": X_transformed_df.iloc[0].values,
            "SHAP Value": shap_vals,
            "Abs SHAP": np.abs(shap_vals),
        }
    ).sort_values("Abs SHAP", ascending=False)

    return {
        "probability": prob_failure,
        "prediction": pred_label,
        "threshold": float(threshold),
        "base_value": base_value,
        "shap_sum_check": float(base_value + shap_vals.sum()),
        "explanation": row_exp,
        "contributions": contrib_df.reset_index(drop=True),
    }
