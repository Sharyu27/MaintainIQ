"""Reusable modeling, cross-validation, threshold tuning, and evaluation helpers for MaintainIQ."""

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

from src.preprocessing import PROCESSED_DIR, TARGET_COL, build_preprocessor

MODELS_DIR = Path("models")

CV_SCORING = {
    "accuracy": "accuracy",
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}


def load_processed_splits(
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Load the saved raw stratified train/test splits from Phase 3."""
    processed_dir = Path(processed_dir)
    X_train = pd.read_csv(processed_dir / "X_train_raw.csv")
    X_test = pd.read_csv(processed_dir / "X_test_raw.csv")
    y_train = pd.read_csv(processed_dir / "y_train.csv")[TARGET_COL]
    y_test = pd.read_csv(processed_dir / "y_test.csv")[TARGET_COL]
    return X_train, X_test, y_train, y_test


def make_cv_splitter(n_splits: int = 5, random_state: int = 42) -> StratifiedKFold:
    """Create the standardized StratifiedKFold splitter used across Phase 4."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def build_model_pipeline(
    estimator: Any,
    include_engineered: bool = True,
    scale_numeric: bool = True,
) -> Pipeline:
    """Combine Phase 3 preprocessing with a Scikit-learn classifier into one Pipeline."""
    preprocessor = build_preprocessor(
        include_engineered=include_engineered,
        scale_numeric=scale_numeric,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )


def evaluate_cv(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold | None = None,
) -> dict[str, float]:
    """Run stratified cross-validation and return mean and std for each metric."""
    if cv is None:
        cv = make_cv_splitter()

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=CV_SCORING,
        n_jobs=-1,
        error_score=0.0,
    )

    summary: dict[str, float] = {}
    for metric_name in CV_SCORING:
        vals = scores[f"test_{metric_name}"]
        summary[f"{metric_name}_mean"] = float(np.mean(vals))
        summary[f"{metric_name}_std"] = float(np.std(vals))
    return summary


def get_oof_probabilities(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv: StratifiedKFold | None = None,
) -> np.ndarray:
    """Generate out-of-fold positive-class probabilities on training data only."""
    if cv is None:
        cv = make_cv_splitter()
    probs = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )
    return probs[:, 1]


def evaluate_thresholds_oof(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate Precision, Recall, F1, FP, and FN across candidate probability thresholds."""
    if thresholds is None:
        thresholds = np.round(np.linspace(0.01, 0.99, 99), 2)

    rows = []
    y_arr = np.asarray(y_true)
    for thr in thresholds:
        y_pred = (y_prob >= thr).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": float(thr),
                "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
                "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
            }
        )
    return pd.DataFrame(rows)


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute final evaluation metrics and confusion matrix at a specified threshold."""
    y_arr = np.asarray(y_true)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_arr, y_pred, labels=[0, 1]).ravel()

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_arr, y_prob)),
        "roc_auc": float(roc_auc_score(y_arr, y_prob)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "classification_report": classification_report(
            y_arr, y_pred, target_names=["No Failure (0)", "Failure (1)"], zero_division=0
        ),
    }


def save_artifacts(
    best_pipeline: Pipeline,
    metrics_payload: dict[str, Any],
    models_dir: Path = MODELS_DIR,
) -> tuple[Path, Path]:
    """Save the complete fitted pipeline (.joblib) and experiment metrics (.json)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    model_path = models_dir / "best_model.joblib"
    metrics_path = models_dir / "metrics.json"

    joblib.dump(best_pipeline, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return model_path, metrics_path
