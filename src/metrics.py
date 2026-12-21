"""Regression and rounded-label classification metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MSE, RMSE, residual sample STD, and standard R-squared."""
    actual = np.asarray(y_true, dtype=np.float64).reshape(-1)
    predicted = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if actual.shape != predicted.shape or actual.size == 0:
        raise ValueError("y_true and y_pred must be nonempty arrays of the same size")
    residual = predicted - actual
    squared_error = residual**2
    mse = float(np.mean(squared_error))
    std = float(np.sqrt(np.sum(squared_error) / (actual.size - 1))) if actual.size > 1 else 0.0
    denominator = float(np.sum((actual - actual.mean()) ** 2))
    r2 = float(1.0 - np.sum(squared_error) / denominator) if denominator > 0 else float("nan")
    return {"MSE": mse, "RMSE": float(np.sqrt(mse)), "STD": std, "R2": r2}


def classification_metrics(
    y_true: np.ndarray, y_pred_raw: np.ndarray, class_range: tuple[int, int]
) -> dict[str, object]:
    """Round and clip continuous outputs before computing class metrics."""
    actual = np.asarray(y_true).reshape(-1).astype(np.int64)
    raw = np.asarray(y_pred_raw, dtype=np.float64).reshape(-1)
    if actual.shape != raw.shape or actual.size == 0:
        raise ValueError("y_true and y_pred_raw must be nonempty arrays of the same size")
    low, high = class_range
    if low > high:
        raise ValueError("class_range must be (minimum, maximum)")
    predicted = np.clip(np.rint(raw), low, high).astype(np.int64)
    labels = np.arange(low, high + 1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=labels, average="macro", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision_macro": float(precision),
        "recall_macro": float(recall),
        "f1_macro": float(f1),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels),
        "y_pred_cls": predicted,
    }


def all_metrics(
    y_true: np.ndarray, y_pred_raw: np.ndarray, class_range: tuple[int, int]
) -> dict[str, object]:
    return regression_metrics(y_true, y_pred_raw) | classification_metrics(
        y_true, y_pred_raw, class_range
    )

