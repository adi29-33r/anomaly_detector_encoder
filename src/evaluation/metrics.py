from typing import NamedTuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


class ModelMetrics(NamedTuple):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    roc_auc: float
    false_positive_rate: float
    confusion_matrix: list[list[int]]


def calculate_metrics(
    actual_labels: np.ndarray,
    predicted_labels: np.ndarray,
    anomaly_scores: np.ndarray,
) -> ModelMetrics:
    matrix = confusion_matrix(actual_labels, predicted_labels, labels=[0, 1])
    true_negative, false_positive, false_negative, true_positive = matrix.ravel()
    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if (false_positive + true_negative) > 0
        else 0.0
    )

    try:
        roc_auc = float(roc_auc_score(actual_labels, anomaly_scores))
    except ValueError:
        roc_auc = 0.0

    return ModelMetrics(
        accuracy=float(accuracy_score(actual_labels, predicted_labels)),
        precision=float(
            precision_score(actual_labels, predicted_labels, zero_division=0)
        ),
        recall=float(recall_score(actual_labels, predicted_labels, zero_division=0)),
        f1_score=float(f1_score(actual_labels, predicted_labels, zero_division=0)),
        roc_auc=roc_auc,
        false_positive_rate=float(false_positive_rate),
        confusion_matrix=matrix.tolist(),
    )
