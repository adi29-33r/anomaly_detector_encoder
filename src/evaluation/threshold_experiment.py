import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from metrics import calculate_metrics


class ThresholdComparison(NamedTuple):
    strategy: str
    threshold: float
    metrics: dict


def validation_percentile_thresholds(validation_errors: np.ndarray) -> dict[str, float]:
    return {
        f"{percentile:g}th percentile": float(np.percentile(validation_errors, percentile))
        for percentile in (90, 95, 97, 99)
    }


def compare_threshold_strategies(
    model,
    device: torch.device,
    validation_features: np.ndarray,
    test_features: np.ndarray,
    test_labels: np.ndarray,
) -> list[ThresholdComparison]:
    from train import reconstruction_errors

    validation_errors = reconstruction_errors(model, validation_features, device)
    candidates = validation_percentile_thresholds(validation_errors)

    test_errors = reconstruction_errors(model, test_features, device)
    comparisons: list[ThresholdComparison] = []
    for strategy, threshold in candidates.items():
        predictions = (test_errors > threshold).astype(np.int64)
        metrics = calculate_metrics(test_labels, predictions, test_errors)
        comparisons.append(
            ThresholdComparison(
                strategy=strategy,
                threshold=threshold,
                metrics=metrics._asdict(),
            )
        )
    return comparisons


def save_threshold_comparison(
    comparisons: list[ThresholdComparison],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {
            "strategy": item.strategy,
            "threshold": item.threshold,
            **item.metrics,
        }
        for item in comparisons
    ]
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
