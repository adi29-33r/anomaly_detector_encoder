import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "evaluation"))

from preprocessing import preprocess_data
from load_data import load_ai4i_csv
from predict import load_autoencoder
from src.evaluation.threshold_experiment import (
    compare_threshold_strategies,
    save_threshold_comparison,
)


def main() -> None:
    df = load_ai4i_csv()
    preprocessing = preprocess_data(df, random_seed=42)
    model_path = PROJECT_ROOT / "models" / "autoencoder.pth"
    model, device = load_autoencoder(model_path)

    comparisons = compare_threshold_strategies(
        model=model,
        device=device,
        validation_features=preprocessing.validation,
        test_features=preprocessing.test,
        test_labels=preprocessing.test_labels,
    )

    output_json = PROJECT_ROOT / "reports" / "threshold_comparison.json"
    output_csv = PROJECT_ROOT / "reports" / "threshold_comparison.csv"
    save_threshold_comparison(comparisons, output_json)

    rows = [
        {
            "Strategy": item.strategy,
            "Threshold": item.threshold,
            "Accuracy": item.metrics["accuracy"],
            "Precision": item.metrics["precision"],
            "Recall": item.metrics["recall"],
            "F1-score": item.metrics["f1_score"],
            "ROC-AUC": item.metrics["roc_auc"],
            "False Positive Rate": item.metrics["false_positive_rate"],
        }
        for item in comparisons
    ]
    pd.DataFrame(rows).to_csv(output_csv, index=False)

    print("Threshold strategies from normal validation reconstruction errors:")
    print(pd.DataFrame(rows).to_string(index=False))
    print(
        "\nTest-set metrics are shown for comparison only and were not used "
        "to select a threshold."
    )
    print(f"Comparison JSON: {output_json}")
    print(f"Comparison CSV: {output_csv}")


if __name__ == "__main__":
    main()
