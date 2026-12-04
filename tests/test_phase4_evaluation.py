import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "evaluation"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from metrics import calculate_metrics


class Phase4EvaluationTests(unittest.TestCase):
    def test_perfect_predictions(self):
        labels = np.array([0, 0, 1, 1])
        predictions = np.array([0, 0, 1, 1])
        scores = np.array([0.1, 0.2, 0.8, 0.9])
        metrics = calculate_metrics(labels, predictions, scores)
        self.assertEqual(metrics.accuracy, 1.0)
        self.assertEqual(metrics.confusion_matrix, [[2, 0], [0, 2]])

    def test_false_positive_rate(self):
        labels = np.array([0, 0, 1, 1])
        predictions = np.array([1, 0, 0, 1])
        scores = np.array([0.9, 0.1, 0.2, 0.8])
        metrics = calculate_metrics(labels, predictions, scores)
        self.assertEqual(metrics.false_positive_rate, 0.5)


if __name__ == "__main__":
    unittest.main()
