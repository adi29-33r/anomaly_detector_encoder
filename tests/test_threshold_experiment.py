import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "evaluation"))

from threshold_experiment import validation_percentile_thresholds


class ThresholdExperimentTests(unittest.TestCase):
    def test_validation_percentiles_are_ordered(self):
        errors = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 1.0])
        thresholds = validation_percentile_thresholds(errors)
        values = [
            thresholds[f"{percentile:g}th percentile"]
            for percentile in (90, 95, 97, 99)
        ]
        self.assertEqual(
            list(thresholds),
            [
                "90th percentile",
                "95th percentile",
                "97th percentile",
                "99th percentile",
            ],
        )
        self.assertTrue(
            all(lower <= upper for lower, upper in zip(values, values[1:]))
        )

    def test_fixed_validation_percentiles_are_real_numbers(self):
        errors = np.arange(100, dtype=float) / 100
        thresholds = validation_percentile_thresholds(errors)
        self.assertTrue(all(np.isfinite(value) for value in thresholds.values()))


if __name__ == "__main__":
    unittest.main()
