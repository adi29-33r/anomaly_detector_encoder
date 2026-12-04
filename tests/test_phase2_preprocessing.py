import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))

from preprocessing import preprocess_data
from load_data import load_ai4i_csv


class Phase2PreprocessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = load_ai4i_csv()
        cls.result = preprocess_data(cls.df)

    def test_normal_only_training(self):
        self.assertEqual(self.result.train.shape[1], 5)
        self.assertGreater(self.result.train_count, 0)
        self.assertGreater(self.result.validation_count, 0)

    def test_test_set_contains_both_classes(self):
        labels = np.unique(self.result.test_labels)
        self.assertIn(0, labels)
        self.assertIn(1, labels)

    def test_training_scaler_mean_is_zero(self):
        means = self.result.train.mean(axis=0)
        np.testing.assert_allclose(means, np.zeros(5), atol=1e-12)

    def test_feature_shapes(self):
        self.assertEqual(self.result.train.shape[1], 5)
        self.assertEqual(self.result.validation.shape[1], 5)
        self.assertEqual(self.result.test.shape[1], 5)


if __name__ == "__main__":
    unittest.main()
