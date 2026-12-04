import sys
import unittest
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src" / "models"))

from autoencoder import DeepAutoencoder


class Phase3AutoencoderTests(unittest.TestCase):
    def test_output_shape_matches_input(self):
        model = DeepAutoencoder(input_features=5)
        features = np.random.default_rng(42).normal(size=(20, 5))
        import torch

        with torch.no_grad():
            reconstruction = model(torch.as_tensor(features, dtype=torch.float32))
        self.assertEqual(reconstruction.shape, (20, 5))

    def test_bottleneck_dimension_is_three(self):
        model = DeepAutoencoder(input_features=5)
        bottleneck_layer = model.encoder[-2]
        self.assertEqual(bottleneck_layer.out_features, 3)


if __name__ == "__main__":
    unittest.main()
