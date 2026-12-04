import importlib.util
import sys
import unittest
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
APP_PATH = PROJECT_ROOT / "frontend" / "app.py"


class Phase5DashboardTests(unittest.TestCase):
    def test_required_sensor_columns_are_documented(self):
        sys.path.insert(0, str(PROJECT_ROOT / "src" / "data"))
        from load_data import SENSOR_FEATURES

        self.assertEqual(
            SENSOR_FEATURES,
            [
                "Air temperature [K]",
                "Process temperature [K]",
                "Rotational speed [rpm]",
                "Torque [Nm]",
                "Tool wear [min]",
            ],
        )

    def test_dashboard_module_exists(self):
        self.assertTrue(APP_PATH.exists())


if __name__ == "__main__":
    unittest.main()
