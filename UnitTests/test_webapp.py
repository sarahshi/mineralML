import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "webapp"))
import diagrams as dg  # noqa: E402


class TestPredictionTable(unittest.TestCase):
    def test_column_order(self):
        # Order of predict_class_prob output; Total is a user column carried after the predictions.
        results = pd.DataFrame({
            "Sample Name": ["ol1"], "SiO2": [40.2], "FeOt": [12.1], "MgO": [47.5],
            "Mineral": ["Olivine"], "Predict_Mineral": ["Olivine"], "Prediction_Score": [0.99],
            "Submineral": [None], "Total": [99.8], "Note": ["x"],
        })
        table = dg.prediction_table(results)
        self.assertEqual(list(table.columns)[:10], [
            "Sample Name", "SiO2", "FeOt", "MgO", "Total",
            "Mineral", "Predict_Mineral", "Prediction_Score", "Submineral", "Fo",
        ])
        self.assertEqual(list(table.columns)[10:], ["Note"])


if __name__ == "__main__":
    unittest.main()
