"""Factor counts for tuning are selected from fixed-sweep validation RMSE."""
import csv
import tempfile
import unittest
from pathlib import Path

from experiments.hyperparameter_tuning import best_factors_from_sweep


class FactorSelectionTests(unittest.TestCase):
    def test_each_model_uses_its_own_lowest_validation_rmse_factor(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "validation_sweep.csv"
            with path.open("w", newline="") as handle:
                writer = csv.DictWriter(handle,
                                        fieldnames=["variant", "factors", "validation_rmse"])
                writer.writeheader()
                for variant, preferred in (("basic", 10), ("bias", 5),
                                           ("implicit", 80), ("temporal", 20)):
                    for f in (5, 10, 20, 40, 80):
                        writer.writerow({"variant": variant, "factors": f,
                                         "validation_rmse": 0.9 if f == preferred else 1.0})
            actual = best_factors_from_sweep(path)
            self.assertEqual({k: x[0] for k, x in actual.items()},
                             {"basic": 10, "bias": 5, "implicit": 80, "temporal": 20})

    def test_missing_model_in_sweep_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "validation_sweep.csv"
            path.write_text("variant,factors,validation_rmse\nbasic,5,0.9\n")
            with self.assertRaisesRegex(ValueError, "No fixed-sweep results for bias"):
                best_factors_from_sweep(path)


if __name__ == "__main__":
    unittest.main()
