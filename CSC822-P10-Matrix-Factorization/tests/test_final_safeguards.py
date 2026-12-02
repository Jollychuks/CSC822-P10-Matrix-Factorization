"""Do not allow exploratory CLIs or comparison code to score the test split."""
import subprocess
import sys
import unittest
from experiments.compare_models import evaluate


class FinalSafeguards(unittest.TestCase):
    def test_comparison_rejects_direct_test_scoring(self):
        with self.assertRaisesRegex(ValueError, "final_evaluation"):
            evaluate(use_test=True)

    def test_standalone_cli_rejects_direct_test_scoring(self):
        for module in ("src.mf_basic", "src.mf_bias", "src.mf_implicit", "src.mf_temporal"):
            with self.subTest(module=module):
                check = subprocess.run([sys.executable, "-m", module, "--final-test"],
                                       text=True, capture_output=True)
                self.assertNotEqual(check.returncode, 0)
                self.assertIn("final_evaluation", check.stderr)


if __name__ == "__main__":
    unittest.main()
