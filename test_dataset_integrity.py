"""Test integrity and schema of the bundled historical dataset without model fitting."""
import unittest
from pathlib import Path

from real_evaluation import EXPECTED_GIT_BLOB, load_historical

class DatasetIntegrityTests(unittest.TestCase):
    def test_original_dataset(self):
        dataset = Path(__file__).resolve().parent / "data" / "final_csv.csv"
        x, y, source, chain, fingerprint = load_historical(dataset)
        self.assertEqual(fingerprint, EXPECTED_GIT_BLOB)
        self.assertEqual(x.shape, (3241, 7))
        self.assertEqual(int(y.sum()), 136)
        self.assertEqual(len(set(source)), 6)
        self.assertEqual(len(set(chain)), 6)

if __name__ == "__main__":
    unittest.main()
