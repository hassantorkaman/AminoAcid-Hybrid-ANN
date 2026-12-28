import unittest
import numpy as np
from benchmark import synthetic, evaluate, validated_data, split


class BenchmarkTests(unittest.TestCase):
    def test_end_to_end_metrics(self):
        report = evaluate(synthetic())
        self.assertEqual(report["source"], "synthetic smoke test ONLY")
        self.assertEqual(len(report["metrics"]), 5)
        self.assertEqual(report["n_train"] + report["n_test"], 600)
        for model in report["metrics"]:
            self.assertEqual(sum(sum(r) for r in model["confusion_matrix_labels_0_1"]),
                             report["n_test"])
        self.assertEqual(report["metrics"][0]["recall"], 0.0)

    def test_group_disjoint(self):
        frame = synthetic()
        frame["source_id"] = np.arange(len(frame)) % 20
        x, y, g, _ = validated_data(frame, "label", "source_id")
        train, test = split(x, y, g)
        self.assertFalse(set(g[train]) & set(g[test]))

    def test_unknown_labels_excluded(self):
        frame = synthetic()
        frame.loc[0, "label"] = np.nan
        _, _, _, excluded = validated_data(frame, "label")
        self.assertEqual(excluded, 1)

    def test_invalid_label_rejected(self):
        frame = synthetic()
        frame.loc[0, "label"] = 2
        with self.assertRaises(ValueError):
            validated_data(frame, "label")

    def test_target_leakage_rejected(self):
        with self.assertRaises(ValueError):
            validated_data(synthetic(), "feature_1")

    def test_group_leakage_rejected(self):
        with self.assertRaises(ValueError):
            validated_data(synthetic(), "label", "feature_1")


if __name__ == "__main__":
    unittest.main()
