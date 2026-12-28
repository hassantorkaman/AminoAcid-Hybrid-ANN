import unittest
import numpy as np
import pandas as pd
from real_evaluation import (EXPECTED_GIT_BLOB, SOURCE_POSITIVES, SOURCE_SIZES,
                             source_proxy, smote_numeric, fold_indices, train_predict,
                             cross_evaluate, git_blob_sha1)


class RealEvaluationTests(unittest.TestCase):
    def test_smote_balance_and_original_samples_unchanged(self):
        x = np.array([[0., 0.], [2., 2.], [10., 10.], [12., 12.], [14., 14.], [16., 16.]])
        y = np.array([1, 1, 0, 0, 0, 0])
        z, labels = smote_numeric(x, y, k=5)
        np.testing.assert_array_equal(z[:len(x)], x)
        np.testing.assert_array_equal(labels[:len(y)], y)
        self.assertEqual(np.bincount(labels).tolist(), [4, 4])
        self.assertTrue(np.all((z[len(x):] >= 0.) & (z[len(x):] <= 2.)))
        np.testing.assert_allclose(z, smote_numeric(x, y, k=5)[0])

    def test_source_proxy_and_fingerprint_guard(self):
        labels = np.concatenate([np.r_[np.ones(k), np.zeros(n-k)]
                                 for n, k in zip(SOURCE_SIZES, SOURCE_POSITIVES)])
        frame = pd.DataFrame({"ID":np.arange(len(labels)), "label":labels})
        groups = source_proxy(frame, EXPECTED_GIT_BLOB)
        np.testing.assert_array_equal(np.bincount(groups), SOURCE_SIZES)
        with self.assertRaises(ValueError):
            source_proxy(frame, "not-original")
        altered = frame.copy()
        altered.loc[0, "label"] = 0
        with self.assertRaises(ValueError):
            source_proxy(altered, EXPECTED_GIT_BLOB)

    def test_group_disjoint_oof_partition(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(60, 7))
        y = np.tile([0, 0, 0, 0, 1], 12)
        groups = np.repeat(np.arange(6), 10)
        covered = []
        for train, test in fold_indices(x, y, groups):
            self.assertFalse(set(groups[train]) & set(groups[test]))
            covered.extend(test.tolist())
        self.assertEqual(sorted(covered), list(range(len(y))))

    def test_test_rows_do_not_change_training_transform(self):
        rng = np.random.default_rng(16)
        x_train = rng.normal(size=(60, 7))
        y_train = np.tile([0, 0, 1], 20)
        x_test = rng.normal(size=(6, 7))
        x_extended = np.vstack([x_test, np.full((2, 7), 1000.)])
        for name in ("rf_smote", "ann_smote_pca"):
            pred, score = train_predict(name, x_train, y_train, x_test)
            pred_extended, score_extended = train_predict(name, x_train, y_train, x_extended)
            np.testing.assert_array_equal(pred, pred_extended[:len(x_test)])
            np.testing.assert_allclose(score, score_extended[:len(x_test)])

    def test_fold_aggregate_uses_each_observation_once(self):
        rng = np.random.default_rng(16)
        x = rng.normal(size=(60, 7))
        y = np.tile([0, 0, 0, 0, 1], 12)
        groups = np.repeat(np.arange(6), 10)
        result = cross_evaluate(x, y, groups, names=["majority"])
        row = result["models"]["majority"]
        self.assertEqual(result["n_folds"], 6)
        self.assertEqual(sum(sum(r) for r in row["pooled_confusion_matrix"]), 60)
        self.assertEqual(row["pooled_threshold_metrics"]["recall"], 0.)

    def test_git_blob_hash(self):
        self.assertEqual(git_blob_sha1(b"hello\n"), "ce013625030ba8dba906f756967f9e9ca394464a")

if __name__ == "__main__":
    unittest.main()

