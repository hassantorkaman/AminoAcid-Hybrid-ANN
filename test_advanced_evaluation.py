import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import advanced_evaluation as adv
from real_evaluation import FEATURES


class AdvancedEvaluationTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(3)
        groups = np.repeat(np.arange(4), 20)
        y = np.tile([1, 0, 0, 0, 0] * 4, 4)
        x = pd.DataFrame(rng.normal(size=(len(y), len(FEATURES))), columns=FEATURES)
        x[adv.RESIDUE] = np.tile(["ALA", "ARG"] * 10, 4)
        x.index = np.arange(len(x))
        return x, y, groups

    def test_fixed_budget_counts_and_ties(self):
        y = np.array([1, 0, 1, 0, 0])
        result = adv.screening_metrics(y, np.array([.5, .5, .4, .3, .2]), .3)
        self.assertEqual(result["reviewed"], 2)
        self.assertEqual(result["observed_positives_retrieved"], 1)
        self.assertEqual(result["observed_recall"], .5)

    def test_unseen_residue_and_pu_reproducible(self):
        frame, y, groups = self.fixture()
        train, test = frame.iloc[:60].copy(), frame.iloc[60:].copy()
        test[adv.RESIDUE] = "UNSEEN"
        for name in ("residue_weighted_logistic", "pu_bagged_logistic"):
            a = adv.fit_score(name, train, y[:60], test)
            b = adv.fit_score(name, train, y[:60], test)
            self.assertTrue(np.isfinite(a).all())
            np.testing.assert_allclose(a, b)

    def test_outer_group_never_enters_inner_selection(self):
        frame, y, groups = self.fixture()
        seen = []
        def spy(train, labels, inner_groups, candidates):
            self.assertEqual(len(train), len(labels))
            self.assertEqual(len(set(inner_groups)), 3)
            self.assertEqual(set(groups[train.index]), set(inner_groups))
            seen.append(set(inner_groups))
            return "weighted_logistic", {"weighted_logistic": 0.1}
        with patch.object(adv, "inner_select", side_effect=spy):
            result = adv.nested_evaluate(frame, y, groups, ("weighted_logistic",))
        for decision, training_groups in zip(result["selection"], seen):
            self.assertNotIn(decision["outer_group"], training_groups)
        self.assertEqual(len(result["models"]["nested_selection"]["folds"]), 4)

    def test_inner_group_disjoint_and_selection(self):
        frame, y, groups = self.fixture()
        def spy(name, train, labels, test):
            self.assertFalse(set(groups[train.index]) & set(groups[test.index]))
            # Candidate A ranks positives exactly; B is the reverse.
            score = y[test.index].astype(float)
            return score if name == "A" else -score
        with patch.object(adv, "fit_score", side_effect=spy):
            winner, means = adv.inner_select(frame, y, groups, ("A", "B"))
        self.assertEqual(winner, "A")
        self.assertGreater(means["A"], means["B"])


if __name__ == "__main__":
    unittest.main()
