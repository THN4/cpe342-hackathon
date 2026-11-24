"""Dataset-free contracts for Task 1's experimental preprocessing/thresholds."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

PATH = Path(__file__).resolve().parents[1] / "notebooks/task1/task1_pipeline.py"
SPEC = importlib.util.spec_from_file_location("task1_pipeline_under_test", PATH)
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class FixedRegressor:
    def __init__(self, **kwargs):
        pass

    def fit(self, X, y):
        self.fit_X, self.fit_y = X.copy(), y.copy()
        return self

    def predict(self, X):
        return np.full(len(X), 100.0)


class FixedClassifier:
    def __init__(self, p):
        self.p = np.asarray(p)

    def predict_proba(self, X):
        assert len(X) == len(self.p)
        return np.column_stack([1 - self.p, self.p])


class Task1PipelineTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame({"account_age_days": [np.nan, 20.0, 30.0],
                             "friend_network_size": [1.0, np.nan, 3.0],
                             "signal": [10.0, 20.0, 30.0]}, index=[7, 2, 11])

    def test_filled_copies_preserve_raw_values_missingness_order_and_input(self):
        X = self.fixture()
        before = X.copy(deep=True)
        imputers = {name: {"columns": [c for c in X if c != name], "model": FixedRegressor()}
                    for name in pipeline.IMPUTE_COLUMNS}
        view = pipeline.build_feature_view(X, imputers)
        pd.testing.assert_frame_equal(view[X.columns], before)
        pd.testing.assert_frame_equal(X, before)
        self.assertEqual(view.index.tolist(), [7, 2, 11])
        np.testing.assert_array_equal(view.account_age_days_filled, [100.0, 20.0, 30.0])
        np.testing.assert_array_equal(view.friend_network_size_filled, [1.0, 100.0, 3.0])

    def test_imputer_fit_sees_only_supplied_observed_training_rows(self):
        X = self.fixture()
        with patch.object(pipeline, "LGBMRegressor", FixedRegressor):
            bundle = pipeline.fit_feature_imputers(X.iloc[:2], X.iloc[2:])
        age = bundle["account_age_days"]["model"]
        friends = bundle["friend_network_size"]["model"]
        np.testing.assert_array_equal(age.fit_X.signal, [20.0, 30.0])
        np.testing.assert_array_equal(friends.fit_X.signal, [10.0, 30.0])
        self.assertNotIn("account_age_days", age.fit_X)
        self.assertNotIn("friend_network_size", friends.fit_X)

    def test_training_rejects_id_or_target_columns(self):
        for column in ["player_id", "is_cheater"]:
            X = self.fixture().assign(**{column: 1})
            with self.assertRaises(ValueError):
                pipeline.fit_feature_imputers(X, X.iloc[:0])

    def test_probability_ensemble_is_mean_in_original_row_order(self):
        X = self.fixture()
        bundle = {"raw_features": X.columns.tolist(), "features": X.columns.tolist(),
                  "imputers": {}, "models": [FixedClassifier([0.1, 0.5, 0.9]),
                                              FixedClassifier([0.3, 0.7, 0.5])]}
        np.testing.assert_allclose(pipeline.predict_probability(bundle, X), [0.2, 0.6, 0.7])

    def test_f2_threshold_matches_bruteforce_actual_f2(self):
        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0.05, 0.15, 0.20, 0.30, 0.80, 0.90])
        t, score = pipeline.best_f2_threshold(y, p)
        expected = max(fbeta_score(y, p >= value, beta=2) for value in np.unique(p))
        self.assertAlmostEqual(score, expected)
        self.assertAlmostEqual(fbeta_score(y, p >= t, beta=2), expected)

    def test_macro_f2_threshold_matches_bruteforce_with_ties(self):
        y = np.array([0, 0, 0, 0, 0, 0, 1, 1])
        p = np.array([.1, .1, .2, .2, .3, .5, .2, .6])
        cutoffs = np.r_[np.unique(p), np.nextafter(p.max(), np.inf)]
        def macro(cutoff):
            return fbeta_score(y, p >= cutoff, beta=2, average="macro")
        threshold = pipeline.best_macro_f2_threshold(y, p)
        self.assertAlmostEqual(macro(threshold), max(map(macro, cutoffs)))
        self.assertGreater(macro(threshold), macro(pipeline.best_f2_threshold(y, p)[0]))

    def test_expected_f2_keeps_ties_together_and_matches_expected_confusion(self):
        p = np.array([0.9, 0.5, 0.5, 0.1])
        calibrated = np.array([0.95, 0.6, 0.6, 0.05])
        t = pipeline.expected_f2_threshold(p, calibrated)
        def expected_score(threshold):
            chosen = p >= threshold
            tp = calibrated[chosen].sum()
            return 5 * tp / (4 * calibrated.sum() + chosen.sum())
        self.assertAlmostEqual(expected_score(t), max(map(expected_score, np.unique(p))))
        self.assertEqual(t, 0.5)

    def test_threshold_training_rejects_invalid_inputs(self):
        for y, p in [([0, 1], [0.1, np.nan]), ([0, 1], [-0.1, 0.8]),
                     ([0], [0.2]), ([0, 1], [0.2]), ([], [])]:
            with self.assertRaises(ValueError):
                pipeline.best_f2_threshold(y, p)
        with self.assertRaises(ValueError):
            pipeline.expected_f2_threshold([0.1, 0.2], [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
