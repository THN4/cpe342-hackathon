"""Mathematical contracts for Task 3's notebook helpers; no dataset required."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

FEATURE_NAMES = [
    "friend_count", "social_interactions", "guild_membership", "event_participation_rate",
    "daily_login_streak", "avg_session_length", "sessions_per_week", "total_playtime_hours",
    "days_since_last_login", "achievement_count", "achievement_completion_rate",
    "historical_spending", "prev_month_spending", "total_transactions", "avg_transaction_value",
    "account_age_days", "vip_status", "is_premium_member", "primary_game", "games_played",
    "cross_game_activity", "platform", "days_since_last_purchase", "purchase_frequency",
    "payment_methods_used", "purchases_on_discount", "discount_rate_used",
    "seasonal_spending_pattern", "owns_limited_edition", "competitive_rank",
    "tournament_participation", "segment",
]


def notebook_helpers():
    path = Path(__file__).resolve().parents[1] / "notebooks/task3/task3.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    scope = {"np": np, "pd": pd, "BASE_FEATURES": FEATURE_NAMES}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        functions = [node for node in ast.parse("".join(cell["source"])).body
                     if isinstance(node, ast.FunctionDef)
                     and node.name in {"spending_score", "predict_candidate",
                                       "make_baseline_features", "make_money_features", "make_features",
                                       "reconstruct_inputs", "spending_scale"}]
        if functions:
            exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), scope)
    return scope


class FixedPrediction:
    def __init__(self, values):
        self.values = np.asarray(values, dtype=float)

    def predict(self, frame):
        return np.broadcast_to(self.values, (len(frame),)).copy()


class FixedProbability:
    def __init__(self, probabilities):
        self.probabilities = np.asarray(probabilities, dtype=float)

    def predict_proba(self, frame):
        assert len(frame) == len(self.probabilities)
        return np.column_stack([1.0 - self.probabilities, self.probabilities])


def direct(values, transform=None):
    return {"kind": "direct", "model": FixedPrediction(values),
            "columns": ["feature"], "target_transform": transform}


class Task3MetricContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.helpers = notebook_helpers()

    def test_median_minimizes_absolute_error_in_skewed_example(self):
        actual = np.array([0.0, 0.0, 100.0])
        median_error = mean_absolute_error(actual, np.full(3, np.median(actual)))
        mean_error = mean_absolute_error(actual, np.full(3, np.mean(actual)))
        self.assertAlmostEqual(median_error, 100.0 / 3.0)
        self.assertLess(median_error, mean_error)

    def test_log_target_inverse_is_applied_once_in_thb(self):
        actual_thb = np.array([0.0, 100.0, 1000.0])
        bundle = direct(np.log1p(actual_thb), transform="log1p")
        predicted = self.helpers["predict_candidate"](bundle, pd.DataFrame({"feature": [0, 1, 2]}))
        np.testing.assert_allclose(predicted, actual_thb, rtol=0, atol=1e-8)

    def test_original_thb_prediction_does_not_get_exponentiated(self):
        bundle = direct([0.0, 100.0, 1000.0])
        predicted = self.helpers["predict_candidate"](bundle, pd.DataFrame({"feature": [0, 1, 2]}))
        np.testing.assert_array_equal(predicted, [0.0, 100.0, 1000.0])

    def test_zero_mixture_median_matches_analytic_uniform_case(self):
        probabilities = np.array([0.25, 0.50, 0.51, 0.75, 1.0])
        levels = [0.05, 0.15, 0.30, 0.50]
        bundle = {
            "kind": "mixture_median", "columns": ["feature"],
            "classifier": FixedProbability(probabilities),
            "quantile_levels": [0.0, *levels],
            "quantile_models": [FixedPrediction(100 * q) for q in levels],
        }
        frame = pd.DataFrame({"feature": np.arange(len(probabilities))})
        predicted = self.helpers["predict_candidate"](bundle, frame)
        # If Y|Y>0 ~ Uniform(0,100), the exact mixture median is
        # zero at p<=1/2, and 100*(1-1/(2p)) otherwise.
        expected = [0.0, 0.0, 100 * (1 - 0.5 / 0.51), 100 / 3, 50.0]
        np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-8)

    def test_three_component_median_is_not_the_arithmetic_mean(self):
        bundle = {"kind": "ensemble", "aggregation": "median",
                  "components": [direct(0.0), direct(10.0), direct(100.0)]}
        result = self.helpers["predict_candidate"](bundle, pd.DataFrame({"feature": [0]}))
        self.assertEqual(result[0], 10.0)
        self.assertNotAlmostEqual(result[0], 110.0 / 3.0)

    def test_nmae_uses_absolute_errors_in_original_units(self):
        self.assertAlmostEqual(self.helpers["spending_score"]([0.0, 1000.0], [0.0, 750.0]), 0.8)

    def test_undefined_or_nonfinite_score_inputs_are_rejected(self):
        score = self.helpers["spending_score"]
        with self.assertRaises(ValueError):
            score([0.0, 0.0], [0.0, 0.0])
        with self.assertRaises(ValueError):
            score([100.0], [float("nan")])

    def feature_fixture(self):
        frame = pd.DataFrame({name: [1.0, 1.0, 1.0] for name in FEATURE_NAMES})
        frame["historical_spending"] = [np.nan, 900.0, 900.0]
        frame["prev_month_spending"] = [np.nan, np.nan, 300.0]
        frame["total_transactions"] = [0.0, 0.0, 1.0]
        frame["friend_count"] = [0.0, 1.0, 0.0]
        frame["spending_30d"] = [99.0, 999.0, 9999.0]
        frame["player_id"] = ["P1", "P2", "P3"]
        return frame

    def test_new_features_preserve_the_baseline_and_exclude_target_and_id(self):
        frame = self.feature_fixture()
        baseline = self.helpers["make_baseline_features"](frame)
        engineered = self.helpers["make_features"](frame, "money_interactions")
        pd.testing.assert_frame_equal(engineered[baseline.columns], baseline)
        self.assertEqual(engineered.shape[1], 67)
        self.assertNotIn("spending_30d", engineered)
        self.assertNotIn("player_id", engineered)
        self.assertFalse(np.isinf(engineered.to_numpy()).any())

    def test_missing_money_sources_have_an_explicit_positive_scale(self):
        features = self.helpers["make_features"](self.feature_fixture(), "scale_weighted")
        np.testing.assert_array_equal(features.money_source_count, [0, 1, 2])
        np.testing.assert_allclose(self.helpers["spending_scale"](features), [1000.0, 300.0, 300.0])

    def test_scale_weighted_l1_is_exactly_absolute_error_in_thb(self):
        actual = np.array([0.0, 100.0, 1000.0])
        scale = np.array([1.0, 20.0, 500.0])
        ratio_prediction = np.array([0.0, 4.0, 1.5])
        weighted_ratio_error = scale * np.abs(actual / scale - ratio_prediction)
        thb_error = np.abs(actual - scale * ratio_prediction)
        np.testing.assert_allclose(weighted_ratio_error, thb_error, rtol=0, atol=1e-10)

    def test_scale_weighted_pinball_is_equivalent_in_thb(self):
        actual = np.array([0.0, 100.0, 1000.0])
        scale = np.array([1.0, 20.0, 500.0])
        ratio_prediction = np.array([1.0, 4.0, 1.5])
        for q in [.05, .15, .30, .50]:
            ratio_residual = actual / scale - ratio_prediction
            thb_residual = actual - scale * ratio_prediction
            ratio_loss = np.maximum(q * ratio_residual, (q - 1) * ratio_residual)
            thb_loss = np.maximum(q * thb_residual, (q - 1) * thb_residual)
            np.testing.assert_allclose(scale * ratio_loss, thb_loss, rtol=0, atol=1e-10)

    def test_normalized_quantiles_are_rescaled_to_thb_once(self):
        levels = [.05, .15, .30, .50]
        bundle = {
            "kind": "mixture_median", "columns": ["feature"],
            "classifier": FixedProbability([1., 1., 1., 1.]),
            "quantile_levels": [0., *levels],
            "quantile_models": [FixedPrediction(10 * q) for q in levels],
            "scale_column": "money_reference",
        }
        frame = pd.DataFrame({"feature": [0., 0., 0., 0.],
                              "money_reference": [10., 100., np.nan, 0.]})
        result = self.helpers["predict_candidate"](bundle, frame)
        np.testing.assert_allclose(result, [50., 500., 5000., 5.], rtol=0, atol=1e-10)

    def test_reconstruction_preserves_observed_inputs_and_ignores_target(self):
        frame = self.feature_fixture()
        before = frame.copy(deep=True)
        fixed, _ = self.helpers["reconstruct_inputs"](frame)
        for column in FEATURE_NAMES:
            observed = frame[column].notna()
            pd.testing.assert_series_equal(fixed.loc[observed, column], frame.loc[observed, column])
        changed = frame.copy()
        changed["spending_30d"] = [-1.0, -2.0, -3.0]
        changed["player_id"] = ["Other1", "Other2", "Other3"]
        fixed_changed, _ = self.helpers["reconstruct_inputs"](changed)
        pd.testing.assert_frame_equal(fixed, fixed_changed)
        pd.testing.assert_frame_equal(frame, before)

    def test_history_recovery_handles_zero_transactions(self):
        frame = self.feature_fixture()
        frame["historical_spending"] = np.nan
        frame["total_transactions"] = [0.0, 1.0, 4.0]
        frame["avg_transaction_value"] = [20.0, 20.0, 20.0]
        fixed, flags = self.helpers["reconstruct_inputs"](frame)
        np.testing.assert_allclose(fixed.historical_spending, [20.0, 20.0, 80.0])
        self.assertTrue(flags["history_recovered"].all())

    def test_transaction_value_recovery_uses_count_floor(self):
        frame = self.feature_fixture()
        frame["historical_spending"] = [20.0, 20.0, 80.0]
        frame["total_transactions"] = [0.0, 1.0, 4.0]
        frame["avg_transaction_value"] = np.nan
        fixed, flags = self.helpers["reconstruct_inputs"](frame)
        np.testing.assert_allclose(fixed.avg_transaction_value, [20.0, 20.0, 20.0])
        self.assertTrue(flags["transaction_value_recovered"].all())

    def test_count_recovery_leaves_ambiguous_or_nonintegral_ratios_missing(self):
        frame = pd.concat([self.feature_fixture(), self.feature_fixture().iloc[:1]], ignore_index=True)
        frame["historical_spending"] = [20.0, 120.0, 70.0, 20.0]
        frame["avg_transaction_value"] = [20.0, 20.0, 20.0, 0.0]
        frame["total_transactions"] = np.nan
        fixed, flags = self.helpers["reconstruct_inputs"](frame)
        np.testing.assert_allclose(fixed.total_transactions, [np.nan, 6.0, np.nan, np.nan], equal_nan=True)
        np.testing.assert_array_equal(flags["transaction_count_recovered"], [False, True, False, False])

    def test_reconstructed_features_keep_original_missingness_and_recovery_flags(self):
        frame = self.feature_fixture()
        features = self.helpers["make_features"](frame, "reconstruct_triangle")
        self.assertEqual(features.shape[1], 70)
        np.testing.assert_array_equal(features.missing_feature_count, frame[FEATURE_NAMES].isna().sum(axis=1))
        np.testing.assert_array_equal(features.history_recovered, [1, 0, 0])
        self.assertNotIn("spending_30d", features)
        self.assertNotIn("player_id", features)
        self.assertFalse(np.isinf(features.to_numpy()).any())


if __name__ == "__main__":
    unittest.main()
