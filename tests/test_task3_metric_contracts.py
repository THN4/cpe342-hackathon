"""Mathematical contracts for Task 3's notebook helpers; no dataset required."""
import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error


def notebook_helpers():
    path = Path(__file__).resolve().parents[1] / "notebooks/task3/task3.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    scope = {"np": np, "pd": pd}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        functions = [node for node in ast.parse("".join(cell["source"])).body
                     if isinstance(node, ast.FunctionDef)
                     and node.name in {"spending_score", "predict_candidate"}]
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


if __name__ == "__main__":
    unittest.main()
