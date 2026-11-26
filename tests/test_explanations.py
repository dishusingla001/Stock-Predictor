"""Check the attribution game against known values and saved-model preprocessing."""
from datetime import date
import unittest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from backend.app.explanations import build_explanation, exact_shapley
from src.model_features import up_probability


class ExplanationTests(unittest.TestCase):
    def test_known_interaction_divides_shared_effect_and_preserves_null_feature(self):
        def model(values):
            return .2 + .2 * values[:, 0] + .3 * values[:, 1] + .1 * values[:, 0] * values[:, 1]
        base, result, values = exact_shapley(model, [1, 1, 4], [0, 0, 0])
        self.assertAlmostEqual(base, .2)
        self.assertAlmostEqual(result, .8)
        np.testing.assert_allclose(values, [.25, .35, 0], atol=1e-12)
        self.assertAlmostEqual(base + values.sum(), result)

    def test_equal_inputs_have_zero_contribution_and_reordering_preserves_the_game(self):
        def model(values):
            return .2 + .1 * values[:, 0] + .2 * values[:, 1]
        base, result, values = exact_shapley(model, [1, 1], [1, 0])
        np.testing.assert_allclose(values, [0, .2], atol=1e-12)
        np.testing.assert_allclose(exact_shapley(lambda x: model(x[:, ::-1]), [1, 1], [0, 1])[2], values[::-1])

    def test_invalid_inputs_and_probability_outputs_fail_instead_of_fabricating_explanations(self):
        for current, reference in (([], []), ([1], [0, 1]), ([np.nan], [0]), ([1] * 11, [0] * 11)):
            with self.subTest(current=current), self.assertRaises(ValueError):
                exact_shapley(lambda x: np.zeros(len(x)), current, reference)
        for probability in (lambda x: np.full(len(x), np.nan), lambda x: np.full(len(x), 1.1),
                            lambda x: np.zeros((len(x), 2))):
            with self.assertRaises(ValueError):
                exact_shapley(probability, [1], [0])

    def test_probability_reconstruction_for_logistic_forest_and_xgboost_with_actual_preprocessing(self):
        random = np.random.default_rng(42)
        fields = ["RSI", "ROC", "Volume"]
        inputs = pd.DataFrame(random.normal(size=(70, 3)) * [8, 3, 200] + [50, 0, 1000], columns=fields)
        target = ((inputs["RSI"] - 50) + inputs["ROC"] * 2 > 0).astype(int)
        scaler = StandardScaler().fit(inputs.iloc[:50])
        models = [
            (LogisticRegression(random_state=42).fit(scaler.transform(inputs.iloc[:50]), target.iloc[:50]), scaler),
            (RandomForestClassifier(n_estimators=8, max_depth=3, random_state=42).fit(inputs.iloc[:50], target.iloc[:50]), None),
            (XGBClassifier(n_estimators=5, max_depth=2, random_state=42, n_jobs=1).fit(inputs.iloc[:50], target.iloc[:50]), None),
        ]
        history = inputs.copy()
        history["Date"] = pd.bdate_range("2024-01-01", periods=len(history))
        cutoff = history["Date"].iloc[49]
        for model, preprocessing in models:
            with self.subTest(model=type(model).__name__):
                result = build_explanation(model, preprocessing, fields, history.tail(1), history, cutoff)
                current = inputs.tail(1)
                probability = float(up_probability(model, preprocessing.transform(current) if preprocessing else current)[0])
                self.assertAlmostEqual(result["up_probability"], probability, places=6)
                self.assertAlmostEqual(result["reference_probability"] + result["contribution_sum"], probability, places=6)
                self.assertEqual(result["reference_rows"], 50)
                self.assertEqual(result["reference_end"], cutoff.date())
                self.assertEqual(result["coalitions_evaluated"], 8)
                for row in result["features"]:
                    self.assertAlmostEqual(row["reference_value"], inputs.iloc[:50][row["feature"]].median())
                # Later history and labels must never enter reference selection.
                changed = history.copy()
                changed.loc[changed["Date"] > cutoff, fields] *= 10
                changed["Target"] = 1
                changed["Future_Close"] = 999999
                unaffected = build_explanation(model, preprocessing, fields, history.tail(1), changed, cutoff)
                self.assertEqual(result, unaffected)
        with self.assertRaises(ValueError):
            build_explanation(models[0][0], scaler, fields, history.tail(1), history, date(2000, 1, 1))
