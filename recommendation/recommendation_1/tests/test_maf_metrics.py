"""Small, independently calculated checks for the MAF evaluation boundary."""

import math
import unittest
import warnings

import numpy as np

from dee_mc.maf_metrics import (
    compute_metrics,
    prediction_dataset,
    to_aif360_dataset,
)


class MAFMetricsTests(unittest.TestCase):
    def setUp(self):
        # M: TP=2, FP=1, TN=1, FN=0; F: TP=1, FP=0, TN=2, FN=1.
        self.labels = np.array([1, 1, 0, 0, 1, 1, 0, 0])
        self.genders = np.array([0, 0, 0, 0, 1, 1, 1, 1])
        self.features = np.array([[i % 2, (i // 2) % 2] for i in range(8)])
        self.names = [f"user_{i + 1}:movie_{10 - i}" for i in range(8)]
        self.ratings = np.array([4.0, 3.0, 4.0, 2.0, 5.0, 2.0, 1.0, 2.5])
        self.truth = self.make_truth()

    def make_truth(self, **changes):
        values = dict(
            features=self.features,
            feature_names=["genre_action", "genre_drama"],
            labels=self.labels,
            genders=self.genders,
            instance_names=self.names,
        )
        values.update(changes)
        return to_aif360_dataset(**values)

    def metrics(self, prediction):
        return compute_metrics(
            self.truth, prediction,
            unprivileged_groups=[{"sex": 0}],
            privileged_groups=[{"sex": 1}],
        )

    def test_all_18_metrics_against_hand_calculation(self):
        result = self.metrics(prediction_dataset(self.truth, self.ratings))
        # For the entropy metrics b = predicted - truth + 1 has mean 1,
        # six values of 1, one value of 2, and one value of 0.
        expected = {
            "true_negative_rate": 0.75,
            "true_positive_rate": 0.75,
            "false_positive_rate": 0.25,
            "false_negative_rate": 0.25,
            "precision": 0.75,
            "false_discovery_rate": 0.25,
            "false_omission_rate": 0.25,
            "accuracy": 0.75,
            "Balanced accuracy": 0.75,
            "error_rate": 0.25,
            "average_odds_difference": -0.5,
            "average_abs_odds_difference": 0.5,
            "selection_rate": 0.5,
            "disparate_impact": 1 / 3,
            "statistical_parity_difference": -0.5,
            "generalized_entropy_index": 0.125,
            "theil_index": math.log(2) / 4,
            "equal_opportunity_difference": -0.5,
        }
        self.assertEqual(list(result), list(expected))
        for name, value in expected.items():
            with self.subTest(metric=name):
                self.assertAlmostEqual(result[name], value, places=12)

    def test_mapping_keeps_order_and_explicit_gender_orientation(self):
        self.assertEqual(self.truth.instance_names, self.names)
        np.testing.assert_array_equal(self.truth.labels.ravel(), self.labels)
        np.testing.assert_array_equal(
            self.truth.protected_attributes.ravel(), 1 - self.genders
        )
        self.assertEqual(self.truth.favorable_label, 1)
        self.assertEqual(self.truth.unfavorable_label, 0)

    def test_threshold_is_inclusive_and_truth_is_not_mutated(self):
        values = np.array([1.0, 2.999, 3.0, 3.001, 4.0, 5.0, 2.0, 3.0])
        prediction = prediction_dataset(self.truth, values)
        np.testing.assert_array_equal(
            prediction.labels.ravel(), [0, 0, 1, 1, 1, 1, 0, 1]
        )
        np.testing.assert_allclose(prediction.scores.ravel(), (values - 1) / 4)
        np.testing.assert_array_equal(self.truth.labels.ravel(), self.labels)
        self.assertEqual(prediction.instance_names, self.names)

    def test_reordered_predictions_are_rejected(self):
        prediction = prediction_dataset(self.truth, self.ratings)
        prediction.instance_names = prediction.instance_names[::-1]
        with self.assertRaisesRegex(ValueError, "same order"):
            self.metrics(prediction)

    def test_changed_protected_rows_are_rejected(self):
        prediction = prediction_dataset(self.truth, self.ratings)
        prediction.protected_attributes[0, 0] = 0
        with self.assertRaises(ValueError):
            self.metrics(prediction)

    def test_invalid_inputs_are_rejected_before_aif360_can_drop_rows(self):
        unknown_gender = self.genders.copy()
        unknown_gender[0] = 2
        nonfinite = self.features.astype(float)
        nonfinite[0, 0] = np.nan
        cases = [
            {"genders": unknown_gender},
            {"features": nonfinite},
            {"labels": np.full(8, 3)},
            {"instance_names": ["duplicate"] * 8},
            {"feature_names": ["genre", "rating"]},
        ]
        for changes in cases:
            with self.subTest(changes=list(changes)):
                with self.assertRaises(ValueError):
                    self.make_truth(**changes)

    def test_out_of_range_or_nonfinite_prediction_is_rejected(self):
        for value in [float("nan"), float("inf"), 0.99, 5.01]:
            ratings = self.ratings.copy()
            ratings[0] = value
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    prediction_dataset(self.truth, ratings)

    def test_undefined_precision_is_nan_not_false_perfection(self):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result = self.metrics(prediction_dataset(self.truth, np.ones(8)))
        self.assertTrue(math.isnan(result["precision"]))
        self.assertTrue(math.isnan(result["false_discovery_rate"]))
        self.assertTrue(math.isnan(result["disparate_impact"]))
        self.assertEqual(result["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
