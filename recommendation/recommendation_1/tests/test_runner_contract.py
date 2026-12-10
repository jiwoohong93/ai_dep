"""Small contract checks that do not load checkpoints or run model training."""

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from dee_mc.runner import DEEMCRunner
from dee_mc.runtime import blend


PROJECT = Path(__file__).resolve().parents[1]


class RunnerContractTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = json.loads((PROJECT / "configs/maf.json").read_text())
        self.config_path = self.root / "configs/maf.json"
        self.config_path.parent.mkdir(parents=True)
        source = self.root / self.config["source_directory"]
        source.mkdir(parents=True)
        original_config = PROJECT / self.config["source_directory"] / self.config["inference_config"]
        (source / self.config["inference_config"]).write_text(original_config.read_text())
        self.save_config()

    def save_config(self):
        self.config_path.write_text(json.dumps(self.config))

    def runner(self, **kwargs):
        return DEEMCRunner(project_root=self.root, device="cpu", **kwargs)

    def test_dataset_and_protected_attribute_are_not_silently_substituted(self):
        with self.assertRaisesRegex(ValueError, "MovieLens"):
            self.runner(dataset_name="adult")
        with self.assertRaisesRegex(ValueError, "protected attribute"):
            self.runner(protected="race")

    def test_reference_baseline_and_source_location_are_checked(self):
        self.config["baseline"] = "unfair_glocalk"
        self.save_config()
        with self.assertRaisesRegex(ValueError, "MF reference"):
            self.runner()
        self.config["baseline"] = "mf_reference"
        self.config["source_directory"] = "../other_project"
        self.save_config()
        with self.assertRaisesRegex(ValueError, "inside the submission"):
            self.runner()

    def test_invalid_threshold_and_threads_fail_without_inference(self):
        for threshold in (0, 6, float("nan")):
            self.config["classification_threshold"] = threshold
            self.save_config()
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "classification_threshold"):
                    self.runner()
        self.config["classification_threshold"] = 3.0
        self.config["threads"] = 0
        self.save_config()
        with self.assertRaisesRegex(ValueError, "threads"):
            self.runner().run()

    def test_heldout_rows_use_original_ids_and_do_not_label_missing_values(self):
        # IDs are intentionally nonconsecutive to expose index/ID confusion.
        users = np.array([11, 20, 30, 44])
        movies = np.array([8, 12, 21])
        test = np.array([[0, 2, 0, 0], [3, 0, 0, 0], [0, 0, 5, 1]], dtype=np.float32)
        test_mask = (test != 0).astype(np.float32)
        train = np.full((3, 4), 4, dtype=np.float32)
        train[test_mask == 1] = 0
        groups = (np.array(["M", "F", "F", "M"]),
                  np.array(["male_preferred", "other", "female_preferred"]))
        inputs = (train, (train > 0).astype(np.float32), test, test_mask, users, movies, groups)
        truth, mi, ui = self.runner()._aif_test(inputs)
        self.assertEqual(len(truth.labels), 4)
        self.assertEqual(truth.instance_names, [
            "user_20:movie_8", "user_11:movie_12", "user_30:movie_21", "user_44:movie_21"
        ])
        np.testing.assert_array_equal(truth.labels.ravel(), [0, 1, 1, 0])
        np.testing.assert_array_equal(truth.protected_attributes.ravel(), [0, 1, 0, 1])
        np.testing.assert_array_equal(mi, [0, 1, 2, 2])
        np.testing.assert_array_equal(ui, [1, 0, 2, 3])
        self.assertEqual(set(truth.feature_names), {
            "male_preferred_genre", "female_preferred_genre", "sex"
        })

    def test_final_blend_weights_and_clipping_order(self):
        g1 = np.array([[1, 5, 6]], dtype=np.float32)
        g2 = np.array([[3, 3, 8]], dtype=np.float32)
        mf = np.array([[4, 2, -2]], dtype=np.float32)
        actual = blend([g1, g2], mf, 0.15)
        # Hand-calculated from GLocal-K averages [2, 4, 7] and MF weight15%.
        np.testing.assert_allclose(actual, [[2.3, 3.7, 5.65]], atol=1e-6, rtol=0)
        self.assertEqual(actual.dtype, np.float32)
        # Clipping must happen after blending, not separately per component.
        self.assertGreater(actual[0, 2], 5)


if __name__ == "__main__":
    unittest.main()
