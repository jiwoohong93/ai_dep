"""Unit and locked-data smoke tests for the standalone reproduction."""

from __future__ import annotations

import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from coverage import CoverageModel
from evaluate import _get_revenue_array, evaluate_candidates, validate_evaluation
from explore import (
    build_sample_manifest,
    run_exploration,
    sample_pairs,
    verify_input_snapshot,
)
from generate_candidates import generate_candidates
from metric import calculate_reference_metric
from payment_refinement import (
    CachedPaymentScorer,
    canonicalize_shift,
    original_fairness_margins,
)
from repro_data import (
    CODEBASE_ROOT,
    CONSTRAINTS,
    EXPECTED_RATIO_SHA256,
    EXPECTED_SCORE,
    REFERENCE_ROOT,
    ReproductionError,
    expected_statuses,
    load_baseline,
    locked_pairs,
    read_json,
    sha256,
    stored_shift,
    verify_inputs,
    write_json_atomic,
)


class _SyntheticAdvertiser:
    def __init__(self, advertiser_index: int) -> None:
        self.index = advertiser_index
        self.adv_id = advertiser_index
        self.range_phi_min = [-100.0, -100.0]
        self.inv_phi = [self._inverse_0, self._inverse_1]

    def bid2(self, attribute: int, iterations: int):
        quantile = np.random.rand(int(iterations))
        location = 0.1 * self.index + 0.05 * attribute
        scale = 1.0 + 0.2 * self.index + 0.1 * attribute
        bid = location + scale * quantile
        density = 1.0 / scale
        virtual = bid - (1.0 - quantile) / (density + 1.0 / 10_000.0)
        return bid, virtual

    @staticmethod
    def _inverse_0(value):
        return 0.4 + 0.45 * np.asarray(value)

    @staticmethod
    def _inverse_1(value):
        return 0.5 + 0.35 * np.asarray(value)


class ReferenceContractTest(unittest.TestCase):
    def test_reference_score_and_hash(self):
        result = calculate_reference_metric()
        self.assertEqual(result["score"], EXPECTED_SCORE)
        self.assertEqual(
            sha256(REFERENCE_ROOT / "revenue_ratio_mini"),
            EXPECTED_RATIO_SHA256,
        )

    def test_reference_acceptance_counts(self):
        statuses = expected_statuses().values()
        self.assertEqual(sum(status == "accepted" for status in statuses), 281)
        self.assertEqual(sum(status == "rejected" for status in statuses), 32)

    def test_quick_command_works_outside_codebase_cwd(self):
        with tempfile.TemporaryDirectory() as temporary:
            completed = subprocess.run(
                [
                    sys.executable,
                    str(CODEBASE_ROOT / "reproduce.py"),
                    "quick",
                    "--score-only",
                ],
                cwd=temporary,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
        self.assertEqual(completed.stdout.strip(), f"{EXPECTED_SCORE:.16f}")


class CoreSemanticsTest(unittest.TestCase):
    def test_cached_scorer_matches_evaluator_payment_order(self):
        advertisers = [_SyntheticAdvertiser(index) for index in range(3)]
        shift = np.asarray(
            [[0.25, -0.15, 0.4], [-0.2, 0.1, -0.35]], dtype=float
        )
        seed = 1_703
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            expected = np.zeros(10_000, dtype=float)
            for attribute in range(2):
                expected += np.asarray(
                    _get_revenue_array(
                        advertisers,
                        shift[attribute].reshape(-1, 1),
                        attribute,
                    ),
                    dtype=float,
                )
        finally:
            np.random.set_state(state)
        scorer = CachedPaymentScorer(advertisers, [seed])
        np.testing.assert_array_equal(
            scorer.payment_vector(shift, seed), expected
        )

    def test_shift_gauge_and_fairness_definition(self):
        shift = np.asarray([[3.0, 1.0, 2.0], [-1.0, 4.0, 0.5]])
        fixed = canonicalize_shift(shift)
        np.testing.assert_array_equal(fixed[:, -1], np.zeros(2))
        coverage = np.asarray([[0.2, 0.6], [0.2, 0.4]])
        np.testing.assert_allclose(
            original_fairness_margins(coverage, ell=0.5),
            [0.0, 0.1, 0.0, -0.1],
        )

    def test_exploratory_sampler_is_seeded_and_sorted(self):
        pool = [(index, index + 1) for index in range(100)]
        first = sample_pairs(pool, 43, 0.1)
        second = sample_pairs(list(reversed(pool)), 43, 0.1)
        different = sample_pairs(pool, 44, 0.1)
        self.assertEqual(first, second)
        self.assertEqual(first, sorted(first))
        self.assertEqual(len(first), 10)
        self.assertNotEqual(first, different)

    def test_exploratory_input_snapshot_rejects_mutation(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_root = Path(temporary)
            path = data_root / "keys-1-2" / "experiment_gradient_algorithm_Result"
            path.parent.mkdir(parents=True)
            advertisers = [_SyntheticAdvertiser(0), _SyntheticAdvertiser(1)]
            payload = pickle.dumps(
                {
                    "adv": advertisers,
                    "constraints": list(CONSTRAINTS),
                    "numAdv": len(advertisers),
                    "result_shift": [np.zeros((2, 2)) for _ in CONSTRAINTS],
                }
            )
            path.write_bytes(payload)
            coverage_entries = []
            for key in (1, 2):
                for advertiser_id in (0, 1):
                    for filename in (
                        "cdf_array_virtual_valuation",
                        "pdf_array_virtual_valuation",
                    ):
                        coverage_path = (
                            data_root / f"keys-{key}-adv{advertiser_id}" / filename
                        )
                        coverage_path.parent.mkdir(parents=True, exist_ok=True)
                        coverage_path.write_bytes(b"coverage")
                        coverage_entries.append(
                            {
                                "path": coverage_path.relative_to(data_root).as_posix(),
                                "size_bytes": coverage_path.stat().st_size,
                                "sha256": sha256(coverage_path),
                            }
                        )
            coverage_entries.sort(key=lambda entry: entry["path"])
            size_bytes = path.stat().st_size + sum(
                entry["size_bytes"] for entry in coverage_entries
            )
            manifest = {
                "schema_version": 1,
                "mode": "exploratory_input_snapshot",
                "sample_manifest_sha256": "a" * 64,
                "pair_count": 1,
                "file_count": 1 + len(coverage_entries),
                "size_bytes": size_bytes,
                "baseline_inputs": [
                    {
                        "key_pair": [1, 2],
                        "path": "keys-1-2/experiment_gradient_algorithm_Result",
                        "size_bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                ],
                "coverage_inputs": coverage_entries,
            }
            verify_input_snapshot(data_root, manifest, [(1, 2)], "a" * 64)
            omitted = dict(manifest)
            omitted["coverage_inputs"] = coverage_entries[:-1]
            omitted["file_count"] -= 1
            omitted["size_bytes"] -= coverage_entries[-1]["size_bytes"]
            with self.assertRaisesRegex(ReproductionError, "exact required file set"):
                verify_input_snapshot(data_root, omitted, [(1, 2)], "a" * 64)
            path.write_bytes(payload + b"changed")
            with self.assertRaisesRegex(ReproductionError, "changed after snapshot"):
                verify_input_snapshot(data_root, manifest, [(1, 2)], "a" * 64)

    def test_exploratory_resume_rejects_missing_upstream_manifests(self):
        with tempfile.TemporaryDirectory() as temporary:
            work_root = Path(temporary) / "run"
            (work_root / "candidates").mkdir(parents=True)
            with self.assertRaisesRegex(
                ReproductionError,
                "without pre-existing source/sample/input manifests",
            ):
                run_exploration(
                    Path(temporary) / "data",
                    Path(temporary) / "implicit_fairness",
                    work_root,
                    sample_seed=43,
                    resume=True,
                )


DATA_ROOT = Path(
    os.environ.get("BEST_MINI_DATA_ROOT", str(CODEBASE_ROOT.parent / "data"))
).expanduser().resolve()
HAS_LOCKED_DATA = (
    DATA_ROOT / "keys-1-13" / "experiment_gradient_algorithm_Result"
).is_file()
COHORT_SOURCE = Path(
    os.environ.get(
        "BEST_MINI_COHORT_SOURCE",
        str(CODEBASE_ROOT.parent / "implicit_fairness"),
    )
).expanduser().resolve()
HAS_COHORT_SOURCE = COHORT_SOURCE.is_file()


@unittest.skipUnless(HAS_COHORT_SOURCE, "trusted cohort source is unavailable")
class ExploratoryCohortTest(unittest.TestCase):
    def test_seed42_sampling_recovers_the_locked_cohort(self):
        manifest, pairs = build_sample_manifest(
            COHORT_SOURCE,
            sample_seed=42,
            sample_fraction=0.1,
            limit=None,
        )
        self.assertEqual(pairs, locked_pairs())
        self.assertEqual(manifest["num_candidates"], 3_130)
        self.assertEqual(manifest["num_sampled"], 313)
        self.assertNotIn("evaluator_seed", manifest)

    def test_seed43_is_a_distinct_reproducible_cohort(self):
        first, pairs = build_sample_manifest(
            COHORT_SOURCE,
            sample_seed=43,
            sample_fraction=0.1,
            limit=None,
        )
        second, repeated = build_sample_manifest(
            COHORT_SOURCE,
            sample_seed=43,
            sample_fraction=0.1,
            limit=None,
        )
        self.assertEqual(first, second)
        self.assertEqual(pairs, repeated)
        self.assertEqual(len(pairs), 313)
        self.assertEqual(len(set(pairs).intersection(locked_pairs())), 28)


@unittest.skipUnless(HAS_LOCKED_DATA, "locked processed baseline data is unavailable")
class LockedDataSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pair = (1, 13)
        verify_inputs(DATA_ROOT, [cls.pair])
        cls.temporary = tempfile.TemporaryDirectory()
        root = Path(cls.temporary.name)
        cls.candidate_root = root / "candidates"
        cls.evaluation_root = root / "evaluation"
        cls.completion = generate_candidates(
            DATA_ROOT,
            cls.candidate_root,
            [cls.pair],
            workers=1,
        )
        cls.summary = evaluate_candidates(
            DATA_ROOT,
            cls.candidate_root,
            cls.evaluation_root,
            [cls.pair],
        )

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_minimal_coverage_is_bitwise_equal_to_locked_original(self):
        result = load_baseline(DATA_ROOT, self.pair)
        model = CoverageModel(
            DATA_ROOT,
            self.pair,
            [advertiser.adv_id for advertiser in result["adv"]],
        )
        expected = np.asarray(
            [
                [
                    0.38640394022169083,
                    0.20582504472198357,
                    0.237343809604069,
                    0.17289309099774502,
                ],
                [
                    0.386678602372696,
                    0.20413860523552746,
                    0.23647141911608988,
                    0.1726526210655735,
                ],
            ]
        )
        np.testing.assert_array_equal(model(stored_shift(result, 0.5)), expected)

    def test_candidate_shift_is_bitwise_equal_to_accepted_run(self):
        from repro_data import read_candidate

        candidate = read_candidate(self.candidate_root, self.pair)
        expected = np.asarray(
            [
                [0.3691788720825292, -0.6698960234016234, -0.8368823982131363, 0.0],
                [0.38332805694303995, 0.3506894871433786, -2.683176968841776, 0.0],
            ]
        )
        self.assertEqual(candidate["status"], "accepted")
        np.testing.assert_array_equal(candidate["candidate_shift"], expected)

    def test_one_pair_evaluator_matches_original(self):
        expected_means = np.asarray(
            [
                1.0131442790260314,
                1.018105887280039,
                1.0170907762292034,
                1.0160232054405736,
                1.0047007940737211,
                1.0024250499839062,
                1.0045143013451694,
            ]
        )
        np.testing.assert_array_equal(
            self.summary["revenue_ratio_mean"], expected_means
        )
        self.assertEqual(
            self.completion["status_counts"],
            {"accepted": 1, "rejected": 0, "error": 0},
        )

    def test_evaluator_seed_is_explicit_and_validated(self):
        alternate_root = Path(self.temporary.name) / "evaluation-seed-43"
        contract_sha256 = "a" * 64
        summary = evaluate_candidates(
            DATA_ROOT,
            self.candidate_root,
            alternate_root,
            [self.pair],
            evaluator_seed=43,
            evaluation_contract_sha256=contract_sha256,
        )
        self.assertEqual(summary["seed"], 43)
        self.assertEqual(summary["evaluation_contract_sha256"], contract_sha256)
        self.assertNotEqual(
            summary["revenue_ratio_mean"],
            self.summary["revenue_ratio_mean"],
        )
        validate_evaluation(
            alternate_root,
            [self.pair],
            evaluator_seed=43,
            evaluation_contract_sha256=contract_sha256,
        )
        with self.assertRaisesRegex(ReproductionError, "seed differs"):
            validate_evaluation(
                alternate_root,
                [self.pair],
                evaluator_seed=42,
                evaluation_contract_sha256=contract_sha256,
            )
        with self.assertRaisesRegex(ReproductionError, "contract checksum differs"):
            validate_evaluation(
                alternate_root,
                [self.pair],
                evaluator_seed=43,
                evaluation_contract_sha256="b" * 64,
            )

    def test_completed_candidate_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "candidates"
            shutil.copytree(self.candidate_root, copied)
            pair_path = copied / "pairs" / "keys-1-13.json"
            value = read_json(pair_path)
            value["candidate_shift"][0][0] += 0.01
            write_json_atomic(pair_path, value)
            with self.assertRaisesRegex(ReproductionError, "pair statuses differ"):
                generate_candidates(
                    DATA_ROOT,
                    copied,
                    [self.pair],
                    workers=1,
                    resume=True,
                )

    def test_completed_evaluation_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            copied = Path(temporary) / "evaluation"
            shutil.copytree(self.evaluation_root, copied)
            ratio_path = copied / "revenue_ratio_mini"
            payload = bytearray(ratio_path.read_bytes())
            payload[-1] ^= 1
            ratio_path.write_bytes(payload)
            with self.assertRaisesRegex(ReproductionError, "ratio checksum differs"):
                validate_evaluation(copied, [self.pair])


if __name__ == "__main__":
    unittest.main()
