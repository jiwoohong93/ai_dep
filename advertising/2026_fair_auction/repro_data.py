"""Locked reference metadata and input handling for the standalone run."""

from __future__ import annotations

import hashlib
import json
import os
import pickle
from pathlib import Path
from typing import Sequence

import numpy as np


CODEBASE_ROOT = Path(__file__).resolve().parent
REFERENCE_ROOT = CODEBASE_ROOT / "reference"
RESULT_NAME = "experiment_gradient_algorithm_Result"
CONSTRAINTS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5)
TARGET_CONSTRAINT = 0.5
EVALUATOR_SEED = 42
EXPECTED_SCORE = 0.9806526169472732
EXPECTED_RATIO_SHA256 = (
    "cacbc002fc34fad48f0d10725720a5d50774a0283016ad017b61291280af9db0"
)
EXPECTED_REFERENCE_HASHES = {
    "environment.json": (
        "dda62003dcb7bc8e57112fe00fc4a3eca2cf30d7782843ff14528eb00db405bd"
    ),
    "expected_candidate_shifts.json": (
        "8c23705dc8423524e58ac3070b939acc8c5f3b53cadf3ea3a5cdb623fd2ba817"
    ),
    "original_generation_config.json": (
        "7ae72c7eb4bfe0d6ca351783e90a34b45be4447cf18684f0370c7f600ccd9aeb"
    ),
    "expected_completion.json": (
        "d41a2b5529c0a79530c135a575bc58d9ccda00cefbaed1f74996964ba117d8d5"
    ),
    "sample_manifest.json": (
        "6f6d572006a53a442369fb0b1a80b75ca6da1eb7ba23fb2fd783eba1b45e1cd4"
    ),
    "revenue_ratio_mini": EXPECTED_RATIO_SHA256,
    "revenue_ratio_summary_mini.json": (
        "ddcc4df8c2cffb9269d915f7bf853aca3e97d6673e69079c26fabef4ac69f45d"
    ),
}
GENERATOR_SOURCE_FILES = (
    "advertiser.py",
    "coverage.py",
    "generate_candidates.py",
    "payment_refinement.py",
    "repro_data.py",
)


class ReproductionError(RuntimeError):
    """Raised when a locked input or reproduced output violates the contract."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ReproductionError(f"cannot read JSON object {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ReproductionError(f"expected JSON object: {path}")
    return value


def write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_pickle(path: Path):
    try:
        with path.open("rb") as source:
            return pickle.load(source, encoding="latin1")
    except (OSError, pickle.PickleError, EOFError) as exc:
        raise ReproductionError(f"cannot load trusted pickle {path}: {exc}") from exc


def assert_reference_integrity() -> None:
    for filename, expected in EXPECTED_REFERENCE_HASHES.items():
        path = REFERENCE_ROOT / filename
        if not path.is_file() or path.is_symlink():
            raise ReproductionError(f"missing regular reference artifact: {path}")
        actual = sha256(path)
        if actual != expected:
            raise ReproductionError(
                f"reference checksum mismatch for {filename}: "
                f"expected {expected}, got {actual}"
            )


def generation_config() -> dict:
    assert_reference_integrity()
    return read_json(REFERENCE_ROOT / "original_generation_config.json")


def candidate_contract(pairs: Sequence[tuple[int, int]]) -> dict:
    """Return the canonical, relocation-independent generator contract."""

    reference = generation_config()
    return {
        "schema_version": 1,
        "reference_generation_config_sha256": EXPECTED_REFERENCE_HASHES[
            "original_generation_config.json"
        ],
        "constraint": float(reference["constraint"]),
        "pairs": [list(pair) for pair in pairs],
        "train_seeds": [int(seed) for seed in reference["train_seeds"]],
        "validation_seeds": [
            int(seed) for seed in reference["validation_seeds"]
        ],
        "optimizer": reference["optimizer"],
        "source_sha256": {
            filename: sha256(CODEBASE_ROOT / filename)
            for filename in GENERATOR_SOURCE_FILES
        },
    }


def locked_pairs() -> list[tuple[int, int]]:
    config = generation_config()
    pairs = [tuple(int(value) for value in pair) for pair in config["pairs"]]
    sample = read_json(REFERENCE_ROOT / "sample_manifest.json")
    sample_pairs = [
        tuple(int(value) for value in pair) for pair in sample["key_pairs"]
    ]
    if (
        sample.get("seed") != EVALUATOR_SEED
        or sample.get("sample_fraction") != 0.1
        or sample.get("num_candidates") != 3130
        or sample.get("num_sampled") != 313
    ):
        raise ReproductionError("sample manifest metadata differs from seed-42 mini")
    if pairs != sample_pairs or len(pairs) != 313 or len(set(pairs)) != 313:
        raise ReproductionError("locked generation and sample cohorts disagree")
    if pairs != sorted(pairs):
        raise ReproductionError("locked mini cohort is not sorted")
    return pairs


def expected_statuses() -> dict[tuple[int, int], str]:
    completion = read_json(REFERENCE_ROOT / "expected_completion.json")
    if (
        completion.get("finalized") is not True
        or completion.get("full_mini_cohort") is not True
        or completion.get("pair_count") != 313
        or completion.get("config_sha256")
        != EXPECTED_REFERENCE_HASHES["original_generation_config.json"]
    ):
        raise ReproductionError("reference completion manifest is not finalized")
    statuses = {
        tuple(int(value) for value in item["key_pair"]): str(item["status"])
        for item in completion["pairs"]
    }
    if set(statuses) != set(locked_pairs()):
        raise ReproductionError("reference status cohort does not match mini cohort")
    return statuses


def expected_candidate_shifts() -> dict[tuple[int, int], np.ndarray]:
    value = read_json(REFERENCE_ROOT / "expected_candidate_shifts.json")
    if (
        value.get("schema_version") != 1
        or value.get("accepted_count") != 281
        or value.get("source_completion_sha256")
        != EXPECTED_REFERENCE_HASHES["expected_completion.json"]
    ):
        raise ReproductionError("reference candidate-shift manifest is invalid")
    shifts = {}
    for item in value.get("pairs", []):
        pair = tuple(int(key) for key in item["key_pair"])
        shift = np.asarray(item["shift"], dtype=float)
        if pair in shifts or shift.ndim != 2 or shift.shape[0] != 2:
            raise ReproductionError("reference candidate-shift entry is invalid")
        shifts[pair] = shift
    accepted_pairs = {
        pair for pair, status in expected_statuses().items() if status == "accepted"
    }
    if set(shifts) != accepted_pairs:
        raise ReproductionError("reference candidate shifts differ from accepted cohort")
    return shifts


def baseline_path(data_root: Path, pair: tuple[int, int]) -> Path:
    return data_root / f"keys-{pair[0]}-{pair[1]}" / RESULT_NAME


def load_baseline(data_root: Path, pair: tuple[int, int]) -> dict:
    value = load_pickle(baseline_path(data_root, pair))
    if not isinstance(value, dict):
        raise ReproductionError(f"baseline result for {pair} is not a dictionary")
    required = {"adv", "constraints", "numAdv", "result_shift"}
    missing = sorted(required.difference(value))
    if missing:
        raise ReproductionError(f"baseline result for {pair} misses keys {missing}")
    constraints = np.asarray(value["constraints"], dtype=float)
    if constraints.shape != (len(CONSTRAINTS),) or not np.allclose(
        constraints, CONSTRAINTS, rtol=0.0, atol=1e-12
    ):
        raise ReproductionError(
            f"baseline result for {pair} has unexpected constraints"
        )
    advertisers = value["adv"]
    if len(advertisers) != int(value["numAdv"]) or len(advertisers) < 2:
        raise ReproductionError(f"baseline advertiser count is invalid for {pair}")
    if len({int(advertiser.adv_id) for advertiser in advertisers}) != len(
        advertisers
    ):
        raise ReproductionError(f"baseline advertiser IDs are not unique for {pair}")
    return value


def constraint_index(result: dict, constraint: float) -> int:
    constraints = np.asarray(result["constraints"], dtype=float)
    matches = np.flatnonzero(
        np.isclose(constraints, constraint, rtol=0.0, atol=1e-12)
    )
    if matches.size != 1:
        raise ReproductionError(
            f"constraint {constraint:g} was not found exactly once"
        )
    return int(matches[0])


def stored_shift(result: dict, constraint: float) -> np.ndarray:
    index = constraint_index(result, constraint)
    shift = np.asarray(result["result_shift"][index], dtype=float).squeeze()
    expected = (2, int(result["numAdv"]))
    if shift.shape != expected or not np.all(np.isfinite(shift)):
        raise ReproductionError(
            f"stored ell={constraint:g} shift has shape {shift.shape}, "
            f"expected {expected}"
        )
    return shift


def _entry_path(data_root: Path, entry: dict) -> Path:
    relative = Path(str(entry["path"]))
    if not relative.parts or relative.parts[0] != "data":
        raise ReproductionError(f"unexpected input path in manifest: {relative}")
    return data_root.joinpath(*relative.parts[1:])


def _verify_entry(data_root: Path, entry: dict) -> None:
    path = _entry_path(data_root, entry)
    if not path.is_file() or path.is_symlink():
        raise ReproductionError(f"missing regular locked input: {path}")
    expected_size = int(entry["size_bytes"])
    actual_size = path.stat().st_size
    if actual_size != expected_size:
        raise ReproductionError(
            f"input size mismatch for {path}: expected {expected_size}, got {actual_size}"
        )
    actual_hash = sha256(path)
    if actual_hash != entry["sha256"]:
        raise ReproductionError(
            f"input checksum mismatch for {path}: "
            f"expected {entry['sha256']}, got {actual_hash}"
        )


def verify_inputs(
    data_root: Path,
    pairs: Sequence[tuple[int, int]] | None = None,
) -> dict:
    """Verify every baseline and coverage array used by the requested cohort.

    Pickle is executable data.  This check intentionally happens before any
    baseline pickle is loaded by the generator or evaluator.
    """

    config = generation_config()
    selected = list(locked_pairs() if pairs is None else pairs)
    selected_set = set(selected)
    if not selected_set or not selected_set.issubset(set(locked_pairs())):
        raise ReproductionError("input verification requested an invalid cohort")

    baseline_by_pair = {
        tuple(int(value) for value in entry["key_pair"]): entry
        for entry in config["input_artifacts"]
    }
    if len(baseline_by_pair) != len(config["input_artifacts"]):
        raise ReproductionError("baseline input manifest contains duplicate pairs")
    baseline_entries = []
    for index, pair in enumerate(selected, start=1):
        try:
            entry = baseline_by_pair[pair]
        except KeyError as exc:
            raise ReproductionError(
                f"baseline input manifest is missing pair {pair}"
            ) from exc
        _verify_entry(data_root, entry)
        baseline_entries.append(entry)
        if index % 25 == 0 or index == len(selected):
            print(
                f"verified baseline inputs: {index}/{len(selected)}",
                flush=True,
            )

    # Baseline pickles are loaded only after their individual trusted hash has
    # passed. Their retained advertiser IDs define the exact coverage arrays.
    coverage_by_path = {
        str(entry["path"]): entry
        for entry in config["coverage_input_artifacts"]
        if str(entry["path"]).endswith(
            ("/pdf_array_virtual_valuation", "/cdf_array_virtual_valuation")
        )
    }
    coverage_entries_by_path = {}
    for pair in selected:
        baseline = load_baseline(data_root, pair)
        advertiser_ids = [int(advertiser.adv_id) for advertiser in baseline["adv"]]
        for key in pair:
            for advertiser_id in advertiser_ids:
                for filename in (
                    "pdf_array_virtual_valuation",
                    "cdf_array_virtual_valuation",
                ):
                    relative = f"data/keys-{key}-adv{advertiser_id}/{filename}"
                    try:
                        coverage_entries_by_path[relative] = coverage_by_path[relative]
                    except KeyError as exc:
                        raise ReproductionError(
                            f"coverage input manifest is missing {relative}"
                        ) from exc

    coverage_entries = list(coverage_entries_by_path.values())
    for index, entry in enumerate(coverage_entries, start=1):
        _verify_entry(data_root, entry)
        if index % 100 == 0 or index == len(coverage_entries):
            print(
                "verified coverage inputs: "
                f"{index}/{len(coverage_entries)}",
                flush=True,
            )
    entries = baseline_entries + coverage_entries
    return {
        "pair_count": len(selected),
        "file_count": len(entries),
        "size_bytes": sum(int(entry["size_bytes"]) for entry in entries),
    }


def select_pairs(limit: int | None = None) -> list[tuple[int, int]]:
    pairs = locked_pairs()
    if limit is None:
        return pairs
    if limit <= 0 or limit > len(pairs):
        raise ReproductionError(f"limit must be in [1, {len(pairs)}]")
    return pairs[:limit]


def pair_result_path(candidate_root: Path, pair: tuple[int, int]) -> Path:
    return candidate_root / "pairs" / f"keys-{pair[0]}-{pair[1]}.json"


def read_candidate(candidate_root: Path, pair: tuple[int, int]) -> dict:
    path = pair_result_path(candidate_root, pair)
    value = read_json(path)
    if value.get("key_pair") != list(pair):
        raise ReproductionError(f"candidate key-pair mismatch in {path}")
    return value


def validate_candidate_value(value: dict, pair: tuple[int, int]) -> dict:
    """Validate one compact candidate independently of its completion manifest."""

    if value.get("schema_version") != 1:
        raise ReproductionError(f"invalid candidate schema for {pair}")
    if value.get("key_pair") != list(pair):
        raise ReproductionError(f"candidate key-pair mismatch for {pair}")
    status = value.get("status")
    if status not in ("accepted", "rejected", "error"):
        raise ReproductionError(f"invalid candidate status for {pair}: {status}")
    accepted = value.get("accepted")
    if type(accepted) is not bool or accepted is not (status == "accepted"):
        raise ReproductionError(f"candidate accepted flag differs for {pair}")
    if not isinstance(value.get("reason"), str) or not value["reason"]:
        raise ReproductionError(f"candidate reason is invalid for {pair}")
    if status == "accepted" and value.get("candidate_shift") is None:
        raise ReproductionError(f"accepted candidate has no shift for {pair}")
    if status != "accepted" and value.get("candidate_shift") is not None:
        raise ReproductionError(f"non-accepted candidate has a shift for {pair}")
    if status != "error":
        advertiser_ids = value.get("advertiser_ids")
        if (
            not isinstance(advertiser_ids, list)
            or len(advertiser_ids) < 2
            or not all(isinstance(item, int) for item in advertiser_ids)
            or len(set(advertiser_ids)) != len(advertiser_ids)
        ):
            raise ReproductionError(f"candidate advertiser IDs are invalid for {pair}")
        if status == "accepted":
            try:
                shift = np.asarray(value["candidate_shift"], dtype=float)
            except (TypeError, ValueError) as exc:
                raise ReproductionError(
                    f"candidate shift is malformed for {pair}"
                ) from exc
            expected_shape = (2, len(advertiser_ids))
            if (
                shift.shape != expected_shape
                or not np.all(np.isfinite(shift))
                or not np.array_equal(shift[:, -1], np.zeros(2))
            ):
                raise ReproductionError(f"candidate shift is invalid for {pair}")
    return value
