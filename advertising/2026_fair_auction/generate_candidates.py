"""Regenerate compact ell=0.5 payment-refinement candidates."""

from __future__ import annotations

import time
import traceback
import fcntl
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Sequence

import numpy as np

from coverage import CoverageModel
from payment_refinement import (
    PaymentRefinementConfig,
    PaymentScoringError,
    refine_payment,
)
from repro_data import (
    ReproductionError,
    candidate_contract,
    expected_candidate_shifts,
    expected_statuses,
    generation_config,
    load_baseline,
    locked_pairs,
    pair_result_path,
    read_candidate,
    read_json,
    sha256,
    stored_shift,
    validate_candidate_value,
    write_json_atomic,
)


TARGET_CONSTRAINT = 0.5
WARM_START_CONSTRAINT = 0.45


def _run_pair(
    data_root_text: str,
    candidate_root_text: str,
    pair: tuple[int, int],
    train_seeds: tuple[int, ...],
    validation_seeds: tuple[int, ...],
    optimizer_values: dict,
) -> dict:
    started = time.time()
    data_root = Path(data_root_text)
    candidate_root = Path(candidate_root_text)
    path = pair_result_path(candidate_root, pair)
    try:
        baseline = load_baseline(data_root, pair)
        advertisers = baseline["adv"]
        advertiser_ids = [int(advertiser.adv_id) for advertiser in advertisers]
        coverage = CoverageModel(data_root, pair, advertiser_ids)
        current = stored_shift(baseline, TARGET_CONSTRAINT)
        previous = stored_shift(baseline, WARM_START_CONSTRAINT)
        config_values = dict(optimizer_values)
        config_values["perturbation_scales"] = tuple(
            config_values["perturbation_scales"]
        )
        config = PaymentRefinementConfig(**config_values)
        try:
            refined = refine_payment(
                advertisers,
                current,
                current,
                previous,
                ell=TARGET_CONSTRAINT,
                coverage_function=coverage,
                train_seeds=train_seeds,
                validation_seeds=validation_seeds,
                config=config,
            )
        except PaymentScoringError as exc:
            value = {
                "schema_version": 1,
                "key_pair": list(pair),
                "advertiser_ids": advertiser_ids,
                "status": "rejected",
                "accepted": False,
                "reason": "baseline_payment_unscorable",
                "payment_error": str(exc),
                "elapsed_seconds": time.time() - started,
            }
        else:
            diagnostics = refined.to_dict()
            diagnostics.pop("shift", None)
            value = {
                "schema_version": 1,
                "key_pair": list(pair),
                "advertiser_ids": advertiser_ids,
                "status": "accepted" if refined.accepted else "rejected",
                "accepted": bool(refined.accepted),
                "reason": refined.reason,
                "candidate_shift": (
                    refined.shift.tolist() if refined.accepted else None
                ),
                "diagnostics": diagnostics,
                "elapsed_seconds": time.time() - started,
            }
    except Exception as exc:  # preserve a resumable per-pair failure record
        value = {
            "schema_version": 1,
            "key_pair": list(pair),
            "status": "error",
            "accepted": False,
            "reason": str(exc),
            "error_type": type(exc).__name__,
            "traceback": traceback.format_exc(),
            "elapsed_seconds": time.time() - started,
        }
    write_json_atomic(path, value)
    return value


def _validate_existing(candidate_root: Path, pair: tuple[int, int]) -> dict:
    return validate_candidate_value(read_candidate(candidate_root, pair), pair)


def _validate_completed_run(
    candidate_root: Path,
    pairs: Sequence[tuple[int, int]],
    completion: dict,
) -> dict:
    if completion.get("complete") is not True:
        raise ReproductionError("complete.json does not describe a complete run")
    if completion.get("schema_version") != 1:
        raise ReproductionError("complete.json schema version differs")
    if read_json(candidate_root / "config.json") != candidate_contract(pairs):
        raise ReproductionError("generator source or contract changed during the run")
    if int(completion.get("pair_count", -1)) != len(pairs):
        raise ReproductionError("complete.json pair count differs from the contract")
    if completion.get("config_sha256") != sha256(candidate_root / "config.json"):
        raise ReproductionError("complete.json config checksum differs")
    results = [_validate_existing(candidate_root, pair) for pair in pairs]
    counts = {
        status: sum(value["status"] == status for value in results)
        for status in ("accepted", "rejected", "error")
    }
    if counts["error"] != 0 or completion.get("status_counts") != counts:
        raise ReproductionError("complete.json status counts differ from pair files")
    completion_pairs = completion.get("pairs")
    expected_pairs = [
        {
            "key_pair": list(pair),
            "status": value["status"],
            "result_sha256": sha256(pair_result_path(candidate_root, pair)),
        }
        for pair, value in zip(pairs, results)
    ]
    if completion_pairs != expected_pairs:
        raise ReproductionError("complete.json pair statuses differ from pair files")
    full_cohort = list(pairs) == locked_pairs()
    if bool(completion.get("full_cohort")) != full_cohort:
        raise ReproductionError("complete.json full-cohort flag differs")
    if full_cohort:
        expected = expected_statuses()
        expected_shifts = expected_candidate_shifts()
        mismatches = [
            (pair, expected[pair], value["status"])
            for pair, value in zip(pairs, results)
            if value["status"] != expected[pair]
        ]
        if mismatches:
            raise ReproductionError(
                f"regenerated acceptance statuses differ: {mismatches[:5]}"
            )
        shift_mismatches = [
            pair
            for pair, value in zip(pairs, results)
            if value["status"] == "accepted"
            and not np.array_equal(
                np.asarray(value["candidate_shift"], dtype=float),
                expected_shifts[pair],
            )
        ]
        if shift_mismatches:
            raise ReproductionError(
                "regenerated accepted shifts differ for pairs: "
                f"{shift_mismatches[:5]}"
            )
    return completion


def _generate_candidates_locked(
    data_root: Path,
    candidate_root: Path,
    pairs: Sequence[tuple[int, int]],
    *,
    workers: int = 2,
    resume: bool = False,
    retry_errors: bool = False,
) -> dict:
    """Generate all requested pair candidates and return a completion summary."""

    if workers not in (1, 2):
        raise ReproductionError("workers must be 1 or 2")
    contract = candidate_contract(pairs)
    config_path = candidate_root / "config.json"
    completion_path = candidate_root / "complete.json"
    if candidate_root.exists():
        if not resume:
            raise ReproductionError(
                f"candidate output already exists: {candidate_root}; use --resume"
            )
        if not config_path.is_file():
            raise ReproductionError("candidate output has no config.json")
        if read_json(config_path) != contract:
            raise ReproductionError("candidate output uses a different contract")
    else:
        (candidate_root / "pairs").mkdir(parents=True)
        write_json_atomic(config_path, contract)

    if completion_path.is_file():
        completion = read_json(completion_path)
        return _validate_completed_run(candidate_root, pairs, completion)

    pending = []
    for pair in pairs:
        path = pair_result_path(candidate_root, pair)
        if not path.exists():
            pending.append(pair)
            continue
        value = _validate_existing(candidate_root, pair)
        if value["status"] == "error" and retry_errors:
            path.unlink()
            pending.append(pair)

    reference = generation_config()
    train_seeds = tuple(int(seed) for seed in reference["train_seeds"])
    validation_seeds = tuple(int(seed) for seed in reference["validation_seeds"])
    optimizer = dict(reference["optimizer"])
    invocation_started = time.time()
    generated = []
    if workers == 1:
        for index, pair in enumerate(pending, start=1):
            value = _run_pair(
                str(data_root),
                str(candidate_root),
                pair,
                train_seeds,
                validation_seeds,
                optimizer,
            )
            generated.append(value)
            print(
                f"generated {index}/{len(pending)} {pair}: {value['status']}",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = {
                executor.submit(
                    _run_pair,
                    str(data_root),
                    str(candidate_root),
                    pair,
                    train_seeds,
                    validation_seeds,
                    optimizer,
                ): pair
                for pair in pending
            }
            for index, future in enumerate(as_completed(futures), start=1):
                value = future.result()
                generated.append(value)
                print(
                    f"generated {index}/{len(pending)} {futures[future]}: "
                    f"{value['status']}",
                    flush=True,
                )

    results = [_validate_existing(candidate_root, pair) for pair in pairs]
    counts = {
        status: sum(value["status"] == status for value in results)
        for status in ("accepted", "rejected", "error")
    }
    complete = len(results) == len(pairs) and counts["error"] == 0
    full_cohort = list(pairs) == locked_pairs()
    if complete and full_cohort:
        expected = expected_statuses()
        mismatches = [
            (pair, expected[pair], value["status"])
            for pair, value in zip(pairs, results)
            if value["status"] != expected[pair]
        ]
        if mismatches:
            raise ReproductionError(
                f"regenerated acceptance statuses differ: {mismatches[:5]}"
            )

    completion = {
        "schema_version": 1,
        "complete": complete,
        "full_cohort": full_cohort,
        "pair_count": len(pairs),
        "status_counts": counts,
        "config_sha256": sha256(config_path),
        "wall_seconds_this_invocation": time.time() - invocation_started,
        "pair_seconds_this_invocation": sum(
            float(value.get("elapsed_seconds", 0.0)) for value in generated
        ),
        "pairs": [
            {
                "key_pair": list(pair),
                "status": value["status"],
                "result_sha256": sha256(pair_result_path(candidate_root, pair)),
            }
            for pair, value in zip(pairs, results)
        ],
    }
    write_json_atomic(candidate_root / "summary.json", completion)
    if not complete:
        raise ReproductionError(f"candidate generation did not complete: {counts}")
    validated = _validate_completed_run(candidate_root, pairs, completion)
    write_json_atomic(completion_path, completion)
    return validated


def generate_candidates(
    data_root: Path,
    candidate_root: Path,
    pairs: Sequence[tuple[int, int]],
    *,
    workers: int = 2,
    resume: bool = False,
    retry_errors: bool = False,
) -> dict:
    """Run one generator per candidate root, protected by a POSIX file lock."""

    candidate_root.parent.mkdir(parents=True, exist_ok=True)
    lock_path = candidate_root.parent / f".{candidate_root.name}.lock"
    with lock_path.open("a+", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ReproductionError(
                f"another generator is using {candidate_root}"
            ) from exc
        try:
            return _generate_candidates_locked(
                data_root,
                candidate_root,
                pairs,
                workers=workers,
                resume=resume,
                retry_errors=retry_errors,
            )
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
