"""Run the frozen refinement on a newly sampled mini cohort."""

from __future__ import annotations

import math
import pickle
import random
from pathlib import Path
from typing import Sequence

from evaluate import evaluate_candidates, validate_evaluation
from generate_candidates import generate_candidates
from metric import calculate_metric
from repro_data import (
    CODEBASE_ROOT,
    ReproductionError,
    baseline_path,
    load_baseline,
    read_json,
    sha256,
    write_json_atomic,
)


FAIRNESS_THRESHOLD = 0.2
EXPECTED_CANDIDATE_COUNT = 3_130
EXPECTED_COHORT_SOURCE_SHA256 = (
    "7d36d6e5e53430ddc76d54adfc7c02f0508cec140c85ec889da15558d754594f"
)
MAX_SEED = 2**32 - 1
EXPLORATORY_SOURCE_FILES = (
    "advertiser.py",
    "coverage.py",
    "evaluate.py",
    "explore.py",
    "generate_candidates.py",
    "metric.py",
    "payment_refinement.py",
    "repro_data.py",
    "reproduce.py",
)


def _validate_seed(value: int, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ReproductionError(f"{label} must be an integer")
    if not 0 <= value <= MAX_SEED:
        raise ReproductionError(f"{label} must be in [0, {MAX_SEED}]")
    return value


def _regular_file(path: Path, label: str) -> None:
    if not path.is_file() or path.is_symlink():
        raise ReproductionError(f"missing regular {label}: {path}")


def load_candidate_pool(cohort_source: Path) -> tuple[list[tuple[int, int]], dict]:
    """Load the locked 3,130-pair pool after authenticating its source pickle."""

    _regular_file(cohort_source, "cohort source")
    source_hash = sha256(cohort_source)
    if source_hash != EXPECTED_COHORT_SOURCE_SHA256:
        raise ReproductionError(
            "cohort source checksum differs: "
            f"expected {EXPECTED_COHORT_SOURCE_SHA256}, got {source_hash}"
        )
    try:
        with cohort_source.open("rb") as source:
            value = pickle.load(source, encoding="latin1")
    except (OSError, pickle.PickleError, EOFError) as exc:
        raise ReproductionError(f"cannot load cohort source {cohort_source}: {exc}") from exc
    if not isinstance(value, dict) or "index" not in value or "unbalance" not in value:
        raise ReproductionError("cohort source has an unexpected structure")
    indices = value["index"]
    unbalance = value["unbalance"]
    if len(indices) != len(unbalance):
        raise ReproductionError("cohort source index/value lengths differ")

    pairs = set()
    cutoff = 0.5 - FAIRNESS_THRESHOLD
    for raw_pair, raw_unbalance in zip(indices, unbalance):
        try:
            pair = tuple(int(key) for key in raw_pair)
            score = float(raw_unbalance)
        except (TypeError, ValueError) as exc:
            raise ReproductionError("cohort source contains a malformed entry") from exc
        if len(pair) != 2 or pair[0] < 0 or pair[1] < 0 or not math.isfinite(score):
            raise ReproductionError("cohort source contains an invalid entry")
        if score < cutoff:
            pairs.add(pair)
    ordered = sorted(pairs)
    if len(ordered) != EXPECTED_CANDIDATE_COUNT:
        raise ReproductionError(
            "candidate pool size differs: "
            f"expected {EXPECTED_CANDIDATE_COUNT}, got {len(ordered)}"
        )
    return ordered, {
        "path": cohort_source.name,
        "size_bytes": cohort_source.stat().st_size,
        "sha256": source_hash,
    }


def sample_pairs(
    candidate_pool: Sequence[tuple[int, int]],
    sample_seed: int,
    sample_fraction: float = 0.1,
) -> list[tuple[int, int]]:
    """Match the original mini sampler without coupling it to auction RNG."""

    sample_seed = _validate_seed(sample_seed, "sample seed")
    try:
        fraction = float(sample_fraction)
    except (TypeError, ValueError) as exc:
        raise ReproductionError("sample fraction must be numeric") from exc
    if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
        raise ReproductionError("sample fraction must be in (0, 1]")
    ordered = sorted(set(candidate_pool))
    if not ordered:
        raise ReproductionError("candidate pool is empty")
    sample_size = max(1, round(len(ordered) * fraction))
    sampled = random.Random(sample_seed).sample(ordered, sample_size)
    sampled.sort()
    return sampled


def build_sample_manifest(
    cohort_source: Path,
    sample_seed: int,
    sample_fraction: float,
    limit: int | None,
) -> tuple[dict, list[tuple[int, int]]]:
    pool, source = load_candidate_pool(cohort_source)
    sample_seed = _validate_seed(sample_seed, "sample seed")
    sampled = sample_pairs(pool, sample_seed, sample_fraction)
    if limit is None:
        selected = sampled
    else:
        if limit <= 0 or limit > len(sampled):
            raise ReproductionError(f"limit must be in [1, {len(sampled)}]")
        selected = sampled[:limit]
    manifest = {
        "schema_version": 1,
        "mode": "exploratory_arbitrary_mini",
        "sampling_algorithm": "random.Random(seed).sample(sorted(pool), round(pool*fraction))",
        "sample_seed": sample_seed,
        "sample_fraction": float(sample_fraction),
        "fairness_threshold": FAIRNESS_THRESHOLD,
        "num_candidates": len(pool),
        "num_sampled": len(sampled),
        "num_selected": len(selected),
        "limit": limit,
        "cohort_source": source,
        "sampled_key_pairs": [list(pair) for pair in sampled],
        "selected_key_pairs": [list(pair) for pair in selected],
    }
    return manifest, selected


def _file_entry(path: Path, data_root: Path) -> dict:
    _regular_file(path, "exploratory input")
    try:
        relative = path.relative_to(data_root)
    except ValueError as exc:
        raise ReproductionError(f"input escapes data root: {path}") from exc
    return {
        "path": relative.as_posix(),
        "size_bytes": path.stat().st_size,
        "sha256": sha256(path),
    }


def snapshot_inputs(
    data_root: Path,
    pairs: Sequence[tuple[int, int]],
    sample_manifest_sha256: str,
) -> dict:
    """Fingerprint every selected input before candidate generation.

    These hashes make an exploratory run replayable and tamper-evident. Unlike
    the historical seed-42 inputs, they are observations of the trusted local
    data tree rather than precommitted authenticity roots.
    """

    baseline_entries = []
    coverage_paths = set()
    for index, pair in enumerate(pairs, start=1):
        path = baseline_path(data_root, pair)
        baseline_entries.append({"key_pair": list(pair), **_file_entry(path, data_root)})
        baseline = load_baseline(data_root, pair)
        advertiser_ids = [int(advertiser.adv_id) for advertiser in baseline["adv"]]
        for key in pair:
            for advertiser_id in advertiser_ids:
                directory = data_root / f"keys-{key}-adv{advertiser_id}"
                coverage_paths.add(directory / "pdf_array_virtual_valuation")
                coverage_paths.add(directory / "cdf_array_virtual_valuation")
        if index % 25 == 0 or index == len(pairs):
            print(f"snapshotted baseline inputs: {index}/{len(pairs)}", flush=True)

    coverage_entries = []
    ordered_coverage = sorted(coverage_paths, key=lambda path: path.as_posix())
    for index, path in enumerate(ordered_coverage, start=1):
        coverage_entries.append(_file_entry(path, data_root))
        if index % 100 == 0 or index == len(ordered_coverage):
            print(
                f"snapshotted coverage inputs: {index}/{len(ordered_coverage)}",
                flush=True,
            )
    entries = baseline_entries + coverage_entries
    return {
        "schema_version": 1,
        "mode": "exploratory_input_snapshot",
        "sample_manifest_sha256": sample_manifest_sha256,
        "pair_count": len(pairs),
        "file_count": len(entries),
        "size_bytes": sum(int(entry["size_bytes"]) for entry in entries),
        "baseline_inputs": baseline_entries,
        "coverage_inputs": coverage_entries,
    }


def verify_input_snapshot(
    data_root: Path,
    manifest: dict,
    pairs: Sequence[tuple[int, int]],
    sample_manifest_sha256: str,
) -> dict:
    """Re-hash a published exploratory input snapshot against live bytes."""

    if (
        manifest.get("schema_version") != 1
        or manifest.get("mode") != "exploratory_input_snapshot"
        or manifest.get("sample_manifest_sha256") != sample_manifest_sha256
        or manifest.get("pair_count") != len(pairs)
    ):
        raise ReproductionError("exploratory input snapshot contract differs")
    baseline_entries = manifest.get("baseline_inputs")
    coverage_entries = manifest.get("coverage_inputs")
    if not isinstance(baseline_entries, list) or not isinstance(coverage_entries, list):
        raise ReproductionError("exploratory input snapshot entries are malformed")
    if [entry.get("key_pair") for entry in baseline_entries] != [
        list(pair) for pair in pairs
    ]:
        raise ReproductionError("exploratory baseline snapshot cohort differs")

    entries = baseline_entries + coverage_entries
    if manifest.get("file_count") != len(entries):
        raise ReproductionError("exploratory input snapshot file count differs")
    paths = []
    total_size = 0

    def verify_entry(entry: dict) -> tuple[str, int]:
        if not isinstance(entry, dict):
            raise ReproductionError("exploratory input snapshot entry is invalid")
        relative = Path(str(entry.get("path", "")))
        if (
            not relative.parts
            or relative.is_absolute()
            or ".." in relative.parts
            or relative.as_posix() != str(entry.get("path"))
        ):
            raise ReproductionError("exploratory input snapshot path is invalid")
        path = data_root / relative
        _regular_file(path, "snapshotted input")
        try:
            expected_size = int(entry["size_bytes"])
            expected_hash = str(entry["sha256"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ReproductionError("exploratory input snapshot metadata is invalid") from exc
        if path.stat().st_size != expected_size or sha256(path) != expected_hash:
            raise ReproductionError(f"exploratory input changed after snapshot: {path}")
        return relative.as_posix(), expected_size

    required_coverage_paths = set()
    for index, (pair, entry) in enumerate(zip(pairs, baseline_entries), start=1):
        expected_relative = baseline_path(data_root, pair).relative_to(data_root).as_posix()
        if entry.get("path") != expected_relative:
            raise ReproductionError(
                f"exploratory baseline snapshot path differs for {pair}"
            )
        relative, size = verify_entry(entry)
        paths.append(relative)
        total_size += size
        baseline = load_baseline(data_root, pair)
        advertiser_ids = [int(advertiser.adv_id) for advertiser in baseline["adv"]]
        for key in pair:
            for advertiser_id in advertiser_ids:
                directory = f"keys-{key}-adv{advertiser_id}"
                required_coverage_paths.add(
                    f"{directory}/pdf_array_virtual_valuation"
                )
                required_coverage_paths.add(
                    f"{directory}/cdf_array_virtual_valuation"
                )
        if index % 25 == 0 or index == len(baseline_entries):
            print(
                "verified exploratory baseline set: "
                f"{index}/{len(baseline_entries)}",
                flush=True,
            )

    recorded_coverage_paths = [entry.get("path") for entry in coverage_entries]
    if recorded_coverage_paths != sorted(required_coverage_paths):
        raise ReproductionError(
            "exploratory coverage snapshot is not the exact required file set"
        )
    for index, entry in enumerate(coverage_entries, start=1):
        relative, size = verify_entry(entry)
        paths.append(relative)
        total_size += size
        if index % 100 == 0 or index == len(coverage_entries):
            print(
                "verified exploratory coverage set: "
                f"{index}/{len(coverage_entries)}",
                flush=True,
            )
    if len(paths) != len(set(paths)):
        raise ReproductionError("exploratory input snapshot contains duplicate paths")
    if manifest.get("size_bytes") != total_size:
        raise ReproductionError("exploratory input snapshot byte count differs")
    return {
        "pair_count": len(pairs),
        "file_count": len(entries),
        "size_bytes": total_size,
    }


def _publish_or_validate(path: Path, expected: dict) -> None:
    if path.exists():
        _regular_file(path, "run manifest")
        if read_json(path) != expected:
            raise ReproductionError(f"existing run manifest differs: {path}")
    else:
        write_json_atomic(path, expected)


def source_manifest() -> dict:
    return {
        "schema_version": 1,
        "mode": "exploratory_source_snapshot",
        "source_sha256": {
            filename: sha256(CODEBASE_ROOT / filename)
            for filename in EXPLORATORY_SOURCE_FILES
        },
    }


def verify_source_manifest(manifest: dict) -> None:
    if manifest != source_manifest():
        raise ReproductionError("exploratory source files changed during the run")


def verify_published_manifests(
    paths: dict[str, Path],
    values: dict[str, dict],
    hashes: dict[str, str],
) -> None:
    if set(paths) != set(values) or set(paths) != set(hashes):
        raise ReproductionError("published manifest contract is incomplete")
    for name in sorted(paths):
        path = paths[name]
        _regular_file(path, f"{name} manifest")
        if sha256(path) != hashes[name] or read_json(path) != values[name]:
            raise ReproductionError(f"published {name} manifest changed during the run")


def _experiment_record(
    work_root: Path,
    evaluation_root: Path,
    pairs: Sequence[tuple[int, int]],
    sample_manifest: dict,
    completion: dict,
    evaluation: dict,
    metric: dict,
    manifest_hashes: dict[str, str],
    candidate_hashes: dict[str, str],
    evaluation_contract_sha256: str,
    source_snapshot: dict,
) -> dict:
    return {
        "schema_version": 1,
        "mode": "exploratory_arbitrary_mini",
        "sample_seed": sample_manifest["sample_seed"],
        "evaluator_seed": evaluation["seed"],
        "sample_fraction": sample_manifest["sample_fraction"],
        "pair_count": len(pairs),
        "sample_manifest_sha256": manifest_hashes["sample"],
        "input_manifest_sha256": manifest_hashes["input"],
        "source_manifest_sha256": manifest_hashes["source"],
        "candidate_config_sha256": candidate_hashes["config"],
        "candidate_completion_sha256": candidate_hashes["completion"],
        "candidate_status_counts": completion["status_counts"],
        "evaluation_summary_sha256": sha256(
            evaluation_root / "revenue_ratio_summary_mini.json"
        ),
        "evaluation_contract_sha256": evaluation_contract_sha256,
        "ratio_sha256": evaluation["ratio_sha256"],
        "num_successful": evaluation["num_successful"],
        "num_failed": evaluation["num_failed"],
        "failed_pairs": evaluation["failed_pairs"],
        "constraints": metric["constraints"],
        "revenue_ratio_mean": metric["revenue_ratio_mean"],
        "revenue_ratio_std": metric["revenue_ratio_std"],
        "score": metric["score"],
        "evaluator_source_sha256": source_snapshot["source_sha256"]["evaluate.py"],
        "explore_source_sha256": source_snapshot["source_sha256"]["explore.py"],
    }


def _evaluation_contract(
    pairs: Sequence[tuple[int, int]],
    evaluator_seed: int,
    manifest_hashes: dict[str, str],
    candidate_hashes: dict[str, str],
    candidate_provenance_sha256: str,
    evaluator_source_sha256: str,
) -> dict:
    return {
        "schema_version": 1,
        "mode": "exploratory_evaluation",
        "pairs": [list(pair) for pair in pairs],
        "sample_manifest_sha256": manifest_hashes["sample"],
        "input_manifest_sha256": manifest_hashes["input"],
        "source_manifest_sha256": manifest_hashes["source"],
        "candidate_config_sha256": candidate_hashes["config"],
        "candidate_completion_sha256": candidate_hashes["completion"],
        "candidate_provenance_sha256": candidate_provenance_sha256,
        "evaluator_seed": evaluator_seed,
        "evaluator_source_sha256": evaluator_source_sha256,
    }


def _candidate_provenance(
    pairs: Sequence[tuple[int, int]],
    manifest_hashes: dict[str, str],
    candidate_hashes: dict[str, str],
) -> dict:
    return {
        "schema_version": 1,
        "mode": "exploratory_candidate_provenance",
        "pairs": [list(pair) for pair in pairs],
        "sample_manifest_sha256": manifest_hashes["sample"],
        "input_manifest_sha256": manifest_hashes["input"],
        "source_manifest_sha256": manifest_hashes["source"],
        "candidate_config_sha256": candidate_hashes["config"],
        "candidate_completion_sha256": candidate_hashes["completion"],
    }


def run_exploration(
    data_root: Path,
    cohort_source: Path,
    work_root: Path,
    *,
    sample_seed: int,
    evaluator_seed: int = 42,
    sample_fraction: float = 0.1,
    workers: int = 2,
    limit: int | None = None,
    resume: bool = False,
    retry_errors: bool = False,
) -> dict:
    """Sample, fingerprint, optimize, evaluate, and record one experiment."""

    if retry_errors and not resume:
        raise ReproductionError("--retry-errors requires --resume")
    evaluator_seed = _validate_seed(evaluator_seed, "evaluator seed")
    if work_root.exists() and not work_root.is_dir():
        raise ReproductionError(f"exploration output is not a directory: {work_root}")
    if work_root.exists() and any(work_root.iterdir()) and not resume:
        raise ReproductionError(f"exploration output already exists: {work_root}; use --resume")
    work_root.mkdir(parents=True, exist_ok=True)

    sample_path = work_root / "sample_manifest.json"
    input_path = work_root / "input_manifest.json"
    source_path = work_root / "source_manifest.json"
    candidate_root = work_root / "candidates"
    provenance_path = work_root / "candidate_provenance.json"
    evaluations_root = work_root / "evaluations"
    if input_path.exists() and not sample_path.is_file():
        raise ReproductionError("input manifest exists without its sample manifest")
    if candidate_root.exists():
        if not candidate_root.is_dir():
            raise ReproductionError("candidate output is not a directory")
        if (
            not sample_path.is_file()
            or not input_path.is_file()
            or not source_path.is_file()
        ):
            raise ReproductionError(
                "candidate artifacts exist without pre-existing source/sample/input manifests"
            )
    if provenance_path.exists() and not candidate_root.is_dir():
        raise ReproductionError("candidate provenance exists without candidate artifacts")
    if evaluations_root.exists():
        if not evaluations_root.is_dir() or not provenance_path.is_file():
            raise ReproductionError(
                "evaluation artifacts exist without pre-existing candidate provenance"
            )

    expected_source_manifest = source_manifest()
    _publish_or_validate(source_path, expected_source_manifest)
    verify_source_manifest(expected_source_manifest)

    sample_manifest, pairs = build_sample_manifest(
        cohort_source,
        sample_seed,
        sample_fraction,
        limit,
    )
    _publish_or_validate(sample_path, sample_manifest)

    sample_manifest_sha256 = sha256(sample_path)
    if input_path.exists():
        _regular_file(input_path, "input manifest")
        input_manifest = read_json(input_path)
    else:
        input_manifest = snapshot_inputs(
            data_root,
            pairs,
            sample_manifest_sha256,
        )
        write_json_atomic(input_path, input_manifest)
    manifest_paths = {
        "source": source_path,
        "sample": sample_path,
        "input": input_path,
    }
    manifest_values = {
        "source": expected_source_manifest,
        "sample": sample_manifest,
        "input": input_manifest,
    }
    manifest_hashes = {
        name: sha256(path) for name, path in manifest_paths.items()
    }
    verify_published_manifests(
        manifest_paths,
        manifest_values,
        manifest_hashes,
    )
    verify_input_snapshot(
        data_root,
        input_manifest,
        pairs,
        sample_manifest_sha256,
    )

    completion = generate_candidates(
        data_root,
        candidate_root,
        pairs,
        workers=workers,
        resume=resume,
        retry_errors=retry_errors,
    )
    verify_published_manifests(
        manifest_paths,
        manifest_values,
        manifest_hashes,
    )
    verify_source_manifest(expected_source_manifest)
    verify_input_snapshot(
        data_root,
        input_manifest,
        pairs,
        sample_manifest_sha256,
    )
    candidate_hashes = {
        "config": sha256(candidate_root / "config.json"),
        "completion": sha256(candidate_root / "complete.json"),
    }
    candidate_provenance = _candidate_provenance(
        pairs,
        manifest_hashes,
        candidate_hashes,
    )
    _publish_or_validate(
        provenance_path,
        candidate_provenance,
    )
    candidate_provenance_sha256 = sha256(provenance_path)

    evaluation_root = evaluations_root / f"seed-{evaluator_seed}"
    evaluation_root.mkdir(parents=True, exist_ok=True)
    evaluation_config = _evaluation_contract(
        pairs,
        evaluator_seed,
        manifest_hashes,
        candidate_hashes,
        candidate_provenance_sha256,
        expected_source_manifest["source_sha256"]["evaluate.py"],
    )
    evaluation_config_path = evaluation_root / "evaluation_config.json"
    _publish_or_validate(evaluation_config_path, evaluation_config)
    evaluation_config_sha256 = sha256(evaluation_config_path)
    ratio_path = evaluation_root / "revenue_ratio_mini"
    summary_path = evaluation_root / "revenue_ratio_summary_mini.json"
    if ratio_path.is_file() and summary_path.is_file():
        print("reusing completed exploratory evaluation", flush=True)
        evaluation = validate_evaluation(
            evaluation_root,
            pairs,
            evaluator_seed,
            evaluation_config_sha256,
        )
    elif ratio_path.exists() or summary_path.exists():
        raise ReproductionError(
            "exploratory evaluation output is partial; remove its evaluation directory"
        )
    else:
        evaluation = evaluate_candidates(
            data_root,
            candidate_root,
            evaluation_root,
            pairs,
            evaluator_seed,
            evaluation_config_sha256,
        )

    verify_published_manifests(
        manifest_paths,
        manifest_values,
        manifest_hashes,
    )
    completion_after_evaluation = generate_candidates(
        data_root,
        candidate_root,
        pairs,
        workers=workers,
        resume=True,
        retry_errors=False,
    )
    if completion_after_evaluation != completion:
        raise ReproductionError("candidate completion changed during evaluation")
    if (
        sha256(candidate_root / "config.json") != candidate_hashes["config"]
        or sha256(candidate_root / "complete.json") != candidate_hashes["completion"]
        or sha256(provenance_path) != candidate_provenance_sha256
        or read_json(provenance_path) != candidate_provenance
        or sha256(evaluation_config_path) != evaluation_config_sha256
        or read_json(evaluation_config_path) != evaluation_config
    ):
        raise ReproductionError("candidate or evaluation contracts changed during evaluation")
    verify_source_manifest(expected_source_manifest)
    verify_input_snapshot(
        data_root,
        input_manifest,
        pairs,
        sample_manifest_sha256,
    )

    evaluation = validate_evaluation(
        evaluation_root,
        pairs,
        evaluator_seed,
        evaluation_config_sha256,
    )
    metric = calculate_metric(ratio_path, summary_path)
    if (
        validate_evaluation(
            evaluation_root,
            pairs,
            evaluator_seed,
            evaluation_config_sha256,
        )
        != evaluation
    ):
        raise ReproductionError("evaluation artifacts changed during metric calculation")
    record = _experiment_record(
        work_root,
        evaluation_root,
        pairs,
        sample_manifest,
        completion,
        evaluation,
        metric,
        manifest_hashes,
        candidate_hashes,
        evaluation_config_sha256,
        expected_source_manifest,
    )
    _publish_or_validate(evaluation_root / "experiment.json", record)
    return record
