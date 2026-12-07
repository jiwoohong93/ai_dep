"""Run the historical mini auction call order with an explicit RNG seed."""

from __future__ import annotations

import os
import pickle
import time
from pathlib import Path
from typing import Sequence

import numpy as np

from repro_data import (
    CONSTRAINTS,
    EVALUATOR_SEED,
    EXPECTED_RATIO_SHA256,
    EXPECTED_SCORE,
    REFERENCE_ROOT,
    ReproductionError,
    candidate_contract,
    constraint_index,
    expected_statuses,
    load_baseline,
    locked_pairs,
    read_candidate,
    read_json,
    sha256,
    stored_shift,
    validate_candidate_value,
    write_json_atomic,
)


NUM_AUCTIONS = 10_000
DRAW_PADDING = 10
EXPECTED_FAILED_PAIRS = (
    (1, 162),
    (8, 280),
    (12, 456),
    (89, 421),
    (280, 393),
)


def _validate_evaluator_seed(value: int) -> int:
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise ReproductionError("evaluator seed must be an integer") from exc
    if isinstance(value, bool) or seed != value or not 0 <= seed <= np.iinfo(np.uint32).max:
        raise ReproductionError("evaluator seed must be in [0, 2**32 - 1]")
    return seed


def _validate_contract_sha256(value: str | None) -> str | None:
    if value is None:
        return None
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ReproductionError("evaluation contract checksum is invalid")
    return value


def _load_candidate_set(
    candidate_root: Path,
    pairs: Sequence[tuple[int, int]],
) -> dict[tuple[int, int], dict]:
    completion = read_json(candidate_root / "complete.json")
    if completion.get("complete") is not True:
        raise ReproductionError("candidate run is not complete")
    if int(completion.get("pair_count", -1)) != len(pairs):
        raise ReproductionError("candidate completion cohort size differs")
    config_path = candidate_root / "config.json"
    if read_json(config_path) != candidate_contract(pairs):
        raise ReproductionError("candidate config differs from the locked contract")
    if completion.get("config_sha256") != sha256(config_path):
        raise ReproductionError("candidate completion config checksum differs")
    candidates = {
        pair: validate_candidate_value(read_candidate(candidate_root, pair), pair)
        for pair in pairs
    }
    counts = {
        status: sum(value.get("status") == status for value in candidates.values())
        for status in ("accepted", "rejected", "error")
    }
    if counts["error"] != 0 or completion.get("status_counts") != counts:
        raise ReproductionError("candidate completion status counts differ")
    expected_pairs = [
        {
            "key_pair": list(pair),
            "status": candidates[pair]["status"],
            "result_sha256": sha256(
                candidate_root / "pairs" / f"keys-{pair[0]}-{pair[1]}.json"
            ),
        }
        for pair in pairs
    ]
    if completion.get("pairs") != expected_pairs:
        raise ReproductionError("candidate completion pair statuses differ")
    full_cohort = list(pairs) == locked_pairs()
    if bool(completion.get("full_cohort")) != full_cohort:
        raise ReproductionError("candidate completion full-cohort flag differs")
    if full_cohort:
        reference = expected_statuses()
        mismatches = [
            (pair, reference[pair], candidates[pair]["status"])
            for pair in pairs
            if candidates[pair]["status"] != reference[pair]
        ]
        if mismatches:
            raise ReproductionError(
                f"candidate acceptance statuses changed: {mismatches[:5]}"
            )
    return candidates


def _validate_summary_contract(
    summary: dict,
    pairs: Sequence[tuple[int, int]],
    ratio_sha256: str,
    evaluator_seed: int,
    evaluation_contract_sha256: str | None,
) -> None:
    try:
        constraints = np.asarray(summary.get("constraints"), dtype=float)
        means = np.asarray(summary.get("revenue_ratio_mean"), dtype=float)
        standard_deviations = np.asarray(
            summary.get("revenue_ratio_std"), dtype=float
        )
        seed = int(summary.get("seed", -1))
        pair_count = int(summary.get("pair_count", -1))
        successful = int(summary.get("num_successful", -1))
        failed = int(summary.get("num_failed", -1))
        failed_pairs = tuple(
            tuple(int(key) for key in pair)
            for pair in summary.get("failed_pairs", [])
        )
        strongest_constraint = float(summary.get("strongest_constraint"))
        strongest_score = float(summary.get("strongest_constraint_score"))
    except (TypeError, ValueError) as exc:
        raise ReproductionError("evaluation summary fields are malformed") from exc
    expected_shape = (len(CONSTRAINTS),)
    if (
        summary.get("schema_version") != 1
        or constraints.shape != expected_shape
        or means.shape != expected_shape
        or standard_deviations.shape != expected_shape
        or not np.array_equal(constraints, np.asarray(CONSTRAINTS))
        or not np.all(np.isfinite(means))
        or not np.all(np.isfinite(standard_deviations))
    ):
        raise ReproductionError("evaluation summary has invalid metric vectors")
    if seed != evaluator_seed:
        raise ReproductionError("evaluation summary seed differs from the contract")
    if pair_count != len(pairs):
        raise ReproductionError("evaluation summary pair count changed")
    auction_counts = summary.get("auction_counts")
    if successful + failed != len(pairs) or failed != len(failed_pairs):
        raise ReproductionError("evaluation success/failure counts are inconsistent")
    if (
        len(set(failed_pairs)) != len(failed_pairs)
        or not set(failed_pairs).issubset(set(pairs))
    ):
        raise ReproductionError("evaluation failure cohort is invalid")
    if successful <= 0 or auction_counts != [NUM_AUCTIONS] * len(CONSTRAINTS):
        raise ReproductionError("evaluation has no valid 10,000-auction ratio grid")
    if strongest_constraint != 0.5 or strongest_score != means[-1]:
        raise ReproductionError("evaluation strongest-constraint fields differ")
    if summary.get("ratio_sha256") != ratio_sha256:
        raise ReproductionError("evaluation summary ratio checksum differs")
    if evaluation_contract_sha256 is None:
        if "evaluation_contract_sha256" in summary:
            raise ReproductionError("official evaluation has an exploratory contract")
    elif summary.get("evaluation_contract_sha256") != evaluation_contract_sha256:
        raise ReproductionError("evaluation summary contract checksum differs")

    if list(pairs) == locked_pairs() and evaluator_seed == EVALUATOR_SEED:
        reference = read_json(REFERENCE_ROOT / "revenue_ratio_summary_mini.json")
        reference_means = np.asarray(reference["revenue_ratio_mean"], dtype=float)
        reference_stds = np.asarray(reference["revenue_ratio_std"], dtype=float)
        if successful != 308 or failed != 5 or failed_pairs != EXPECTED_FAILED_PAIRS:
            raise ReproductionError(
                "full evaluation success/failure cohort changed: "
                f"successful={successful}, failed={failed}, pairs={failed_pairs}"
            )
        if not np.allclose(means, reference_means, rtol=0.0, atol=1e-15):
            raise ReproductionError("full evaluation constraint means changed")
        if not np.allclose(
            standard_deviations, reference_stds, rtol=0.0, atol=1e-15
        ):
            raise ReproductionError("full evaluation constraint stds changed")
        if not np.isclose(means[-1], EXPECTED_SCORE, rtol=0.0, atol=1e-15):
            raise ReproductionError("full evaluation ell=0.5 score changed")
        if ratio_sha256 != EXPECTED_RATIO_SHA256:
            raise ReproductionError(
                "full evaluation per-auction ratio artifact checksum changed"
            )


def validate_evaluation(
    output_root: Path,
    pairs: Sequence[tuple[int, int]],
    evaluator_seed: int = EVALUATOR_SEED,
    evaluation_contract_sha256: str | None = None,
) -> dict:
    """Validate a previously completed evaluation before it is reused."""

    ratio_path = output_root / "revenue_ratio_mini"
    summary_path = output_root / "revenue_ratio_summary_mini.json"
    if not ratio_path.is_file() or ratio_path.is_symlink():
        raise ReproductionError(f"missing regular ratio artifact: {ratio_path}")
    if not summary_path.is_file() or summary_path.is_symlink():
        raise ReproductionError(f"missing regular evaluation summary: {summary_path}")
    actual_hash = sha256(ratio_path)
    summary = read_json(summary_path)
    evaluator_seed = _validate_evaluator_seed(evaluator_seed)
    evaluation_contract_sha256 = _validate_contract_sha256(
        evaluation_contract_sha256
    )
    _validate_summary_contract(
        summary,
        pairs,
        actual_hash,
        evaluator_seed,
        evaluation_contract_sha256,
    )
    from metric import calculate_metric

    metric = calculate_metric(ratio_path, summary_path)
    if metric["auction_counts"] != [NUM_AUCTIONS] * len(CONSTRAINTS):
        raise ReproductionError("ratio artifact does not contain 10,000 auctions")
    return summary


def _get_revenue_array(advertisers, shift: np.ndarray, user_type: int):
    """Original helper payment calculation, kept in its legacy loop order."""

    if len(advertisers) != len(shift):
        raise ReproductionError(
            f"advertiser/shift length mismatch: {len(advertisers)} != {len(shift)}"
        )
    num_advertisers = len(advertisers)
    bids = [[] for _ in range(num_advertisers)]
    virtual_bids = [[] for _ in range(num_advertisers)]
    for index in range(num_advertisers):
        bids[index], virtual_bids[index] = advertisers[index].bid2(
            user_type, DRAW_PADDING + NUM_AUCTIONS
        )
    bids = np.asarray(bids)
    virtual_bids = np.asarray(virtual_bids)

    adjusted = virtual_bids + shift.reshape((-1, 1))
    winner = np.argmax(adjusted, axis=0)
    runner_up = np.asarray([-1 for _ in range(NUM_AUCTIONS)])
    for auction in range(NUM_AUCTIONS):
        second_value = -100
        for advertiser_index in range(num_advertisers):
            if advertiser_index == winner[auction]:
                continue
            if second_value < adjusted[advertiser_index][auction]:
                second_value = adjusted[advertiser_index][auction]
                runner_up[auction] = advertiser_index

    query = [[] for _ in range(num_advertisers)]
    who = []
    for auction in range(NUM_AUCTIONS):
        second = runner_up[auction]
        first = winner[auction]
        value = (
            virtual_bids[second][auction]
            - shift[first]
            + shift[second]
        )
        value = max(value, advertisers[first].range_phi_min[user_type])
        if type(value) not in (int, float, np.float64):
            value = value[0]
        query[first].append(value)
        who.append(first)

    try:
        answers = [
            advertisers[index].inv_phi[user_type](query[index])
            for index in range(num_advertisers)
        ]
    except Exception:
        return None

    counts = [0 for _ in range(num_advertisers)]
    revenue = []
    for auction in range(NUM_AUCTIONS):
        second = runner_up[auction]
        first = who[auction]
        payment = answers[first][counts[first]]
        payment = min(payment, bids[second][auction])
        revenue.append(payment)
        counts[first] += 1
    return revenue


def _pair_revenues(result: dict, candidate: dict):
    advertisers = result["adv"]
    num_advertisers = int(result["numAdv"])
    baseline_ids = [int(advertiser.adv_id) for advertiser in advertisers]
    if candidate.get("advertiser_ids") != baseline_ids:
        raise ReproductionError("candidate advertiser IDs differ from baseline")
    shifts = [stored_shift(result, constraint) for constraint in CONSTRAINTS]
    if candidate["status"] == "accepted":
        target_index = constraint_index(result, 0.5)
        candidate_shift = np.asarray(candidate["candidate_shift"], dtype=float)
        expected_shape = (2, num_advertisers)
        if candidate_shift.shape != expected_shape or not np.all(
            np.isfinite(candidate_shift)
        ):
            raise ReproductionError(
                f"candidate shift has shape {candidate_shift.shape}, "
                f"expected {expected_shape}"
            )
        shifts[target_index] = candidate_shift

    constrained = []
    unconstrained = []
    zero = np.zeros(num_advertisers, dtype=float)
    for shift in shifts:
        constrained_attributes = [None, None]
        unconstrained_attributes = [None, None]
        for user_type in range(2):
            constrained_attributes[user_type] = _get_revenue_array(
                advertisers,
                shift[user_type].reshape(-1, 1),
                user_type,
            )
            unconstrained_attributes[user_type] = _get_revenue_array(
                advertisers,
                zero,
                user_type,
            )
            if (
                constrained_attributes[user_type] is None
                or unconstrained_attributes[user_type] is None
            ):
                return None
        constrained.append(np.sum(constrained_attributes, axis=0))
        unconstrained.append(np.sum(unconstrained_attributes, axis=0))
    return constrained, unconstrained


def _calculate_ratios(revenue_constrained, revenue_unconstrained):
    ratios = []
    means = []
    standard_deviations = []
    for constrained_runs, unconstrained_runs in zip(
        revenue_constrained, revenue_unconstrained
    ):
        constrained = np.asarray(constrained_runs, dtype=float)
        unconstrained = np.asarray(unconstrained_runs, dtype=float)
        if (
            constrained.ndim != 2
            or unconstrained.ndim != 2
            or constrained.shape != unconstrained.shape
            or constrained.shape[0] == 0
            or constrained.shape[1] != NUM_AUCTIONS
        ):
            raise ReproductionError(
                "evaluator produced an invalid successful-pair revenue grid"
            )
        numerator = np.maximum(constrained, 0.0).sum(axis=0)
        denominator = np.maximum(unconstrained, 0.0).sum(axis=0)
        values = np.ravel(numerator / (denominator + 1e-12))
        ratios.append(values)
        means.append(float(np.mean(values)))
        standard_deviations.append(float(np.std(values)))
    return ratios, means, standard_deviations


def evaluate_candidates(
    data_root: Path,
    candidate_root: Path,
    output_root: Path,
    pairs: Sequence[tuple[int, int]],
    evaluator_seed: int = EVALUATOR_SEED,
    evaluation_contract_sha256: str | None = None,
) -> dict:
    """Evaluate candidates with the historical global RNG call schedule."""

    evaluator_seed = _validate_evaluator_seed(evaluator_seed)
    evaluation_contract_sha256 = _validate_contract_sha256(
        evaluation_contract_sha256
    )
    candidates = _load_candidate_set(candidate_root, pairs)

    output_root.mkdir(parents=True, exist_ok=True)
    ratio_path = output_root / "revenue_ratio_mini"
    summary_path = output_root / "revenue_ratio_summary_mini.json"
    ratio_temporary = output_root / "revenue_ratio_mini.pending"
    summary_temporary = output_root / "revenue_ratio_summary_mini.json.pending"
    if any(
        path.exists()
        for path in (ratio_path, summary_path, ratio_temporary, summary_temporary)
    ):
        raise ReproductionError(
            f"evaluation output already exists in {output_root}; remove it first"
        )

    revenue_constrained = [[] for _ in CONSTRAINTS]
    revenue_unconstrained = [[] for _ in CONSTRAINTS]
    failed_pairs = []
    started = time.time()
    np.random.seed(evaluator_seed)
    for index, pair in enumerate(pairs, start=1):
        result = load_baseline(data_root, pair)
        candidate = candidates[pair]
        revenues = _pair_revenues(result, candidate)
        if revenues is None:
            failed_pairs.append(pair)
        else:
            pair_constrained, pair_unconstrained = revenues
            for constraint_index in range(len(CONSTRAINTS)):
                revenue_constrained[constraint_index].append(
                    pair_constrained[constraint_index]
                )
                revenue_unconstrained[constraint_index].append(
                    pair_unconstrained[constraint_index]
                )
        if index % 10 == 0 or index == len(pairs):
            print(
                f"evaluated pairs: {index}/{len(pairs)} "
                f"(failed={len(failed_pairs)})",
                flush=True,
            )

    ratios, means, standard_deviations = _calculate_ratios(
        revenue_constrained, revenue_unconstrained
    )
    with ratio_temporary.open("xb") as destination:
        # Python 3.9's default protocol matches the accepted evaluator artifact.
        pickle.dump(ratios, destination)

    summary = {
        "schema_version": 1,
        "seed": evaluator_seed,
        "pair_count": len(pairs),
        "num_successful": len(pairs) - len(failed_pairs),
        "num_failed": len(failed_pairs),
        "failed_pairs": [list(pair) for pair in failed_pairs],
        "constraints": list(CONSTRAINTS),
        "revenue_ratio_mean": means,
        "revenue_ratio_std": standard_deviations,
        "auction_counts": [int(len(values)) for values in ratios],
        "strongest_constraint": 0.5,
        "strongest_constraint_score": means[-1],
        "ratio_sha256": sha256(ratio_temporary),
        "elapsed_seconds": time.time() - started,
    }
    if evaluation_contract_sha256 is not None:
        summary["evaluation_contract_sha256"] = evaluation_contract_sha256
    try:
        _validate_summary_contract(
            summary,
            pairs,
            summary["ratio_sha256"],
            evaluator_seed,
            evaluation_contract_sha256,
        )
        write_json_atomic(summary_temporary, summary)
        os.replace(ratio_temporary, ratio_path)
        os.replace(summary_temporary, summary_path)
    finally:
        for temporary in (ratio_temporary, summary_temporary):
            if temporary.exists():
                temporary.unlink()

    validate_evaluation(
        output_root,
        pairs,
        evaluator_seed,
        evaluation_contract_sha256,
    )

    print(f"final score (ell=0.5): {means[-1]:.16f}", flush=True)
    return summary
