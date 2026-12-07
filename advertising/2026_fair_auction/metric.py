"""Final metric aggregation for reference or newly evaluated ratio arrays."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from repro_data import (
    CONSTRAINTS,
    EXPECTED_SCORE,
    REFERENCE_ROOT,
    ReproductionError,
    assert_reference_integrity,
    read_json,
)


def calculate_metric(ratio_path: Path, summary_path: Path | None = None) -> dict:
    try:
        with ratio_path.open("rb") as source:
            ratios = pickle.load(source, encoding="latin1")
    except (OSError, pickle.PickleError, EOFError) as exc:
        raise ReproductionError(f"cannot load ratio artifact {ratio_path}: {exc}") from exc
    if not isinstance(ratios, (list, tuple)) or len(ratios) != len(CONSTRAINTS):
        raise ReproductionError("ratio artifact has an unexpected constraint grid")

    means = []
    standard_deviations = []
    auction_counts = []
    for constraint, values in zip(CONSTRAINTS, ratios):
        array = np.asarray(values, dtype=float).reshape(-1)
        if array.size == 0 or not np.all(np.isfinite(array)):
            raise ReproductionError(
                f"ratio values for ell={constraint:g} are empty or non-finite"
            )
        means.append(float(np.mean(array)))
        standard_deviations.append(float(np.std(array)))
        auction_counts.append(int(array.size))

    if summary_path is not None:
        summary = read_json(summary_path)
        expected_constraints = np.asarray(summary.get("constraints"), dtype=float)
        expected_means = np.asarray(summary.get("revenue_ratio_mean"), dtype=float)
        expected_stds = np.asarray(summary.get("revenue_ratio_std"), dtype=float)
        expected_shape = (len(CONSTRAINTS),)
        if (
            expected_constraints.shape != expected_shape
            or expected_means.shape != expected_shape
            or expected_stds.shape != expected_shape
        ):
            raise ReproductionError("summary metric vectors have the wrong shape")
        if not np.array_equal(expected_constraints, np.asarray(CONSTRAINTS)):
            raise ReproductionError("summary constraint grid differs")
        if not np.allclose(expected_means, means, rtol=0.0, atol=1e-15):
            raise ReproductionError("summary means differ from recalculated means")
        if not np.allclose(expected_stds, standard_deviations, rtol=0.0, atol=1e-15):
            raise ReproductionError(
                "summary standard deviations differ from recalculated values"
            )
        if "auction_counts" in summary and summary["auction_counts"] != auction_counts:
            raise ReproductionError(
                "summary auction counts differ from the ratio artifact"
            )

    return {
        "constraints": list(CONSTRAINTS),
        "revenue_ratio_mean": means,
        "revenue_ratio_std": standard_deviations,
        "auction_counts": auction_counts,
        "score": means[-1],
    }


def calculate_reference_metric() -> dict:
    assert_reference_integrity()
    result = calculate_metric(
        REFERENCE_ROOT / "revenue_ratio_mini",
        REFERENCE_ROOT / "revenue_ratio_summary_mini.json",
    )
    if not np.isclose(result["score"], EXPECTED_SCORE, rtol=0.0, atol=1e-15):
        raise ReproductionError(
            f"reference score changed: expected {EXPECTED_SCORE:.16f}, "
            f"got {result['score']:.16f}"
        )
    return result


def print_metric(result: dict, *, score_only: bool = False) -> None:
    if score_only:
        print(f"{result['score']:.16f}")
        return
    print(
        "revenue ratio mean: "
        + np.array2string(
            np.asarray(result["revenue_ratio_mean"], dtype=float), precision=10
        )
    )
    print(f"final score (ell=0.5): {result['score']:.16f}")
