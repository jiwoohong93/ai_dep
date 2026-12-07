#!/usr/bin/env python3
"""Standalone entry point for the accepted mini-result reproduction."""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import sys
from pathlib import Path
from typing import Iterable


# Freeze common numerical-library threading before NumPy/SciPy are imported.
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[variable] = "1"
if __name__ == "__main__" and os.environ.get("PYTHONHASHSEED") != "0":
    os.environ["PYTHONHASHSEED"] = "0"
    os.execv(sys.executable, [sys.executable, *sys.argv])

from metric import calculate_metric, calculate_reference_metric, print_metric
from repro_data import (
    CODEBASE_ROOT,
    EXPECTED_SCORE,
    ReproductionError,
    read_json,
    select_pairs,
    verify_inputs,
)


DEFAULT_DATA_ROOT = CODEBASE_ROOT.parent / "data"
DEFAULT_WORK_ROOT = CODEBASE_ROOT / "work"
RECORDED_ENVIRONMENT = {
    "python": "3.9.13",
    "numpy": "1.21.5",
    "scipy": "1.11.4",
}


def _path(value: str) -> Path:
    return Path(value).expanduser().resolve()


def _environment_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for distribution in ("numpy", "scipy"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = "not-installed"
    return versions


def _check_environment(allow_mismatch: bool) -> None:
    actual = _environment_versions()
    mismatches = {
        key: (RECORDED_ENVIRONMENT[key], actual[key])
        for key in RECORDED_ENVIRONMENT
        if actual[key] != RECORDED_ENVIRONMENT[key]
    }
    if mismatches and not allow_mismatch:
        details = ", ".join(
            f"{key}: expected {expected}, got {found}"
            for key, (expected, found) in mismatches.items()
        )
        raise ReproductionError(
            "full semantic reproduction requires the recorded environment; "
            f"{details}. Pass --allow-environment-mismatch only for an "
            "explicit exploratory compatibility check."
        )
    print(
        "environment: "
        + ", ".join(f"{key}={value}" for key, value in actual.items()),
        flush=True,
    )
    if mismatches:
        print(f"WARNING: environment mismatch accepted: {mismatches}", flush=True)


def _add_data_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--data-root",
        type=_path,
        default=DEFAULT_DATA_ROOT,
        help=f"processed baseline data directory (default: {DEFAULT_DATA_ROOT})",
    )


def _add_environment_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--allow-environment-mismatch",
        action="store_true",
        help="allow a non-recorded Python/NumPy/SciPy stack for exploration",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    quick = subparsers.add_parser(
        "quick", help="recalculate the final score from the bundled ratio artifact"
    )
    quick.add_argument("--score-only", action="store_true")

    verify = subparsers.add_parser(
        "verify-inputs", help="checksum the locked baseline and coverage inputs"
    )
    _add_data_argument(verify)
    verify.add_argument("--limit", type=int)

    generate = subparsers.add_parser(
        "generate", help="regenerate compact payment-refinement candidates"
    )
    _add_data_argument(generate)
    _add_environment_argument(generate)
    generate.add_argument(
        "--candidate-root",
        type=_path,
        default=DEFAULT_WORK_ROOT / "candidates",
    )
    generate.add_argument("--workers", type=int, choices=(1, 2), default=2)
    generate.add_argument("--limit", type=int)
    generate.add_argument("--resume", action="store_true")
    generate.add_argument("--retry-errors", action="store_true")
    generate.add_argument("--skip-input-verification", action="store_true")

    evaluate = subparsers.add_parser(
        "evaluate", help="run the locked seed-42 evaluator call-order replica"
    )
    _add_data_argument(evaluate)
    _add_environment_argument(evaluate)
    evaluate.add_argument(
        "--candidate-root",
        type=_path,
        default=DEFAULT_WORK_ROOT / "candidates",
    )
    evaluate.add_argument(
        "--output-root",
        type=_path,
        default=DEFAULT_WORK_ROOT / "evaluation",
    )
    evaluate.add_argument("--limit", type=int)
    evaluate.add_argument("--skip-input-verification", action="store_true")

    score = subparsers.add_parser(
        "score", help="recalculate the metric from a completed evaluation"
    )
    score.add_argument(
        "--evaluation-root",
        type=_path,
        default=DEFAULT_WORK_ROOT / "evaluation",
    )
    score.add_argument("--score-only", action="store_true")

    full = subparsers.add_parser(
        "full", help="verify inputs, regenerate candidates, evaluate, and score"
    )
    _add_data_argument(full)
    _add_environment_argument(full)
    full.add_argument("--work-root", type=_path, default=DEFAULT_WORK_ROOT)
    full.add_argument("--workers", type=int, choices=(1, 2), default=2)
    full.add_argument("--resume", action="store_true")
    full.add_argument("--retry-errors", action="store_true")

    explore = subparsers.add_parser(
        "explore",
        help="sample a new mini cohort, refine it, evaluate it, and record the run",
    )
    _add_data_argument(explore)
    _add_environment_argument(explore)
    explore.add_argument(
        "--cohort-source",
        type=_path,
        default=CODEBASE_ROOT.parent / "implicit_fairness",
        help="trusted implicit_fairness pickle defining the 3,130-pair pool",
    )
    explore.add_argument("--sample-seed", type=int, required=True)
    explore.add_argument("--evaluator-seed", type=int, default=42)
    explore.add_argument("--sample-fraction", type=float, default=0.1)
    explore.add_argument("--work-root", type=_path)
    explore.add_argument("--workers", type=int, choices=(1, 2), default=2)
    explore.add_argument("--limit", type=int)
    explore.add_argument("--resume", action="store_true")
    explore.add_argument("--retry-errors", action="store_true")
    return parser


def _verified_pairs(args) -> list[tuple[int, int]]:
    pairs = select_pairs(getattr(args, "limit", None))
    if not getattr(args, "skip_input_verification", False):
        summary = verify_inputs(args.data_root, pairs)
        print(f"input verification: {summary}", flush=True)
    else:
        print("WARNING: locked input checksum verification was skipped", flush=True)
    return pairs


def _run_generate(args, pairs: list[tuple[int, int]]) -> dict:
    from generate_candidates import generate_candidates

    return generate_candidates(
        args.data_root,
        args.candidate_root,
        pairs,
        workers=args.workers,
        resume=args.resume,
        retry_errors=args.retry_errors,
    )


def _run_evaluate(args, pairs: list[tuple[int, int]]) -> dict:
    from evaluate import evaluate_candidates

    return evaluate_candidates(
        args.data_root,
        args.candidate_root,
        args.output_root,
        pairs,
    )


def main(argv: Iterable[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "quick":
            print_metric(calculate_reference_metric(), score_only=args.score_only)
            return 0

        if args.command == "verify-inputs":
            pairs = select_pairs(args.limit)
            print(verify_inputs(args.data_root, pairs))
            return 0

        if args.command == "generate":
            if args.retry_errors and not args.resume:
                raise ReproductionError("--retry-errors requires --resume")
            if args.limit is not None and args.candidate_root == DEFAULT_WORK_ROOT / "candidates":
                args.candidate_root = (
                    DEFAULT_WORK_ROOT / f"smoke-{args.limit}" / "candidates"
                )
            _check_environment(args.allow_environment_mismatch)
            pairs = _verified_pairs(args)
            completion = _run_generate(args, pairs)
            print(f"candidate status counts: {completion['status_counts']}")
            return 0

        if args.command == "evaluate":
            if args.limit is not None:
                smoke_root = DEFAULT_WORK_ROOT / f"smoke-{args.limit}"
                if args.candidate_root == DEFAULT_WORK_ROOT / "candidates":
                    args.candidate_root = smoke_root / "candidates"
                if args.output_root == DEFAULT_WORK_ROOT / "evaluation":
                    args.output_root = smoke_root / "evaluation"
            _check_environment(args.allow_environment_mismatch)
            pairs = _verified_pairs(args)
            _run_evaluate(args, pairs)
            return 0

        if args.command == "score":
            summary_path = (
                args.evaluation_root / "revenue_ratio_summary_mini.json"
            )
            summary = read_json(summary_path)
            try:
                pair_count = int(summary["pair_count"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ReproductionError(
                    "evaluation summary has no valid pair count"
                ) from exc
            pairs = select_pairs(pair_count)
            from evaluate import validate_evaluation

            validate_evaluation(args.evaluation_root, pairs)
            result = calculate_metric(
                args.evaluation_root / "revenue_ratio_mini",
                summary_path,
            )
            print_metric(result, score_only=args.score_only)
            return 0

        if args.command == "full":
            if args.retry_errors and not args.resume:
                raise ReproductionError("--retry-errors requires --resume")
            _check_environment(args.allow_environment_mismatch)
            pairs = select_pairs()
            print(verify_inputs(args.data_root, pairs), flush=True)
            args.candidate_root = args.work_root / "candidates"
            args.output_root = args.work_root / "evaluation"
            completion = _run_generate(args, pairs)
            print(f"candidate status counts: {completion['status_counts']}", flush=True)
            ratio_path = args.output_root / "revenue_ratio_mini"
            summary_path = args.output_root / "revenue_ratio_summary_mini.json"
            if ratio_path.is_file() and summary_path.is_file():
                print("reusing completed evaluation artifacts", flush=True)
                from evaluate import validate_evaluation

                validate_evaluation(args.output_root, pairs)
            elif ratio_path.exists() or summary_path.exists():
                raise ReproductionError(
                    "evaluation output is partial; remove the evaluation directory"
                )
            else:
                _run_evaluate(args, pairs)
            result = calculate_metric(ratio_path, summary_path)
            if abs(result["score"] - EXPECTED_SCORE) > 1e-15:
                raise ReproductionError("full reproduction score differs")
            print_metric(result)
            return 0

        if args.command == "explore":
            _check_environment(args.allow_environment_mismatch)
            if args.work_root is None:
                args.work_root = DEFAULT_WORK_ROOT / f"explore-s{args.sample_seed}"
                if args.limit is not None:
                    args.work_root = args.work_root.with_name(
                        args.work_root.name + f"-smoke-{args.limit}"
                    )
            from explore import run_exploration

            record = run_exploration(
                args.data_root,
                args.cohort_source,
                args.work_root,
                sample_seed=args.sample_seed,
                evaluator_seed=args.evaluator_seed,
                sample_fraction=args.sample_fraction,
                workers=args.workers,
                limit=args.limit,
                resume=args.resume,
                retry_errors=args.retry_errors,
            )
            print(f"candidate status counts: {record['candidate_status_counts']}")
            print_metric(
                {
                    "revenue_ratio_mean": record["revenue_ratio_mean"],
                    "score": record["score"],
                }
            )
            return 0

    except ReproductionError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    raise AssertionError(f"unhandled command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
