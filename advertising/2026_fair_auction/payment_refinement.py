"""Payment-aligned refinement for shifts produced by the gradient framework.

This module deliberately does not read or write experiment results.  It is meant
to be called while results are being generated: the analytic optimizer produces
a shift, this module optionally refines it, and the caller decides where to save
the returned shift.

The scorer mirrors :func:`helper_gradient_framework.get_revenue_array`, but
caches its common-random bid and virtual-bid draws.  Consequently every shift is
compared on exactly the same auctions, while the expensive inverse-CDF and PDF
calls used to draw bids happen only once per seed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Callable, Iterable, Sequence

import numpy as np
from scipy.optimize import minimize


CoverageFunction = Callable[[np.ndarray], np.ndarray]


class PaymentScoringError(RuntimeError):
    """Raised when cached draws cannot be converted into auction payments."""


@dataclass(frozen=True)
class PaymentRefinementConfig:
    """Numerical and acceptance settings for :func:`refine_payment`.

    ``fairness_tolerance`` is an exposure-normalized selection-share tolerance,
    not an additive raw-coverage tolerance.  The original constraint is used:
    for each advertiser and user type,
    ``q[a, i] / (q[0, i] + q[1, i]) >= ell``.  In
    ``baseline_nonworsening`` mode, the candidate's maximum normalized
    violation may not exceed the worse of the baseline violation and that
    numerical tolerance.  In ``strict`` mode it may not exceed the tolerance
    itself.
    """

    num_auctions: int = 10_000
    draw_padding: int = 10
    max_iterations: int = 300
    initial_step: float = 0.25
    optimizer_tolerance: float = 1e-3
    constraint_tolerance: float = 1e-6
    fairness_tolerance: float = 1e-4
    max_absolute_shift: float = 30.0
    min_train_relative_improvement: float = 0.0
    min_validation_mean_relative_improvement: float = 0.0
    min_validation_win_fraction: float = 0.5
    validation_seed_tolerance: float = 0.0
    include_zero_start: bool = True
    perturbation_scales: tuple[float, ...] = (0.05,)
    fairness_mode: str = "baseline_nonworsening"

    def __post_init__(self) -> None:
        finite_values = (
            self.initial_step,
            self.optimizer_tolerance,
            self.constraint_tolerance,
            self.fairness_tolerance,
            self.max_absolute_shift,
            self.min_train_relative_improvement,
            self.min_validation_mean_relative_improvement,
            self.min_validation_win_fraction,
            self.validation_seed_tolerance,
            *self.perturbation_scales,
        )
        if not np.all(np.isfinite(finite_values)):
            raise ValueError("all numeric refinement settings must be finite")
        if self.num_auctions <= 0:
            raise ValueError("num_auctions must be positive")
        if self.draw_padding < 0:
            raise ValueError("draw_padding must be non-negative")
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive")
        if self.initial_step <= 0 or self.optimizer_tolerance <= 0:
            raise ValueError("optimizer step and tolerance must be positive")
        if self.fairness_tolerance < 0 or self.constraint_tolerance < 0:
            raise ValueError("constraint tolerances must be non-negative")
        if self.max_absolute_shift <= 0:
            raise ValueError("max_absolute_shift must be positive")
        if not 0.0 <= self.min_validation_win_fraction <= 1.0:
            raise ValueError("min_validation_win_fraction must be in [0, 1]")
        if any(scale <= 0 for scale in self.perturbation_scales):
            raise ValueError("perturbation scales must be positive")
        if self.fairness_mode not in ("baseline_nonworsening", "strict"):
            raise ValueError(
                "fairness_mode must be 'baseline_nonworsening' or 'strict'"
            )


@dataclass
class OptimizerRun:
    """Compact diagnostic record for one COBYLA start."""

    start_name: str
    success: bool
    status: int
    message: str
    function_evaluations: int
    final_training_score: float | None


@dataclass
class PaymentRefinementResult:
    """The accepted refinement, or the unchanged baseline fallback."""

    shift: np.ndarray
    accepted: bool
    reason: str
    candidate_source: str | None
    baseline_train_score: float
    candidate_train_score: float
    baseline_validation_score: float
    candidate_validation_score: float
    train_relative_improvement: float
    validation_mean_relative_improvement: float
    validation_win_fraction: float
    baseline_train_scores: dict[int, float]
    candidate_train_scores: dict[int, float]
    baseline_validation_scores: dict[int, float]
    candidate_validation_scores: dict[int, float]
    baseline_fairness_margins: np.ndarray
    candidate_fairness_margins: np.ndarray
    baseline_max_normalized_fairness_violation: float
    candidate_max_normalized_fairness_violation: float
    allowed_max_normalized_fairness_violation: float
    objective_evaluations: int
    coverage_evaluations: int
    invalid_objective_evaluations: int
    candidate_invalid_validation_seeds: list[int]
    optimizer_runs: list[OptimizerRun] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Return JSON-serializable diagnostics without changing the result."""

        result = asdict(self)
        result["shift"] = self.shift.tolist()
        result["baseline_fairness_margins"] = (
            self.baseline_fairness_margins.tolist()
        )
        result["candidate_fairness_margins"] = (
            self.candidate_fairness_margins.tolist()
        )
        return result


@dataclass(frozen=True)
class _CachedDraws:
    bids: np.ndarray
    virtual_bids: np.ndarray


def canonicalize_shift(shift: np.ndarray, num_advertisers: int | None = None) -> np.ndarray:
    """Fix the auction's additive gauge by setting the last shift to zero."""

    result = np.asarray(shift, dtype=float).copy()
    if result.ndim == 3:
        result = np.squeeze(result)
    if result.ndim != 2 or result.shape[0] != 2:
        raise ValueError(f"shift must have shape (2, num_advertisers), got {result.shape}")
    if num_advertisers is not None and result.shape[1] != num_advertisers:
        raise ValueError(
            f"shift has {result.shape[1]} advertisers, expected {num_advertisers}"
        )
    if result.shape[1] < 2:
        raise ValueError("at least two advertisers are required")
    if not np.all(np.isfinite(result)):
        raise ValueError("shift contains a non-finite value")
    result -= result[:, -1:]
    result[:, -1] = 0.0
    return result


def original_fairness_margins(coverage: np.ndarray, ell: float) -> np.ndarray:
    """Return the original two-user-type fairness inequalities.

    The callback used by :func:`refine_payment` must return coverage with shape
    ``(2, num_advertisers)``.  A shift is feasible when every returned margin is
    non-negative (up to the configured numerical tolerance).
    """

    if not 0.0 <= ell <= 0.5:
        raise ValueError("ell must be in [0, 0.5]")
    values = np.asarray(coverage, dtype=float)
    if values.ndim != 2 or values.shape[0] != 2:
        raise ValueError(
            "coverage must have shape (2, num_advertisers), "
            f"got {values.shape}"
        )
    if values.shape[1] < 2:
        raise ValueError("coverage must contain at least two advertisers")
    if not np.all(np.isfinite(values)):
        raise ValueError("coverage contains a non-finite value")

    totals = values[0] + values[1]
    # Use conditional shares rather than raw coverage units.  This is the same
    # original constraint for positive exposure, but keeps a fixed numerical
    # tolerance equally strict for low- and high-exposure advertisers.
    safe_totals = np.maximum(totals, np.finfo(float).eps)
    return np.concatenate(
        (values[0] / safe_totals - ell, values[1] / safe_totals - ell)
    )


def max_original_fairness_violation(coverage: np.ndarray, ell: float) -> float:
    """Return the maximum exposure-normalized violation of the ell constraint."""

    margins = original_fairness_margins(coverage, ell)
    return float(max(0.0, -float(np.min(margins))))


class CachedPaymentScorer:
    """Score shifts on cached auctions with helper-compatible payment logic.

    For each seed, the NumPy legacy RNG is reset once, then advertisers are
    sampled in the same attribute-major/advertiser-major order as two consecutive
    *constrained* calls to ``get_revenue_array`` for user types 0 and 1.  This is
    an independent common-random training stream.  It intentionally does not
    replay the untouched evaluator's global RNG schedule, which interleaves a
    zero-shift denominator call between the two attributes and carries RNG state
    across constraints and pairs.  The caller's global RNG state is restored
    after construction.  Bitwise comparison with the repository helper assumes
    its hard-coded defaults (10,000 scored auctions and 10 padding draws);
    smaller configured values are intentionally only fast training simulations.
    """

    def __init__(
        self,
        advertisers: Sequence,
        seeds: Iterable[int],
        *,
        num_auctions: int = 10_000,
        draw_padding: int = 10,
    ) -> None:
        self.advertisers = tuple(advertisers)
        if len(self.advertisers) < 2:
            raise ValueError("at least two advertisers are required")
        if num_auctions <= 0 or draw_padding < 0:
            raise ValueError("invalid auction or padding count")
        self.num_auctions = int(num_auctions)
        self.draw_padding = int(draw_padding)
        self._auction_index = np.arange(self.num_auctions, dtype=np.intp)
        self._auction_index.setflags(write=False)
        self.seeds = tuple(int(seed) for seed in seeds)
        if not self.seeds:
            raise ValueError("at least one seed is required")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        for seed in self.seeds:
            if not 0 <= seed <= np.iinfo(np.uint32).max:
                raise ValueError(f"seed out of range for NumPy RandomState: {seed}")

        self._draws: dict[int, tuple[_CachedDraws, _CachedDraws]] = {}
        rng_state = np.random.get_state()
        try:
            for seed in self.seeds:
                np.random.seed(seed)
                per_attribute = []
                for attribute in range(2):
                    bids = []
                    virtual_bids = []
                    for advertiser in self.advertisers:
                        bid, virtual_bid = advertiser.bid2(
                            attribute, self.num_auctions + self.draw_padding
                        )
                        bid = np.asarray(bid, dtype=float).reshape(-1)
                        virtual_bid = np.asarray(virtual_bid, dtype=float).reshape(-1)
                        if (
                            bid.size < self.num_auctions
                            or virtual_bid.size < self.num_auctions
                        ):
                            raise PaymentScoringError(
                                "advertiser.bid2 returned fewer draws than requested"
                            )
                        bid = bid[: self.num_auctions].copy()
                        virtual_bid = virtual_bid[: self.num_auctions].copy()
                        bids.append(bid)
                        virtual_bids.append(virtual_bid)
                    bids_array = np.asarray(bids, dtype=float)
                    virtual_bids_array = np.asarray(virtual_bids, dtype=float)
                    bids_array.setflags(write=False)
                    virtual_bids_array.setflags(write=False)
                    per_attribute.append(
                        _CachedDraws(bids_array, virtual_bids_array)
                    )
                self._draws[seed] = tuple(per_attribute)  # type: ignore[assignment]
        finally:
            np.random.set_state(rng_state)

    def _attribute_payments(
        self, shift: np.ndarray, seed: int, attribute: int
    ) -> np.ndarray:
        draws = self._draws[seed][attribute]
        bids = draws.bids
        virtual_bids = draws.virtual_bids
        adjusted = virtual_bids + shift.reshape(-1, 1)
        winner = np.argmax(adjusted, axis=0)

        # Match the helper's strict ``se < adjusted`` scan, including its -100
        # initial value and first-advertiser tie breaking.
        runner_up = np.full(self.num_auctions, -1, dtype=np.intp)
        second_value = np.full(self.num_auctions, -100.0, dtype=float)
        auction_index = self._auction_index
        for advertiser_index in range(len(self.advertisers)):
            update = (
                (winner != advertiser_index)
                & (second_value < adjusted[advertiser_index])
            )
            runner_up[update] = advertiser_index
            second_value[update] = adjusted[advertiser_index, update]

        threshold = (
            virtual_bids[runner_up, auction_index]
            - shift[winner]
            + shift[runner_up]
        )
        payments = np.empty(self.num_auctions, dtype=float)
        try:
            for advertiser_index, advertiser in enumerate(self.advertisers):
                selected = winner == advertiser_index
                if not np.any(selected):
                    continue
                range_min = float(
                    np.asarray(advertiser.range_phi_min[attribute]).reshape(-1)[0]
                )
                query = np.maximum(threshold[selected], range_min)
                inverse = np.asarray(
                    advertiser.inv_phi[attribute](query), dtype=float
                ).reshape(-1)
                if inverse.size == 1 and query.size != 1:
                    inverse = np.full(query.size, inverse.item(), dtype=float)
                if inverse.size != query.size:
                    raise PaymentScoringError(
                        "inverse virtual valuation returned an unexpected shape"
                    )
                runner_bid = bids[
                    runner_up[selected], auction_index[selected]
                ]
                payments[selected] = np.minimum(inverse, runner_bid)
        except PaymentScoringError:
            raise
        except Exception as exc:
            raise PaymentScoringError(
                "inverse virtual valuation failed while calculating payment"
            ) from exc

        if not np.all(np.isfinite(payments)):
            raise PaymentScoringError("payment calculation produced a non-finite value")
        return payments

    def payment_vector(self, shift: np.ndarray, seed: int) -> np.ndarray:
        """Return the two-user-type payment sum for every cached auction."""

        if seed not in self._draws:
            raise KeyError(f"seed {seed} was not cached")
        fixed = np.asarray(shift, dtype=float)
        if fixed.ndim != 2 or fixed.shape != (2, len(self.advertisers)):
            raise ValueError(
                "shift must have shape "
                f"(2, {len(self.advertisers)}), got {fixed.shape}"
            )
        if not np.all(np.isfinite(fixed)):
            raise ValueError("shift contains a non-finite value")
        result = np.zeros(self.num_auctions, dtype=float)
        for attribute in range(2):
            result += self._attribute_payments(fixed[attribute], seed, attribute)
        return result

    def score(self, shift: np.ndarray, seed: int) -> float:
        """Return the evaluator numerator for one seed."""

        return float(np.maximum(self.payment_vector(shift, seed), 0.0).sum())

    def scores(
        self, shift: np.ndarray, seeds: Iterable[int] | None = None
    ) -> dict[int, float]:
        """Return paired scores for the requested cached seeds."""

        requested = self.seeds if seeds is None else tuple(int(seed) for seed in seeds)
        return {seed: self.score(shift, seed) for seed in requested}


def _relative_improvement(candidate: float, baseline: float) -> float:
    return float((candidate - baseline) / max(abs(baseline), 1e-12))


def _pack_shift(shift: np.ndarray) -> np.ndarray:
    return np.asarray(shift, dtype=float)[:, :-1].reshape(-1)


def _unpack_shift(values: np.ndarray, num_advertisers: int) -> np.ndarray:
    result = np.zeros((2, num_advertisers), dtype=float)
    result[:, :-1] = np.asarray(values, dtype=float).reshape(
        2, num_advertisers - 1
    )
    return result


def _unique_starts(
    baseline: np.ndarray,
    current: np.ndarray,
    previous: np.ndarray | None,
    config: PaymentRefinementConfig,
) -> list[tuple[str, np.ndarray]]:
    raw_starts: list[tuple[str, np.ndarray]] = [
        ("current", current),
        ("baseline", baseline),
    ]
    if previous is not None:
        raw_starts.append(("previous", previous))
    if config.include_zero_start:
        raw_starts.append(("zero", np.zeros_like(baseline)))

    # A fixed direction makes multi-start behavior deterministic without using
    # an optimization seed or any pair-specific rule.
    packed_current = _pack_shift(current)
    direction = np.sin(np.arange(1, packed_current.size + 1, dtype=float))
    direction /= max(np.linalg.norm(direction), 1e-12)
    for scale in config.perturbation_scales:
        for sign in (-1.0, 1.0):
            perturbed = _unpack_shift(
                packed_current + sign * scale * direction, baseline.shape[1]
            )
            raw_starts.append((f"current_perturb_{sign * scale:+g}", perturbed))

    result = []
    seen = set()
    for name, shift in raw_starts:
        fixed = canonicalize_shift(shift, baseline.shape[1])
        key = np.ascontiguousarray(fixed).tobytes()
        if key not in seen:
            seen.add(key)
            result.append((name, fixed))
    return result


def refine_payment(
    advertisers: Sequence,
    baseline_shift: np.ndarray,
    current_shift: np.ndarray | None,
    previous_shift: np.ndarray | None,
    *,
    ell: float,
    coverage_function: CoverageFunction,
    train_seeds: Sequence[int],
    validation_seeds: Sequence[int],
    config: PaymentRefinementConfig | None = None,
) -> PaymentRefinementResult:
    """Refine a generated shift and accept it only on held-out payment draws.

    ``baseline_shift`` is both the revenue comparator and the safe fallback.
    ``current_shift`` is the primary optimizer start (and normally equals the
    analytic GD result); ``previous_shift`` is an optional warm start from the
    preceding fairness constraint.  No pair identifier or evaluation seed is
    used by this function.

    ``coverage_function(shift)`` must analytically calculate a ``(2, n)`` array
    using the framework's coverage oracle.  Training and validation seed sets
    must be non-empty and disjoint so that acceptance is a genuine holdout gate.
    Because validation decides acceptance, it is not a final reporting set; use
    a third, untouched seed set when measuring generalization after generation.
    """

    if config is None:
        config = PaymentRefinementConfig()
    if not 0.0 <= ell <= 0.5:
        raise ValueError("ell must be in [0, 0.5]")
    train_seeds = tuple(int(seed) for seed in train_seeds)
    validation_seeds = tuple(int(seed) for seed in validation_seeds)
    if not train_seeds or not validation_seeds:
        raise ValueError("train_seeds and validation_seeds must both be non-empty")
    if len(set(train_seeds)) != len(train_seeds):
        raise ValueError("training seeds must be unique")
    if len(set(validation_seeds)) != len(validation_seeds):
        raise ValueError("validation seeds must be unique")
    if set(train_seeds) & set(validation_seeds):
        raise ValueError("training and validation seeds must be disjoint")

    num_advertisers = len(advertisers)
    baseline = canonicalize_shift(baseline_shift, num_advertisers)
    current = canonicalize_shift(
        baseline if current_shift is None else current_shift, num_advertisers
    )
    previous = (
        None
        if previous_shift is None
        else canonicalize_shift(previous_shift, num_advertisers)
    )

    scorer = CachedPaymentScorer(
        advertisers,
        tuple(dict.fromkeys(train_seeds + validation_seeds)),
        num_auctions=config.num_auctions,
        draw_padding=config.draw_padding,
    )
    baseline_train_scores = scorer.scores(baseline, train_seeds)
    baseline_validation_scores = scorer.scores(baseline, validation_seeds)
    baseline_train_mean = float(np.mean(tuple(baseline_train_scores.values())))
    baseline_validation_mean = float(
        np.mean(tuple(baseline_validation_scores.values()))
    )
    baseline_coverage = np.asarray(coverage_function(baseline), dtype=float)
    baseline_margins = original_fairness_margins(baseline_coverage, ell)
    baseline_max_violation = max_original_fairness_violation(
        baseline_coverage, ell
    )
    if config.fairness_mode == "strict":
        allowed_max_violation = config.fairness_tolerance
    else:
        allowed_max_violation = max(
            baseline_max_violation, config.fairness_tolerance
        )

    objective_evaluations = 0
    coverage_evaluations = 0
    invalid_objective_evaluations = 0
    score_cache: dict[bytes, float | None] = {}
    fairness_constraint_cache: dict[bytes, np.ndarray] = {}
    best = {"score": -np.inf, "values": None, "source": None}

    def values_key(values: np.ndarray) -> bytes:
        return np.ascontiguousarray(np.asarray(values, dtype=float)).tobytes()

    def training_score(values: np.ndarray) -> float | None:
        nonlocal objective_evaluations, invalid_objective_evaluations
        key = values_key(values)
        if key not in score_cache:
            objective_evaluations += 1
            shift = _unpack_shift(values, num_advertisers)
            try:
                scores = scorer.scores(shift, train_seeds)
            except PaymentScoringError:
                # Interpolation domains can be exceeded at an exploratory
                # COBYLA point.  Match the helper's failure semantics by
                # rejecting that point instead of aborting the whole pair.
                invalid_objective_evaluations += 1
                score_cache[key] = None
            else:
                score_cache[key] = float(np.mean(tuple(scores.values())))
        return score_cache[key]

    def fairness_margins(values: np.ndarray) -> np.ndarray:
        nonlocal coverage_evaluations
        key = values_key(values)
        if key not in fairness_constraint_cache:
            coverage_evaluations += 1
            shift = _unpack_shift(values, num_advertisers)
            coverage = np.asarray(coverage_function(shift), dtype=float)
            margins = original_fairness_margins(coverage, ell)
            fairness_constraint_cache[key] = margins + allowed_max_violation
        return fairness_constraint_cache[key]

    def bound_margins(values: np.ndarray) -> np.ndarray:
        return config.max_absolute_shift - np.abs(np.asarray(values, dtype=float))

    active_source = "unknown"

    def retain_if_feasible(values: np.ndarray, score: float | None) -> None:
        if score is None:
            return
        if np.min(fairness_margins(values)) < -config.constraint_tolerance:
            return
        if np.min(bound_margins(values)) < -config.constraint_tolerance:
            return
        if score > best["score"]:
            best["score"] = score
            best["values"] = np.asarray(values, dtype=float).copy()
            best["source"] = active_source

    score_scale = max(abs(baseline_train_mean), 1e-12)

    def objective(values: np.ndarray) -> float:
        score = training_score(values)
        if score is None:
            return 1e6
        retain_if_feasible(values, score)
        return -(score - baseline_train_mean) / score_scale

    optimizer_runs: list[OptimizerRun] = []
    starts = _unique_starts(baseline, current, previous, config)
    for start_name, start in starts:
        active_source = start_name
        start_values = _pack_shift(start)
        start_score = training_score(start_values)
        retain_if_feasible(start_values, start_score)
        optimized = minimize(
            objective,
            start_values,
            method="COBYLA",
            constraints=(
                {"type": "ineq", "fun": fairness_margins},
                {"type": "ineq", "fun": bound_margins},
            ),
            options={
                "maxiter": config.max_iterations,
                "rhobeg": config.initial_step,
                "tol": config.optimizer_tolerance,
                "catol": config.constraint_tolerance,
                "disp": False,
            },
        )
        final_values = np.asarray(optimized.x, dtype=float)
        final_score = training_score(final_values)
        retain_if_feasible(final_values, final_score)
        optimizer_runs.append(
            OptimizerRun(
                start_name=start_name,
                success=bool(optimized.success),
                status=int(optimized.status),
                message=str(optimized.message),
                function_evaluations=int(optimized.nfev),
                final_training_score=(
                    None if final_score is None else float(final_score)
                ),
            )
        )

    if best["values"] is None:
        candidate = baseline
        candidate_source = None
    else:
        candidate = _unpack_shift(best["values"], num_advertisers)
        candidate_source = str(best["source"])

    candidate_train_scores = scorer.scores(candidate, train_seeds)
    candidate_validation_scores = {}
    candidate_invalid_validation_seeds = []
    for seed in validation_seeds:
        try:
            candidate_validation_scores[seed] = scorer.score(candidate, seed)
        except PaymentScoringError:
            candidate_invalid_validation_seeds.append(seed)
            # Zero is a conservative finite diagnostic value.  The explicit
            # invalid-seed gate below always rejects this candidate.
            candidate_validation_scores[seed] = 0.0
    candidate_train_mean = float(np.mean(tuple(candidate_train_scores.values())))
    candidate_validation_mean = float(
        np.mean(tuple(candidate_validation_scores.values()))
    )
    candidate_coverage = np.asarray(coverage_function(candidate), dtype=float)
    candidate_margins = original_fairness_margins(
        candidate_coverage, ell
    )
    candidate_max_violation = max_original_fairness_violation(
        candidate_coverage, ell
    )

    train_improvement = _relative_improvement(
        candidate_train_mean, baseline_train_mean
    )
    validation_deltas = np.asarray(
        [
            _relative_improvement(
                candidate_validation_scores[seed], baseline_validation_scores[seed]
            )
            for seed in validation_seeds
        ],
        dtype=float,
    )
    # Match the training objective: aggregate the paired raw seed scores first,
    # then normalize once.  Per-seed relative deltas are retained only for the
    # complementary win-fraction robustness gate.
    validation_mean_improvement = _relative_improvement(
        candidate_validation_mean, baseline_validation_mean
    )
    validation_win_fraction = float(
        np.mean(validation_deltas > config.validation_seed_tolerance)
    )

    feasible = bool(
        candidate_max_violation
        <= allowed_max_violation + config.constraint_tolerance
        and np.max(np.abs(candidate[:, :-1]))
        <= config.max_absolute_shift + config.constraint_tolerance
    )
    training_passed = bool(
        train_improvement > config.min_train_relative_improvement
    )
    validation_mean_passed = bool(
        validation_mean_improvement
        > config.min_validation_mean_relative_improvement
    )
    validation_wins_passed = bool(
        validation_win_fraction >= config.min_validation_win_fraction
    )
    accepted = bool(
        best["values"] is not None
        and not candidate_invalid_validation_seeds
        and feasible
        and training_passed
        and validation_mean_passed
        and validation_wins_passed
    )

    if accepted:
        returned_shift = candidate
        reason = "accepted"
    else:
        returned_shift = baseline
        if best["values"] is None:
            reason = "no_fairness_feasible_candidate"
        elif candidate_invalid_validation_seeds:
            reason = "candidate_failed_validation_payment"
        elif not feasible:
            reason = "candidate_failed_fairness_gate"
        elif not training_passed:
            reason = "candidate_failed_training_gate"
        elif not validation_mean_passed:
            reason = "candidate_failed_validation_mean_gate"
        else:
            reason = "candidate_failed_validation_win_fraction_gate"

    return PaymentRefinementResult(
        shift=returned_shift,
        accepted=accepted,
        reason=reason,
        candidate_source=candidate_source,
        baseline_train_score=baseline_train_mean,
        candidate_train_score=candidate_train_mean,
        baseline_validation_score=baseline_validation_mean,
        candidate_validation_score=candidate_validation_mean,
        train_relative_improvement=train_improvement,
        validation_mean_relative_improvement=validation_mean_improvement,
        validation_win_fraction=validation_win_fraction,
        baseline_train_scores=baseline_train_scores,
        candidate_train_scores=candidate_train_scores,
        baseline_validation_scores=baseline_validation_scores,
        candidate_validation_scores=candidate_validation_scores,
        baseline_fairness_margins=baseline_margins,
        candidate_fairness_margins=candidate_margins,
        baseline_max_normalized_fairness_violation=baseline_max_violation,
        candidate_max_normalized_fairness_violation=candidate_max_violation,
        allowed_max_normalized_fairness_violation=allowed_max_violation,
        objective_evaluations=objective_evaluations,
        coverage_evaluations=coverage_evaluations,
        invalid_objective_evaluations=invalid_objective_evaluations,
        candidate_invalid_validation_seeds=candidate_invalid_validation_seeds,
        optimizer_runs=optimizer_runs,
    )


__all__ = [
    "CachedPaymentScorer",
    "CoverageFunction",
    "OptimizerRun",
    "PaymentRefinementConfig",
    "PaymentRefinementResult",
    "PaymentScoringError",
    "canonicalize_shift",
    "max_original_fairness_violation",
    "original_fairness_margins",
    "refine_payment",
]
