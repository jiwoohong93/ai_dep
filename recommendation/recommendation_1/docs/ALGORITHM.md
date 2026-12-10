# DEE-MC algorithm description

**Submission name:** DEE-MC: Equal-Experience Regularization for Matrix
Completion Recommendation  
**Type:** Inprocessing fairness mitigation  
**Dataset in this package:** MovieLens 1M

## Description for an algorithm inventory

DEE-MC applies DEE-based fairness regularization while training a GLocal-K
matrix-completion recommender to reduce differences in positive preference
prediction rates across user-gender and movie-genre group combinations. The
submitted predictor combines SWA GLocal-K models and a matrix-factorization
predictor to balance rating accuracy with the original DEE fairness objective.

There is no separate paper titled DEE-MC associated with this submission. The
name identifies the included application and implementation. Its foundations
are *GLocal-K: Global and Local Kernels for Recommender Systems*
([paper](https://arxiv.org/abs/2108.12184),
[code](https://github.com/usydnlp/Glocal_K)) and *Equal Experience in Recommender
Systems* ([paper](https://arxiv.org/abs/2210.05936)). Referencing these works does
not claim that they are publications authored by the submitting laboratory.

## Predictor

The rating matrix has shape 3,706 movies × 6,040 users. GLocal-K first uses a
local-kernel autoencoder, constructs a global convolution kernel from its
output, and reconstructs ratings through the local autoencoder after global
convolution. Training errors are measured only where training ratings are
observed.

The original code is `original/AI_DEP_minimal/GLocal_K_torch.py`; the adapter's
`src/dee_mc/_glocal.py` preserves that code. The submitted checkpoints represent
two independent GLocal-K initializations with SWA over fine-tuning epochs 5–30.
The SWA weights are already stored and are not averaged a second time at load.

MF separately learns 32-dimensional movie and user factors and bias terms:

```text
MF(movie, user) = global_mean + movie_bias + user_bias
                + dot(movie_factors, user_factors)
final_rating_matrix = 0.85 * mean(GLocal-K_1, GLocal-K_2) + 0.15 * MF
```

The averaging and blending preserve the original float64 accumulation and
float32 conversion boundaries. Final predictions are clipped to the MovieLens
rating range [1, 5] for evaluation.

This is a fixed-catalog matrix-completion model. User-specific parameters and
matrix dimensions are tied to the known users and movies. No direct inference
path for an entirely new user ID is provided by this package.

## Fairness training

Let a positive prediction mean predicted rating ≥ 3. For each of the four
combinations of user gender and the original two genre groups, DEE measures
the absolute difference between that group's positive prediction rate and the
overall rate. The reported native DEE is the sum of these four gaps.

During training, Gaussian smoothing approximates the thresholded positive rate,
and a Huber penalty smooths the group-rate gaps. The GLocal-K fine-tuning loss is:

```text
total_loss = (1 - lambda_dee) * base_loss + lambda_dee * dee_penalty
base_loss  = (0.5 * observed_squared_error + model_regularization)
             / observed_training_count
```

The recorded submission setting is `lambda_dee=0.5`, threshold 3,
Gaussian bandwidth 0.01, and Huber delta 0.01. The reported hard-threshold DEE is
distinct from this differentiable training surrogate. MF is trained with its
original observed-rating MSE and regularization, without a DEE penalty.

## Reference comparison

The MAF wrapper compares the supplied MF predictor alone with the complete
submitted model. It uses the same rows and metric definitions for both arms.
This is a reference-model comparison, not a matched ablation isolating DEE.

The MAF reference reports describe the preserved checkpoints. A separate
`scripts/compare_checkpoints.py` command compares the fair ensemble with the
released, newly trained `lambda_dee=0` GLocal-K ensemble and the same saved MF.
Use `scripts/download_baseline.py` to restore that model. Architecture, split,
initialization seeds and hyperparameters are matched, but training date and
environment differ. The original convex-combination objective also changes the
base-loss coefficient when lambda changes. The MAF return contract still uses
MF alone as its reference; it is not silently replaced by this second comparison.

## Provenance and scope

The GLocal-K checkpoints were recovered from the original performance experiment.
The saved MF parameters were regenerated with the original MF function because
the historical MF parameters had not been saved separately. Both the regeneration
record and the original/preserved-package metric differences are included.

The submission adds MAF data conversion, evaluation, packaging, and
documentation. It does not replace the original predictive model with the
set-encoder or MultVAE website implementations, and it does not claim the base
architectures or DEE definition as newly invented here.
