# MAF integration

## Entry point and return contract

Use `MAF.algorithms.inprocessing.DEEMC.DEEMC`. The constructor accepts
`dataset_name="movielens1m"`, `protected="sex"`, `project_root`, `config_path`, and
`device="auto"`. The supported dataset is the included MovieLens 1M configuration.
After adding the entry point to the host MAF tree as described below:

```python
from MAF.algorithms.inprocessing.DEEMC import DEEMC

algorithm = DEEMC(
    dataset_name="movielens1m",
    protected="sex",
    project_root="/path/to/DEE-MC-MAF",
    config_path="configs/maf.json",
    device="auto",
)
metrics_orig, metrics_transf = algorithm.run()
```

The implementation is `src/dee_mc/runner.py`. `metrics_orig` evaluates the saved
MF reference; `metrics_transf` evaluates the final two-model GLocal-K ensemble
with DEE training and 15% MF blending. Both use the exact same held-out rows.

The two arms have different backbones. This baseline comparison must not be
labeled as the isolated effect of adding DEE to otherwise identical training.
The packaged GLocal-K models were already trained with DEE; changing an inference
loss argument cannot undo that training.

## Install into an existing MAF tree

1. Install `requirements-maf.txt` in the host environment.
2. Make `src/dee_mc/` importable, for example by installing this package with
   `python -m pip install --no-deps -e /path/to/DEE-MC-MAF`.
3. Add the `DEEMC.py` entry file to the host's existing
   `MAF/algorithms/inprocessing/` directory.
4. Keep the configuration, original data, and checkpoints together, and pass the
   submission root as `project_root`.

Merge only the new entry point into the host MAF package. Do not replace the
host's `MAF/__init__.py` or other existing modules with the standalone namespace
included here. Host API/UI registration is an integration step outside this
standalone submission.

## AIF360 conversion

The original rating split is retained: 100,020 observed test pairs are converted
to `StandardDataset`, the AIF360 base used by the guide's `aifData`. Conversion
does not resplit the dataset. Each row has a stable original user/movie identity,
a binary preference label, and a protected attribute.

- Truth: observed rating ≥ 3.
- Prediction: final clipped rating ≥ 3, separately for the reference and fair arm.
- Protected attribute: `sex=1` for M, `sex=0` for F.
- Favorable and unfavorable labels: 1 and 0.
- Prediction scores: `(rating - 1) / 4`, without claiming calibration.
- Predicted datasets copy the truth dataset and replace labels/scores only.

The conversion validates alignment, unique row identifiers, finite values, and
the declared label/group encodings. The AIF360 representation is an evaluation
view; the original GLocal-K and MF models continue to consume their own rating
matrix and parameters. Held-out ratings are never model features, and missing
ratings are never fabricated as negative ground truth.

## Exact metric keys

```text
true_negative_rate
true_positive_rate
false_positive_rate
false_negative_rate
precision
false_discovery_rate
false_omission_rate
accuracy
Balanced accuracy
error_rate
average_odds_difference
average_abs_odds_difference
selection_rate
disparate_impact
statistical_parity_difference
generalized_entropy_index
theil_index
equal_opportunity_difference
```

These match `MAF2024_guide/metrics/common_utils.py`. The PDF's spelling
`balanced_accuracy` differs from the example's literal `Balanced accuracy`; this
adapter follows the example code.

Finite cases are computed with AIF360 `ClassificationMetric`. Undefined rates
are returned as `NaN` in Python and represented as unavailable in serialized
reports. In particular, no-predicted-positive precision/FDR and
no-predicted-negative FOR are not reported as zero. Signed group differences
target zero, disparate impact targets one, and accuracy targets larger values.

## Native metrics and validation

Native rating metrics and DEE are kept in `algorithm.report`, separate from the
18-key return dictionaries. Native DEE uses the original sensitive movie groups
crossed with all users, whereas AIF360 evaluates observed test pairs. These
metrics therefore answer different questions.

The default runner uses saved model parameters without training and preserves
the original split and blend computation. Source/package integrity and current
execution evidence are documented in `docs/VALIDATION.md` and generated reports.
The supplied model's performance targets must be evaluated from native RMSE/DEE,
not inferred from AIF360 classification accuracy or statistical parity.
