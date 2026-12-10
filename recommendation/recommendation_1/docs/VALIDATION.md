# Submission validation — October 28, 2026

These are historical validation records from the MAF submission. The complete supplied MovieLens 1M split was evaluated with the three supplied
checkpoints. No training, checkpoint changes, or parameter tuning were performed
while preparing this MAF submission.

| Predictor | Test RMSE | Native DEE |
| --- | ---: | ---: |
| MF reference | 0.8557807803153992 | 0.07643442811734191 |
| DEE-MC final model | 0.8195715546607971 | 0.03416741625339759 |

The final model meets both recorded criteria: RMSE < 0.82 and DEE < 0.05.
The reference and final models have different backbones; this table is not an
ablation isolating the contribution of DEE.

## Checks performed

- Ran the original `original/AI_DEP_minimal/evaluate.py` independently and then
  ran `scripts/run_maf.py` using the same environment. All nine native metric
  values agree exactly between those two executions.
- Evaluated all 100,020 held-out ratings and returned 18 AIF360 metrics for each
  predictor, with identical truth rows, IDs, and protected-attribute encoding.
- Verified all 27 original manifest entries and confirmed the core GLocal-K
  source is byte-identical to the supplied implementation.
- Passed 19 unit tests covering independently calculated classification and
  fairness values, ID alignment, threshold boundaries, invalid inputs, blend
  arithmetic, held-out-only evaluation, and data restoration failure handling.
- Downloaded the official MovieLens archive and confirmed the three restored
  data files match the original split manifest's SHA-256 values exactly.

## Evidence

- `reports/reference-20261028/report.json`: full MAF run, configuration,
  checkpoint hashes, native and MAF metrics, environment, and criteria checks.
- `reports/reference-20261028/metrics.csv`: metric comparison in tabular form.
- `reports/reference-20261028/original_reference.json`: independently executed
  original evaluator, without the MAF adapter.
- `reports/reference-20261028/checks.json`: validation summary.
- `SOURCE_PROVENANCE.json`: byte-level source provenance and adapter boundaries.

The run used Python 3.12.13 with the exact versions in `requirements-maf.txt`.
The machine, device, and thread count are recorded in the JSON evidence. The
October 26 source-package report used a different environment; its RMSE differs
by approximately 6e-8 from this run. Native DEE is unchanged.

These checks validate this implementation and its local MAF interface. They do
not constitute a KOLAS test result or deployment in the central MAF service.

The GitHub distribution retains the computational source and model hashes while omitting historical transfer logs and redundant documents. Its original-source checksum manifest therefore has fewer entries. Current distribution checks are recorded in `reports/release-20261202/`; the historical report above remains unchanged.

## GitHub release validation — December 2, 2026

The new distribution was run on all 100,020 held-out ratings. All native and MAF metrics exactly matched the October 28 reference report in the checked environment. Test RMSE was 0.8195715546607971 and DEE was 0.03416741625339759. The 24 tests passed, including five new checks for checkpoint restoration and failure handling. `reports/release-20261202/report.json` records the actual runtime environment; `checks.json` records distribution checks.

## Integrated repository validation — December 10, 2026

The integrated `recommendation/recommendation_1` package was evaluated after
fresh unauthenticated downloads of the official MovieLens archive, all three
fair-model files and the lambda-zero ZIP. Archive and file hashes matched the
manifests. The preserved 15 source/data/model files and the adapter's copied
GLocal-K core passed checksum verification. All six dependency versions matched
`requirements-maf.txt`; editable installation and dependency consistency were
also checked. All 29 unit tests passed, including five additional baseline
archive checks for corruption, unsafe destinations and preservation of local
files.

The complete 100,020 held-out ratings were evaluated with the MAF wrapper and
the separate lambda-zero comparison command. Fair-model Test RMSE was
0.8195715546607971 and DEE was 0.03416741625339759. Lambda-zero Test RMSE was
0.8194907307624817 and DEE was 0.12013942322570381. The baseline RMSE differs
from the December 2 reference by approximately 6e-8; all nine native metrics
for both models agreed with that reference within absolute tolerance 1e-6.
No retraining or model selection was performed during this repository update.

Evidence is in `reports/integration-20261210/`: `report.json`, `metrics.csv`,
`comparison.json` and `checks.json`. Reports retain actual environment details.
RMSE and DEE meet the recorded targets; the relative RMSE increase against the
lambda-zero comparison model is approximately 0.00986%. This is a reproducible
model comparison, not an accredited test certificate.
