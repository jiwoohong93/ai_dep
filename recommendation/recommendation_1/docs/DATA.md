# MovieLens 1M data

Dataset homepage: <https://grouplens.org/datasets/movielens/1m/>  
Official download: <https://files.grouplens.org/datasets/movielens/ml-1m.zip>

This repository includes fixed split artifacts and checksums, but **omits the three raw MovieLens `.dat` files**. Acquire those files directly from GroupLens:

```bash
python scripts/download_data.py
```

For offline preparation using a previously downloaded official archive:

```bash
python scripts/download_data.py --archive /path/to/ml-1m.zip
```

The script checks the data against the expected SHA-256 values and places it at
the paths required by the unchanged checkpoints and split:

```text
original/AI_DEP_minimal/data/MovieLens_1M/
    movielens_1m_dataset.dat
    users.dat
    movies.dat
original/AI_DEP_minimal/data/split_indices.npz
original/AI_DEP_minimal/data/split_manifest.json
```

`movielens_1m_dataset.dat` is the original package's name for the MovieLens ratings
file. In the official archive the corresponding file is named `ratings.dat`.
Ratings use `UserID::MovieID::Rating::Timestamp`. User metadata supplies the M/F
attribute, and movie metadata supplies the genre groups used by native DEE.
Acquisition and verification scripts restore the official files at the required locations.

## Fixed split and model input

- 1,000,209 observed ratings from 6,040 users and 3,706 rated movies.
- Matrix rows are movies and columns are users, each sorted by original ID.
- 900,189 observed training entries and 100,020 observed test entries.
- Original split settings: seed 1234 and test fraction 0.1.
- Saved source-row indices restore the test split without a new RNG draw.
- The manifest records source-file and reconstructed-matrix SHA-256 hashes.

The training matrix contains only training ratings. Test values are retained
for evaluation and never inserted into the model's input. The supplied
checkpoints require the original ID order and data split; the runner checks
their compatibility instead of silently using a different dataset.

## Two evaluation populations

Native RMSE uses observed test entries. Native DEE uses the full cross-product
of all users and movies assigned to the original two sensitive genre groups.
The grouping uses the source code's male-preferred genre check before the
female-preferred check; it is not changed to an exclusive or newly inferred
grouping by the adapter.

The AIF360 representation contains the 100,020 observed test pairs. Its truth and
prediction labels are both thresholded at rating 3. Missing entries have no
ground-truth classification label and are not inserted as negative examples.
MAF gender metrics and native gender-by-genre DEE are therefore reported
separately.

## Usage conditions and citation

The original GroupLens terms are included in
`licenses/MovieLens-1M-README.txt`. They permit research use subject to the stated
conditions, require acknowledgment, prohibit implied endorsement, and require
separate permission for redistribution and commercial use. This repository
therefore distributes download instructions and checksums instead of the raw
dataset. Inclusion in a local working copy does not grant new redistribution
rights. Follow the original terms when using the downloaded data.

Please cite:

F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History
and Context*. ACM Transactions on Interactive Intelligent Systems 5(4), Article
19. <https://doi.org/10.1145/2827872>.

Neither GroupLens nor the University of Minnesota endorses this submission.
