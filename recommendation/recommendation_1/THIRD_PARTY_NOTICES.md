# Third-party notices

## GLocal-K

The base architecture is described in *GLocal-K: Global and Local Kernels for
Recommender Systems*:

- Paper: <https://arxiv.org/abs/2108.12184>
- Upstream repository: <https://github.com/usydnlp/Glocal_K>

This package preserves the laboratory-provided PyTorch implementation from
`AI_DEP_minimal`, including its original training and model artifacts.
`src/dee_mc/_glocal.py` is an unchanged copy of that package's
`GLocal_K_torch.py`; the MAF-specific adapter is separate.

The inspected source material does not contain a standalone license granting
general reuse of this implementation. This submission does not invent or apply
an upstream license, and citation alone does not grant reuse or redistribution
rights. Retain the source attribution and obtain the necessary rights before
broader redistribution or relicensing.

## Equal Experience

The DEE fairness definition and its differentiable formulation are based on
*Equal Experience in Recommender Systems*:
<https://arxiv.org/abs/2210.05936>.

DEE-MC is a name for the included application and implementation. It does not
claim authorship of the underlying paper, fairness definition, or GLocal-K
architecture.

## MovieLens 1M

The dataset is provided by GroupLens Research at the University of Minnesota:
<https://grouplens.org/datasets/movielens/1m/>.

The original usage terms and citation are retained in
`licenses/MovieLens-1M-README.txt`. Those terms include a requirement for separate
permission to redistribute the data. No endorsement by GroupLens or the
University of Minnesota is implied. See [data notes](docs/DATA.md).

## MAF and dependencies

The compatibility interface follows the supplied Konan Technology
`MSIT AI FAIR 가이드라인_240906.pdf` and `MAF2024_guide_0906.zip` examples. The
standalone adapter does not represent the full MAF service or assert acceptance
by its maintainers.

Runtime dependencies are installed from `requirements-maf.txt` and retain their
respective licenses: PyTorch, NumPy, pandas, SciPy, scikit-learn, and AIF360.
This package does not replace or relicense those projects.
