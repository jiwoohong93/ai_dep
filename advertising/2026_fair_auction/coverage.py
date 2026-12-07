"""Minimal analytic coverage calculation used by payment refinement."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import integrate


SAMPLES = 60_000
MIN_X = -30.0
MAX_X = 100.0
NUM_ATTRIBUTES = 2


def _load_pickle(path: Path):
    with path.open("rb") as source:
        return pickle.load(source, encoding="latin1")


class CoverageModel:
    """Coverage oracle for one key pair and its retained advertisers.

    The original setup rebuilt advertiser objects from seven files per
    key/advertiser and then checked that they matched the advertiser objects in
    the baseline result.  The baseline result already contains those checked
    distribution objects.  This minimal version therefore loads only the two
    60,000-point coverage arrays per key/advertiser and keeps advertiser order
    from the trusted baseline result.
    """

    def __init__(
        self,
        data_root: Path,
        key_pair: tuple[int, int],
        advertiser_ids: Sequence[int],
    ) -> None:
        if len(advertiser_ids) < 2:
            raise ValueError("at least two advertisers are required")
        self.advertiser_ids = tuple(int(value) for value in advertiser_ids)
        self.num_advertisers = len(self.advertiser_ids)
        self.pdf_arrays: list[list[np.ndarray]] = [[], []]
        self.cdf_arrays: list[list[np.ndarray]] = [[], []]

        for attribute, key in enumerate(key_pair):
            for advertiser_id in self.advertiser_ids:
                directory = data_root / f"keys-{key}-adv{advertiser_id}"
                pdf = np.asarray(
                    _load_pickle(directory / "pdf_array_virtual_valuation"),
                    dtype=float,
                )
                cdf = np.asarray(
                    _load_pickle(directory / "cdf_array_virtual_valuation"),
                    dtype=float,
                )
                if pdf.shape != (SAMPLES,) or cdf.shape != (SAMPLES,):
                    raise ValueError(
                        f"unexpected coverage-array shape in {directory}: "
                        f"pdf={pdf.shape}, cdf={cdf.shape}"
                    )
                if not np.all(np.isfinite(pdf)) or not np.all(np.isfinite(cdf)):
                    raise ValueError(f"non-finite coverage input in {directory}")
                self.pdf_arrays[attribute].append(pdf)
                self.cdf_arrays[attribute].append(cdf)

    @staticmethod
    def _shift_index(value) -> int:
        return int(SAMPLES * value / (MAX_X - MIN_X))

    def _get_shift(self, shift: np.ndarray, advertiser_index: int) -> tuple[int, int]:
        # Preserve the legacy scalar/column-vector arithmetic exactly; changing
        # these bounds by one index changes the fairness acceptance gate.
        maximum = max(shift)[0]
        minimum = min(shift)[0]
        start = self._shift_index(maximum - shift[advertiser_index])
        stop = self._shift_index(minimum - shift[advertiser_index]) - 1
        expected = (
            self._shift_index(maximum - shift[0])
            - self._shift_index(minimum - shift[0])
            + 1
        )
        if start - stop == expected - 1:
            start += 1
        elif start - stop == expected + 1:
            if stop != -1:
                stop += 1
            else:
                start -= 1
        elif start - stop != expected:
            start += expected + stop - start
        if start - stop != expected:
            raise RuntimeError(
                "legacy coverage slice invariant failed: "
                f"start={start}, stop={stop}, expected={expected}"
            )
        return start, stop

    def _advertiser_coverage(
        self,
        shift: np.ndarray,
        advertiser_index: int,
        attribute: int,
    ) -> float:
        maximum = max(shift)[0]
        minimum = min(shift)[0]
        start, stop = self._get_shift(shift, advertiser_index)
        values = self.pdf_arrays[attribute][advertiser_index][start:stop]
        for other_index in range(self.num_advertisers):
            if other_index == advertiser_index:
                continue
            start, stop = self._get_shift(shift, other_index)
            values = values * self.cdf_arrays[attribute][other_index][start:stop]
        # maximum/minimum are intentionally evaluated above to match the legacy
        # function's validation path, even though the integration only needs dx.
        del maximum, minimum
        return float(integrate.simps(values, dx=((MAX_X - MIN_X) / SAMPLES)))

    def coverage_total(self, shift: np.ndarray, attribute: int) -> np.ndarray:
        values = np.asarray(shift, dtype=float)
        if values.shape == (self.num_advertisers,):
            values = values.reshape(-1, 1)
        if values.shape != (self.num_advertisers, 1):
            raise ValueError(
                "shift must have shape "
                f"({self.num_advertisers}, 1), got {values.shape}"
            )
        return np.asarray(
            [
                self._advertiser_coverage(values, index, attribute)
                for index in range(self.num_advertisers)
            ],
            dtype=float,
        )

    def __call__(self, shift: np.ndarray) -> np.ndarray:
        values = np.asarray(shift, dtype=float)
        if values.shape != (NUM_ATTRIBUTES, self.num_advertisers):
            raise ValueError(
                "shift must have shape "
                f"({NUM_ATTRIBUTES}, {self.num_advertisers}), got {values.shape}"
            )
        result = np.zeros((NUM_ATTRIBUTES, self.num_advertisers), dtype=float)
        for attribute in range(NUM_ATTRIBUTES):
            result[attribute] = self.coverage_total(
                values[attribute].reshape(-1, 1), attribute
            )
        return result
