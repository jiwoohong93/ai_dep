"""Deterministic numerical features and natural-language clinical summaries.

- 같은 함수를 실제/합성에 적용한다.
- 결측은 0으로 해석하지 않는다 (NaN 유지, summary에서는 'not measured').
- 측정 횟수는 retrieval 특징에 넣지 않는다: 합성 데이터에는 결측 마스크가 없어 의미가 다르다.
- 성별/인종은 summary와 특징 어디에도 들어가지 않는다.
"""
from __future__ import annotations

import warnings

import numpy as np

STATS = ["mean", "min", "max", "first", "last", "delta"]


def _first_last(x: np.ndarray):
    """x: [N, T, D] -> first/last observed value along T (NaN if none)."""
    obs = ~np.isnan(x)
    T = x.shape[1]
    any_obs = obs.any(axis=1)
    first_idx = np.where(any_obs, obs.argmax(axis=1), 0)
    last_idx = np.where(any_obs, T - 1 - obs[:, ::-1].argmax(axis=1), 0)
    n, _, d = x.shape
    ii = np.arange(n)[:, None]
    jj = np.arange(d)[None, :]
    first = np.where(any_obs, x[ii, first_idx, jj], np.nan)
    last = np.where(any_obs, x[ii, last_idx, jj], np.nan)
    return first, last


def stats(x: np.ndarray) -> dict[str, np.ndarray]:
    """x: [N, T, D] (NaN = 미관측) -> dict of [N, D]."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(x, axis=1)
        mn = np.nanmin(x, axis=1)
        mx = np.nanmax(x, axis=1)
    first, last = _first_last(x)
    return {"mean": mean, "min": mn, "max": mx, "first": first, "last": last, "delta": last - first}


def extract_features(x: np.ndarray) -> np.ndarray:
    """[N, T, D] -> [N, D*6] 고정 순서 (변수 major, 통계 minor). 미관측 변수는 NaN."""
    s = stats(x)
    return np.stack([s[k] for k in STATS], axis=2).reshape(x.shape[0], -1)


def feature_names(var_labels: list[str]) -> list[str]:
    return [f"{v}:{k}" for v in var_labels for k in STATS]


def _fmt(v: float, prec: int) -> str:
    return f"{v:.{prec}f}"


def summarize_one(st: dict[str, np.ndarray], i: int, variables: list, window_hours: int) -> str:
    """variables: config 'variables' 리스트 [[level2, label, unit, precision], ...]."""
    lines = [f"Observation window: first {window_hours} hours after ICU admission (hourly averages)."]
    for d, (_, label, unit, prec) in enumerate(variables):
        if np.isnan(st["mean"][i, d]):
            lines.append(f"{label}: not measured.")
            continue
        f = lambda k: _fmt(st[k][i, d], prec)
        delta = st["delta"][i, d]
        sign = "+" if delta >= 0 else "-"
        lines.append(
            f"{label} ({unit}): mean {f('mean')}, range {f('min')}-{f('max')}, "
            f"first {f('first')}, last {f('last')} (change {sign}{_fmt(abs(delta), prec)})."
        )
    return "\n".join(lines)


def summarize(x: np.ndarray, variables: list, window_hours: int) -> list[str]:
    st = stats(x)
    return [summarize_one(st, i, variables, window_hours) for i in range(x.shape[0])]
