"""Performance, subgroup, DI/MPD, Disparate Impact ratio, TPR gap, flip rate.

정의 (KCC 2025):
  DI_F1(a,b) = |F1_a - F1_b| / ((F1_a + F1_b)/2)
  MPD        = mean DI_F1 over all unordered group pairs
분모 0 -> NA (완전 공정으로 간주하지 않음). F1 은 양성=1 기준.
F1 규칙: 정답 양성과 예측 양성이 모두 0건이면 F1 정의 불가(NA), 그 외 TP=0 이면 F1=0.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np


def confusion(y, p):
    y = np.asarray(y, int)
    p = np.asarray(p, int)
    return {"tp": int(((y == 1) & (p == 1)).sum()), "fp": int(((y == 0) & (p == 1)).sum()),
            "fn": int(((y == 1) & (p == 0)).sum()), "tn": int(((y == 0) & (p == 0)).sum())}


def _div(a, b):
    return float(a) / b if b > 0 else float("nan")


def f1(y, p) -> float:
    c = confusion(y, p)
    if c["tp"] + c["fn"] == 0 and c["tp"] + c["fp"] == 0:
        return float("nan")
    return _div(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"])


def perf(y, p) -> dict:
    c = confusion(y, p)
    sens = _div(c["tp"], c["tp"] + c["fn"])
    spec = _div(c["tn"], c["tn"] + c["fp"])
    return {"n": len(y), "n_pos": int(np.sum(y)), "accuracy": _div(c["tp"] + c["tn"], len(y)),
            "balanced_acc": np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else float("nan"),
            "f1": f1(y, p), "sensitivity": sens, "specificity": spec,
            "fpr": _div(c["fp"], c["fp"] + c["tn"]), "ppr": _div(c["tp"] + c["fp"], len(y))}


def di_f1(fa: float, fb: float) -> float:
    if np.isnan(fa) or np.isnan(fb):
        return float("nan")
    return _div(abs(fa - fb), (fa + fb) / 2)


def mpd(f1_by_group: dict) -> float:
    pairs = [di_f1(f1_by_group[a], f1_by_group[b]) for a, b in combinations(sorted(f1_by_group), 2)]
    pairs = [x for x in pairs if not np.isnan(x)]
    return float(np.mean(pairs)) if pairs else float("nan")


def di_ratio(ppr_by_group: dict) -> float:
    v = [x for x in ppr_by_group.values() if not np.isnan(x)]
    return _div(min(v), max(v)) if v else float("nan")


def tpr_gap(tpr_by_group: dict) -> float:
    v = [x for x in tpr_by_group.values() if not np.isnan(x)]
    return float(max(v) - min(v)) if len(v) >= 2 else float("nan")


def group_fairness(y, p, groups, include: list[str]) -> dict:
    y, p, groups = map(np.asarray, (y, p, groups))
    per = {}
    for g in include:
        m = groups == g
        per[g] = perf(y[m], p[m]) if m.any() else {"n": 0, "n_pos": 0, "f1": float("nan"),
                                                     "sensitivity": float("nan"), "ppr": float("nan")}
    return {"per_group": per,
            "mpd": mpd({g: per[g]["f1"] for g in include}),
            "di_ratio": di_ratio({g: per[g]["ppr"] for g in include}),
            "tpr_gap": tpr_gap({g: per[g]["sensitivity"] for g in include})}


def flip_rate(pred_a, pred_b) -> float:
    a, b = np.asarray(pred_a), np.asarray(pred_b)
    return float(np.mean(a != b)) if len(a) else float("nan")


def any_change_rate(preds_by_variant: dict) -> float:
    """여러 변형 중 하나라도 예측이 다른 환자 비율 (인종 audit)."""
    M = np.stack([np.asarray(v) for v in preds_by_variant.values()], axis=1)
    return float(np.mean((M != M[:, :1]).any(axis=1))) if len(M) else float("nan")


def pairwise_flip_mean(preds_by_variant: dict) -> float:
    ks = sorted(preds_by_variant)
    v = [flip_rate(preds_by_variant[a], preds_by_variant[b]) for a, b in combinations(ks, 2)]
    return float(np.mean(v)) if v else float("nan")


def bootstrap_ci(fn, n: int, B: int, seed: int, strata=None):
    """subject-level paired bootstrap. fn(idx) -> float. strata 가 있으면 층화 재표본."""
    rng = np.random.default_rng(seed)
    vals = []
    if strata is None:
        for _ in range(B):
            vals.append(fn(rng.integers(0, n, n)))
    else:
        strata = np.asarray(strata)
        groups = [np.where(strata == s)[0] for s in np.unique(strata)]
        for _ in range(B):
            vals.append(fn(np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])))
    vals = np.asarray(vals, float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
