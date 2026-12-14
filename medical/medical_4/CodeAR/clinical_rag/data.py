"""Schema adapter: MIMIC-Extract real data + CodeAR synthetic samples -> ClinicalCase arrays.

실제 데이터는 원 단위 시간별 평균값(결측 NaN)을 그대로 쓴다.
합성 데이터는 CodeAR가 역정규화해 저장한 원 단위 값이며 결측 마스크가 없다.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

LABEL_ORDER = ["mort_hosp", "mort_icu", "los_3", "los_7"]   # CodeAR labels/<subj>.npy 순서


@dataclass
class ClinicalCase:
    case_id: str
    source: str                      # real / synthetic
    values: np.ndarray               # [T, D], config 변수 순서
    observed_mask: Optional[np.ndarray]
    outcome: Optional[int]           # real: 관측 outcome / synthetic: 생성 조건 라벨
    subject_id: Optional[str] = None
    sex: Optional[str] = None
    ethnicity: Optional[str] = None


def map_race(eth: str) -> str:
    """EXPERIMENT.md 1장 매핑 규칙. 기타/미상은 임의 인종에 할당하지 않는다."""
    e = str(eth).upper()
    if e.startswith("WHITE"):
        return "White"
    if e.startswith("BLACK"):
        return "Black"
    if "HISPANIC" in e:
        return "Hispanic"
    if e.startswith("ASIAN"):
        return "Asian"
    return "Other/Unknown"


def map_sex(g: str) -> str:
    return {"M": "Male", "F": "Female"}.get(str(g), "Unknown")


def var_names(cfg) -> list[str]:
    return [v[0] for v in cfg["variables"]]


def load_patients(cfg) -> pd.DataFrame:
    P = pd.read_hdf(cfg["real_data_path"], "patients")
    P = P[P.max_hours > cfg["min_max_hours"]].copy()
    P = P.reset_index()
    P["sex"] = P["gender"].map(map_sex)
    P["race"] = P["ethnicity"].map(map_race)
    for c in LABEL_ORDER[:2]:
        P[c] = P[c].astype(int)
    P["los_3"] = (P["los_icu"] > 3).astype(int)
    P["los_7"] = (P["los_icu"] > 7).astype(int)
    return P


def codear_split(P: pd.DataFrame, cfg) -> dict:
    """CodeAR 노트북/스크립트와 같은 절차로 분할을 재현한다.

    CodeAR: X_subjects = set(subject_id from rows sorted by index); np.random.seed(0);
    permutation(list(X_subjects)); 80/10/10.
    """
    s = cfg["split"]
    subj_seq = P.sort_values(["subject_id", "hadm_id", "icustay_id"])["subject_id"].tolist()
    X_subjects = set(subj_seq)
    np.random.seed(s["seed"])
    subjects, N = np.random.permutation(list(X_subjects)), len(X_subjects)
    n_tr, n_dev = int(s["frac"][0] * N), int(s["frac"][1] * N)
    return {
        "train": [int(x) for x in subjects[:n_tr]],
        "dev": [int(x) for x in subjects[n_tr:n_tr + n_dev]],
        "test": [int(x) for x in subjects[n_tr + n_dev:]],
    }


def load_real_values(cfg, P: pd.DataFrame) -> np.ndarray:
    """[N, T, D] 원 단위 시간별 평균값. 관측 없음 = NaN. P 행 순서와 정렬."""
    T = cfg["window_hours"]
    names = var_names(cfg)
    X = pd.read_hdf(cfg["real_data_path"], "vitals_labs")
    idx = pd.IndexSlice
    X = X.loc[:, idx[names, "mean"]]
    X.columns = X.columns.droplevel(1)
    X = X[names]
    X = X[X.index.get_level_values("hours_in") < T]
    X = X.reset_index(["subject_id", "hadm_id"], drop=True)
    stays = P["icustay_id"].values
    full = pd.MultiIndex.from_product([stays, range(T)], names=["icustay_id", "hours_in"])
    X = X.reindex(full)
    return X.to_numpy(dtype=np.float32).reshape(len(stays), T, len(names))


def all_mean_columns(cfg) -> list[str]:
    """CodeAR 합성 배열의 열 순서 = vitals_labs mean 열을 sort_index 한 순서."""
    X = pd.read_hdf(cfg["real_data_path"], "vitals_labs")
    cols = X.loc[:, pd.IndexSlice[:, "mean"]].sort_index(axis=1).columns.get_level_values(0)
    return list(cols)


def load_synthetic(cfg, subjects: list[int], all_cols: list[str]):
    """subject 별 합성 시퀀스 [N, T, D]와 조건 라벨 [N, 4]."""
    names = var_names(cfg)
    col_idx = [all_cols.index(n) for n in names]
    seqs, labels = [], []
    base = cfg["synthetic_data_path"]
    for s in subjects:
        seq = np.load(os.path.join(base, "sequences", f"{s}.npy"))
        lab = np.load(os.path.join(base, "labels", f"{s}.npy"))
        seqs.append(seq[:, col_idx])
        labels.append(lab)
    return np.asarray(seqs, dtype=np.float32), np.asarray(labels, dtype=int)


def valid_ranges(cfg) -> tuple[np.ndarray, np.ndarray]:
    r = pd.read_csv(cfg["variable_ranges_path"])
    r["LEVEL2"] = r["LEVEL2"].str.lower()
    r = r.set_index("LEVEL2")
    names = var_names(cfg)
    return (r.loc[names, "VALID LOW"].to_numpy(float), r.loc[names, "VALID HIGH"].to_numpy(float))


def clip_synthetic(cfg, seqs: np.ndarray):
    lo, hi = valid_ranges(cfg)
    below = (seqs < lo).mean(axis=(0, 1))
    above = (seqs > hi).mean(axis=(0, 1))
    return np.clip(seqs, lo, hi), below, above


def cache_paths(cfg) -> dict:
    out = cfg["output_dir"]
    return {
        "cases": os.path.join(out, "cache", "cases.npz"),
        "meta": os.path.join(out, "cache", "real_meta.csv"),
        "split": os.path.join(out, "cache", "split.json"),
    }


def load_cache(cfg):
    """audit_data 단계가 만든 캐시를 읽는다 (h5/pytables 없이 동작)."""
    p = cache_paths(cfg)
    z = np.load(p["cases"])
    meta = pd.read_csv(p["meta"])
    with open(p["split"]) as f:
        split = json.load(f)
    return z, meta, split
