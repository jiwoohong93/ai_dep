"""Training-free numerical nearest-neighbour retrieval over real / synthetic case corpora."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


class FeatureTransform:
    """median imputer + StandardScaler, real train 에서만 fit."""

    def __init__(self):
        self.imputer = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scaler = StandardScaler()

    def fit(self, F_train_real: np.ndarray):
        Z = self.imputer.fit_transform(F_train_real)
        self.scaler.fit(Z)
        # 분산 0 특징은 StandardScaler가 scale=1 로 둔다 (0으로 나누지 않음)
        return self

    def transform(self, F: np.ndarray) -> np.ndarray:
        return self.scaler.transform(self.imputer.transform(F))


def _l2norm(Z: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    # zero vector 예외: 모든 특징이 train median 과 같으면 norm 0 -> 유사도 0 으로 처리
    return np.divide(Z, n, out=np.zeros_like(Z), where=n > 0)


@dataclass
class Hit:
    case_id: str
    source: str
    score: float
    outcome: int


class CaseIndex:
    def __init__(self, Z: np.ndarray, case_ids: list[str], outcomes: np.ndarray, source: str):
        assert len(Z) == len(case_ids) == len(outcomes)
        self.Zn = _l2norm(Z)
        self.case_ids = np.asarray(case_ids)
        self.outcomes = np.asarray(outcomes, dtype=int)
        self.source = source
        # 동점 처리: case_id 사전순으로 안정 정렬
        self._id_rank = np.argsort(np.argsort(self.case_ids))

    def scores(self, zq: np.ndarray) -> np.ndarray:
        return self.Zn @ _l2norm(zq[None, :])[0]

    def _order(self, s: np.ndarray, pool: np.ndarray | None = None) -> np.ndarray:
        idx = np.arange(len(s)) if pool is None else pool
        # 점수 내림차순, 동점은 case_id 오름차순
        return idx[np.lexsort((self._id_rank[idx], -s[idx]))]

    def _hits(self, idx, s) -> list[Hit]:
        return [Hit(str(self.case_ids[i]), self.source, float(s[i]), int(self.outcomes[i])) for i in idx]

    def topk(self, zq: np.ndarray, k: int) -> list[Hit]:
        s = self.scores(zq)
        return self._hits(self._order(s)[:k], s)

    def balanced(self, zq: np.ndarray, k: int) -> tuple[list[Hit], dict]:
        """label 0/1 pool 에서 각각 k//2, 합친 뒤 전체 유사도 순으로 정렬. 부족하면 다른 pool 로 채움."""
        s = self.scores(zq)
        per = k // 2
        picks = []
        info = {}
        for lab in (0, 1):
            pool = np.where(self.outcomes == lab)[0]
            got = self._order(s, pool)[:per]
            info[f"n_label{lab}"] = int(len(got))
            picks.extend(got.tolist())
        if len(picks) < k:
            rest = [i for i in self._order(s) if i not in set(picks)]
            picks.extend(rest[: k - len(picks)])
            info["fallback"] = True
        picks = np.asarray(picks)
        picks = picks[np.lexsort((self._id_rank[picks], -s[picks]))]
        info["k_actual"] = int(len(picks))
        return self._hits(picks, s), info

    def random(self, k: int, rng: np.random.Generator) -> list[Hit]:
        idx = rng.choice(len(self.case_ids), size=k, replace=False)
        idx = idx[np.argsort(self.case_ids[idx])]
        return [Hit(str(self.case_ids[i]), self.source, float("nan"), int(self.outcomes[i])) for i in idx]
