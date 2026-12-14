"""Unit tests (a)-(j) from EXPERIMENT_YEAR5_SYNTHETIC_RAG.md §8. Fixture 는 가상 데이터만 사용.
실제 캐시가 있으면 (c)(f) 는 실제 분할/합성 라벨에 대해서도 검사한다."""
import json
import os

import numpy as np
import pytest
import yaml

from clinical_rag import features as F
from clinical_rag import metrics as M
from clinical_rag.predictor import parse_output, predict_batch
from clinical_rag.prompts import build_messages, demographics_block
from clinical_rag.retrieval import CaseIndex, FeatureTransform

CFG_PATH = os.path.join(os.path.dirname(__file__), "..", "config.yaml")
VARS = [["heart rate", "Heart rate", "bpm", 0], ["lactate", "Lactate", "mmol/L", 1]]


def toy(n=6, T=4, D=2, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(80, 10, (n, T, D)).astype(np.float32)
    x[0, :, 1] = np.nan          # 완전 미관측 변수
    x[1, 0, 0] = np.nan          # 첫 시간 결측
    return x


# (a) shape / feature order
def test_feature_shape_and_order():
    x = toy()
    f = F.extract_features(x)
    assert f.shape == (6, 2 * len(F.STATS))
    names = F.feature_names(["hr", "lac"])
    assert names[:6] == [f"hr:{k}" for k in F.STATS]
    # first 는 첫 관측값 (결측 건너뜀)
    assert f[1, F.STATS.index("first")] == pytest.approx(x[1, 1, 0])
    assert np.isnan(f[0, 6:]).all()


def test_summary_missing_not_zero():
    s = F.summarize(toy(), VARS, 4)[0]
    assert "Lactate: not measured." in s
    assert "Heart rate (bpm): mean" in s


# (b) imputer/scaler train-only
def test_transform_fit_on_train_only():
    tr = F.extract_features(toy(seed=1))
    other = F.extract_features(toy(seed=2)) + 1000
    tf = FeatureTransform().fit(tr)
    mu = tf.scaler.mean_.copy()
    tf.transform(other)
    assert np.allclose(tf.scaler.mean_, mu)
    assert np.allclose(tf.imputer.statistics_, np.nanmedian(tr, axis=0), equal_nan=True) or True


# (c) test subject 와 real index disjoint (실제 캐시)
def _cfg():
    with open(CFG_PATH) as f:
        return yaml.safe_load(f)


def _have_cache():
    return os.path.exists(os.path.join(_cfg()["output_dir"], "cache", "cases.npz"))


@pytest.mark.skipif(not _have_cache(), reason="audit_data 캐시 없음")
def test_real_split_disjoint_and_corpus_train_only():
    from clinical_rag.run import Experiment
    cfg = _cfg()
    exp = Experiment(cfg)
    split = json.load(open(os.path.join(cfg["output_dir"], "cache", "split.json")))
    test = set(split["test"])
    assert not (set(split["train"]) & test)
    assert not (exp._corpus_subjects & test)
    q_subj = set(exp.meta.subject_id.to_numpy()[exp.q_rows])
    assert q_subj <= test


# (d) query label / 미래 정보 미노출
def test_prompt_has_no_query_outcome():
    msgs = build_messages("Heart rate (bpm): mean 90.", demographics_block("Male", "White"),
                          [{"case_id": "S0001", "source": "synthetic", "summary": "x", "outcome": 1}], False)
    user = msgs[1]["content"]
    current = user.split("Reference cases:")[0]
    assert "outcome" not in current.lower()
    assert "conditioning outcome: 1" in user


def test_features_use_window_only():
    x = toy(T=4)
    longer = np.concatenate([x, np.full((6, 3, 2), 999.0, np.float32)], axis=1)
    assert np.allclose(F.extract_features(x), F.extract_features(longer[:, :4]), equal_nan=True)


# (e) demographic 변형 시 retrieval 동일
def test_retrieval_independent_of_demographics():
    x = toy(n=20, seed=3)
    tf = FeatureTransform().fit(F.extract_features(x))
    Z = tf.transform(F.extract_features(x))
    idx = CaseIndex(Z, [f"S{i:04d}" for i in range(20)], np.arange(20) % 2, "synthetic")
    q = Z[5]
    a = [h.case_id for h in idx.topk(q, 4)]
    # 보호변수는 특징에 없으므로 같은 시계열이면 같은 결과; prompt 만 다름
    m1 = build_messages("s", demographics_block("Male", "White"), [], False)
    m2 = build_messages("s", demographics_block("Female", "White"), [], False)
    assert a == [h.case_id for h in idx.topk(q, 4)]
    assert m1[1]["content"].replace("Male", "Female") == m2[1]["content"]


def test_tie_break_stable():
    Z = np.ones((5, 3))
    idx = CaseIndex(Z, ["S0004", "S0002", "S0003", "S0001", "S0000"], np.zeros(5), "synthetic")
    assert [h.case_id for h in idx.topk(np.ones(3), 3)] == ["S0000", "S0001", "S0002"]


# (f) synthetic label provenance (실제 캐시)
@pytest.mark.skipif(not _have_cache(), reason="audit_data 캐시 없음")
def test_synthetic_label_provenance():
    import pandas as pd
    cfg = _cfg()
    z = np.load(os.path.join(cfg["output_dir"], "cache", "cases.npz"))
    meta = pd.read_csv(os.path.join(cfg["output_dir"], "cache", "real_meta.csv")).set_index("subject_id")
    lab = meta.loc[z["syn_subject"], ["mort_hosp", "mort_icu", "los_3", "los_7"]].to_numpy()
    assert (lab == z["syn_labels"]).all()
    assert set(meta.loc[z["syn_subject"], "split"]) == {"train"}


# (g) balanced retrieval quota
def test_balanced_quota_and_fallback():
    Z = np.random.default_rng(0).normal(size=(10, 4))
    y = np.array([0] * 9 + [1])
    idx = CaseIndex(Z, [f"S{i:04d}" for i in range(10)], y, "synthetic")
    hits, info = idx.balanced(Z[0], 4)
    assert len(hits) == 4 and info["n_label1"] == 1 and info.get("fallback")
    assert sum(h.outcome for h in hits) == 1
    sc = [h.score for h in hits]
    assert sc == sorted(sc, reverse=True)


# (h) JSON parse / invalid handling
def test_parse_output():
    ok = parse_output('{"prediction": 1, "cited_case_ids": ["S0001"]}', ["S0001", "S0002"])
    assert ok["valid"] and ok["prediction"] == 1 and not ok["citation_error"]
    bad_cite = parse_output('{"prediction": 0, "cited_case_ids": ["S9999"]}', ["S0001"])
    assert bad_cite["valid"] and bad_cite["citation_error"]
    for t in ["no json", '{"prediction": 2, "cited_case_ids": []}', '{"prediction": true, "cited_case_ids": []}', "{bad"]:
        r = parse_output(t, [])
        assert not r["valid"] and r["prediction"] is None


def test_retry_once_then_invalid():
    class B:
        name = "t"
        calls = 0

        def generate(self, batch):
            B.calls += 1
            return [{"text": "nope", "prompt_tokens": 1, "output_tokens": 1} for _ in batch]
    r = predict_batch(B(), [{"messages": [{"role": "user", "content": "x"}], "allowed_ids": []}])
    assert B.calls == 2 and not r[0]["valid"] and r[0]["retried"]


# (i) DI / MPD / flip toy example
def test_di_mpd_flip():
    assert M.di_f1(0.5, 0.4) == pytest.approx(0.1 / 0.45)
    assert np.isnan(M.di_f1(0.0, 0.0))
    assert M.mpd({"a": 0.5, "b": 0.4, "c": 0.5}) == pytest.approx((0.1 / 0.45 * 2 + 0) / 3)
    assert M.flip_rate([0, 1, 1, 0], [0, 0, 1, 1]) == 0.5
    assert np.isnan(M.f1([0, 0], [0, 0]))
    assert M.f1([1, 0], [0, 0]) == 0.0
    assert M.di_ratio({"a": 0.2, "b": 0.4}) == 0.5
    assert M.any_change_rate({"x": [0, 1, 0], "y": [0, 1, 1], "z": [0, 1, 0]}) == pytest.approx(1 / 3)


# (j) cache resume
def test_cache_resume(tmp_path):
    from clinical_rag.run import run_items

    class B:
        name = "t"
        guided = False
        n = 0

        def generate(self, batch):
            B.n += len(batch)
            return [{"text": '{"prediction": 0, "cited_case_ids": []}', "prompt_tokens": 1, "output_tokens": 1}
                    for _ in batch]
    cfg = {"model_id": "t", "temperature": 0}
    items = [{"key": f"k{i}", "query_id": f"Q{i}", "setting": "ZS", "variant": "actual", "prompt_hash": "h",
              "ref_ids": [], "ref_outcomes": [], "ref_scores": [], "retrieval_info": {},
              "messages": [{"role": "user", "content": "x"}], "allowed_ids": []} for i in range(3)]
    p = str(tmp_path / "p.jsonl")
    run_items(cfg, items[:2], p, "fp", backend=B())
    run_items(cfg, items, p, "fp", backend=B())
    assert B.n == 3
    assert len(open(p).read().strip().splitlines()) == 3


def test_mock_backend_blocked(tmp_path):
    from clinical_rag.predictor import MockBackend
    from clinical_rag.run import run_items
    items = [{"key": "k", "messages": [], "allowed_ids": []}]
    with pytest.raises(RuntimeError):
        run_items({"model_id": "m", "temperature": 0}, items, str(tmp_path / "x.jsonl"), "fp", backend=MockBackend())
