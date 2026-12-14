"""synthetic_rag: 데이터가 적은 병원 시나리오에서 합성 RAG vs 실제 RAG.

근거 요약 prompt (상위 k 사례 outcome 수치 요약 + 대표 k_show 사례 + 공정성 지시문) 를 그대로 쓰고 검색 대상만 바꾼다.
- ZS          : Baseline (LLM 단독, 기본 prompt)
- REAL100_EV  : 실제 train 무작위 100명 corpus (observed outcome)
- REAL300_EV  : 실제 train 무작위 300명 corpus
- SYNALL_EV   : CodeAR 합성 19,155 전부 (conditioning outcome) = Ours
선택은 모두 dev: 근거 수 k = dev kNN 다수결 AUROC 최대 (LLM 미사용), threshold = dev BA 최대. test 는 rag_report 에서 1회.
보호변수 표기 변경은 settings (ZS, SYNALL_EV) 에만, 실제 corpus 비교군은 본 예측(actual)만.

stages: rag_select (CPU) -> rag_prob (GPU, shard) -> rag_report (CPU)
"""
from __future__ import annotations

import glob
import hashlib
import json

import numpy as np
import pandas as pd

from . import data as D
from . import features as F
from .prompts import build_messages, demographics_block, evidence_block, prompt_hash
from .retrieval import CaseIndex
from .run import Experiment, out

LD = ("REAL100_EV", "REAL300_EV", "SYNALL_EV")


class _Summ(dict):
    def __init__(self, base, resolver):
        super().__init__(base)
        self._r = resolver

    def __missing__(self, cid):
        v = self._r(cid)
        self[cid] = v
        return v


class EvidenceRAGExperiment(Experiment):
    LDS = LD   # 하위 클래스가 corpus 를 추가할 수 있게

    def __init__(self, cfg, ksel=None):
        super().__init__(cfg)
        ld = cfg["lowdata"]
        z, meta, _ = D.load_cache(cfg)
        train_idx = np.where(meta.split == "train")[0]
        task = cfg["task"]
        rng = np.random.default_rng(ld["seed"])
        self.indices, self._src, self._vals, self._pos = {}, {}, {}, {}
        for name in LD:
            if name == "SYNALL_EV":
                vals = z["syn_values"]
                y = z["syn_labels"][:, D.LABEL_ORDER.index(task)]
                perm = rng.permutation(len(vals))
                ids = [f"A{i:05d}" for i in perm]           # pseudonymous, subject 와 무관
                src = "synthetic"
            else:
                n = ld["real_n"][name]
                rows = np.sort(rng.choice(train_idx, n, replace=False))
                vals = z["real_values"][rows]
                y = meta[task].to_numpy()[rows]
                perm = rng.permutation(n)
                ids = [f"L{n}_{i:03d}" for i in perm]
                src = "real"
            self.indices[name] = CaseIndex(self.tf.transform(F.extract_features(vals)), ids, y, src)
            self._src[name], self._vals[name] = src, vals
            self._pos[name] = {c: i for i, c in enumerate(ids)}
        self.ld_info = {n: {"corpus_size": len(self._vals[n]), "pos": int(self.indices[n].outcomes.sum()),
                            "source": self._src[n]} for n in LD}
        self.summ = _Summ(self.summ, self._resolve)
        self.ksel = ksel or {}
        self._hit_cache = {}

    def _resolve(self, cid):
        for name in self.LDS:
            if cid in self._pos[name]:
                i = self._pos[name][cid]
                return F.summarize(self._vals[name][i:i + 1], self.vars, self.cfg["window_hours"])[0]
        raise KeyError(cid)

    def hits(self, qi, name, k):
        key = (qi, name, k)
        if key not in self._hit_cache:
            self._hit_cache[key] = self.indices[name].topk(self.q_z[qi], k)
        return self._hit_cache[key]

    def item(self, qi, setting, sex=None, race=None, variant="actual"):
        if setting not in self.LDS:
            return super().item(qi, setting, sex=sex, race=race, variant=variant)
        k = int(self.ksel[setting])
        ev = self.hits(qi, setting, k)
        n_pos = int(sum(h.outcome for h in ev))
        shown = ev[:self.cfg["k_show"]]
        refs = [{"case_id": h.case_id, "source": h.source, "score": h.score, "outcome": h.outcome,
                 "summary": self.summ[h.case_id]} for h in shown]
        g = self.gold.iloc[qi]
        demo = demographics_block(g.sex if sex is None else sex, g.race if race is None else race)
        msgs = build_messages(self.q_summary[qi], demo, refs, True, evidence_block(k, n_pos, self._src[setting]),
                              ev_source=self._src[setting])
        ph = prompt_hash(msgs)
        key = hashlib.sha256(json.dumps([self.cfg["model_id"], ph, self.cfg["temperature"], self.cfg["max_new_tokens"],
                                         self.cfg.get("guided_json"), self.fingerprint, "synthetic_rag"]).encode()).hexdigest()[:20]
        return {"key": key, "query_id": self.qids[qi], "setting": setting, "variant": variant, "messages": msgs,
                "prompt_hash": ph, "allowed_ids": [r["case_id"] for r in refs], "ref_ids": [r["case_id"] for r in refs],
                "ref_outcomes": [r["outcome"] for r in refs], "ref_scores": [r["score"] for r in refs],
                "retrieval_info": {"n_evidence": k, "n_pos": n_pos}}


def _dev(cfg, ksel=None):
    return EvidenceRAGExperiment(dict(cfg, query_split="dev", test_n=None), ksel)


def stage_rag_select(cfg):
    """근거 수 k: dev 에서 상위 k 사례 outcome 비율(kNN 다수결)의 AUROC 최대. LLM/test 미사용."""
    from sklearn.metrics import roc_auc_score
    dev = _dev(cfg)
    y = dev.gold.y.to_numpy()
    rows, ksel = [], {}
    for name in LD:
        idx = dev.indices[name]
        S = (dev.q_z / np.maximum(np.linalg.norm(dev.q_z, axis=1, keepdims=True), 1e-12)) @ idx.Zn.T
        best = None
        for k in dev.cfg["lowdata"]["k_candidates"]:
            if k >= len(idx.case_ids):
                continue
            top = np.argpartition(-S, k, axis=1)[:, :k]
            a = float(roc_auc_score(y, idx.outcomes[top].mean(1)))
            rows.append({"setting": name, "k": k, "dev_knn_auroc": a})
            if best is None or a > best[1] + 1e-12:
                best = (k, a)
        ksel[name] = best[0]
        print(f"[rag_select] {name}: corpus {len(idx.case_ids)} (pos {int(idx.outcomes.sum())}) -> k={best[0]} (dev kNN AUROC {best[1]:.3f})")
    with open(out(cfg, "evidence_k_selection.json"), "w") as f:
        json.dump({"k": ksel, "table": rows, "corpus": dev.ld_info,
                   "rule": "dev kNN 다수결 AUROC 최대 k (동점이면 작은 k)"}, f, indent=1)


def _ksel(cfg):
    with open(out(cfg, "evidence_k_selection.json")) as f:
        return json.load(f)["k"]


def stage_rag_prob(cfg, shard, nshard):
    from vllm import LLM
    from .final import _score_items, build_items
    ksel = _ksel(cfg)
    arms = cfg["settings"] + cfg["extra_arms"]
    dev = _dev(cfg, ksel)
    test = EvidenceRAGExperiment(cfg, ksel)
    dev_items = [dev.item(i, s) for i in range(len(dev.qids)) if i % nshard == shard for s in arms]
    _, test_items = build_items(test, cfg, shard, nshard)
    test_items += [test.item(i, s) for i in range(len(test.qids)) if i % nshard == shard for s in cfg["extra_arms"]]
    llm = LLM(model=cfg["model_id"], max_model_len=cfg["max_model_len"], seed=cfg["seed"],
              gpu_memory_utilization=cfg["gpu_memory_utilization"],
              tensor_parallel_size=cfg.get("tensor_parallel_size", 1), enable_prefix_caching=True,
              disable_log_stats=True)
    tok = llm.get_tokenizer()
    _score_items(llm, tok, dev_items, out(cfg, f"prob_dev.shard{shard}of{nshard}.jsonl"))
    _score_items(llm, tok, test_items, out(cfg, f"prob_test.shard{shard}of{nshard}.jsonl"))


def stage_rag_report(cfg):
    from sklearn.metrics import roc_auc_score
    from . import final as FN
    from . import metrics as M
    FN._configure(cfg)
    names = cfg["method_names"]
    ksel = _ksel(cfg)
    arms = cfg["settings"] + cfg["extra_arms"]
    dev = _dev(cfg, ksel)
    test = EvidenceRAGExperiment(cfg, ksel)

    def load(pat):
        return pd.DataFrame([json.loads(l) for p in sorted(glob.glob(out(cfg, pat))) for l in open(p)])
    pdv, pts = load("prob_dev.shard*.jsonl"), load("prob_test.shard*.jsonl")
    ydev = dev.gold.set_index("query_id")
    thr, notes = {}, []
    for s in arms:
        g = pdv[pdv.setting == s].dropna(subset=["p1"]).drop_duplicates("query_id")
        t, ba = FN.choose_threshold(ydev.loc[g.query_id, "y"].to_numpy(), g.p1.to_numpy())
        thr[s] = t
        notes.append(f"{names[s]}: k={ksel.get(s, '-')}, dev {len(g)}명 BA 최대 threshold {t:.3g} (dev BA {ba:.3f})")
    with open(out(cfg, "thresholds_from_dev.json"), "w") as f:
        json.dump({"thresholds": thr, "k": ksel, "rule": "dev balanced accuracy max"}, f, indent=1)

    allit, _ = FN.build_items(test, cfg)
    allit += [test.item(i, s) for i in range(len(test.qids)) for s in cfg["extra_arms"]]
    P = pts.dropna(subset=["p1"]).drop_duplicates("key").set_index("key").p1
    rows, missing = [], 0
    for it in allit:
        if it["key"] not in P.index:
            missing += 1
            continue
        p1 = float(P[it["key"]])
        pred = int(p1 >= thr[it["setting"]])
        rows.append({"query_id": it["query_id"], "setting": it["setting"], "variant": it["variant"], "key": it["key"],
                     "valid": True, "prediction": pred, "p1": p1, "citation_error": False, "cited_case_ids": [],
                     "ref_ids": it["ref_ids"], "ref_outcomes": it["ref_outcomes"], "ref_scores": it["ref_scores"],
                     "prompt_tokens": np.nan, "latency_s": np.nan,
                     "raw": json.dumps({"p_death": round(p1, 6), "threshold_from_dev": round(thr[it["setting"]], 6),
                                        "prediction": pred})})
    df = pd.DataFrame(rows)
    info = test.ld_info
    notes = ["synthetic_rag = 근거 요약 prompt 에 검색 대상만 바꾼 데이터 부족 병원 시나리오. dev 진단(합성 corpus 크기)을 보고 설계. "
             "근거 수 k 는 dev kNN 다수결, threshold 는 dev BA 최대로 선택. test 는 1회 평가.",
             "corpus: " + ", ".join(f"{names[n]} {info[n]['corpus_size']}명(양성 {info[n]['pos']})" for n in LD),
             "실제 corpus 는 train 에서 seed 1개로 뽑은 표본이며, 검색 특징 표준화는 모든 비교군이 실제 train 전체 기준으로 같다."] + notes
    main_df = df[df.setting.isin(cfg["settings"])]
    FN.stage_final_report(cfg, exp=test, df=main_df, missing=missing, total=len(allit),
                          extra={"thresholds": thr, "notes": notes})

    # 비교군 표: 본 예측(actual) 4개 방법
    gold = test.gold.set_index("query_id")
    act = df[df.variant == "actual"]
    Pm = act.pivot(index="query_id", columns="setting", values="p1").reindex(test.qids)
    Pr = act.pivot(index="query_id", columns="setting", values="prediction").reindex(test.qids)
    ok = Pm.notna().all(axis=1).to_numpy()
    y = gold.loc[test.qids, "y"].to_numpy()[ok]
    Pm, Pr = Pm[ok], Pr[ok]
    tab = []
    for s in arms:
        pv = M.perf(y, Pr[s].to_numpy().astype(int))
        tab.append({"method": names[s], "corpus": info[s]["corpus_size"] if s in info else 0, "k": ksel.get(s, ""),
                    "auroc": roc_auc_score(y, Pm[s]), "balanced_acc": pv["balanced_acc"], "f1": pv["f1"],
                    "accuracy": pv["accuracy"], "sensitivity": pv["sensitivity"], "specificity": pv["specificity"],
                    "threshold": thr[s]})
    rng = np.random.default_rng(cfg["seed"])
    boots = [rng.integers(0, len(y), len(y)) for _ in range(cfg["bootstrap"])]
    comp = []
    for other in ["ZS"] + cfg["extra_arms"]:
        for metric in ("auroc", "balanced_acc", "f1"):
            def val(s, ix):
                if metric == "auroc":
                    return roc_auc_score(y[ix], Pm[s].to_numpy()[ix])
                return M.perf(y[ix], Pr[s].to_numpy()[ix].astype(int))[metric]
            full = np.arange(len(y))
            d0 = val("SYNALL_EV", full) - val(other, full)
            bs = [val("SYNALL_EV", ix) - val(other, ix) for ix in boots if y[ix].min() != y[ix].max()]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            comp.append({"comparison": f"{names['SYNALL_EV']} − {names[other]}", "metric": metric,
                         "ours": val("SYNALL_EV", full), "other": val(other, full), "diff": d0, "ci_low": lo, "ci_high": hi,
                         "conclusion": "improved" if lo > 0 else "worse" if hi < 0 else "not significant"})
    pd.DataFrame(tab).to_csv(out(cfg, "synthetic_rag_arms.csv"), index=False)
    pd.DataFrame(comp).to_csv(out(cfg, "synthetic_rag_comparison.csv"), index=False)
    with open(out(cfg, "evidence_k_selection.json")) as f:
        ktab = json.load(f)["table"]
    L = ["", "## Table L1. 데이터 부족 병원 시나리오: 검색 대상별 성능 (test 본 예측)", ""]
    L += FN._table(tab, ["method", "corpus", "k", "auroc", "balanced_acc", "f1", "accuracy", "sensitivity",
                         "specificity", "threshold"])
    L += ["", f"## Table L2. 합성 19,155 RAG 대비 차이 (paired bootstrap {cfg['bootstrap']}회, 95% CI)", ""]
    L += FN._table(comp, ["comparison", "metric", "ours", "other", "diff", "ci_low", "ci_high", "conclusion"])
    L += ["", "## 근거 수 k 선택 (dev kNN 다수결 AUROC, LLM 미사용)", ""]
    L += FN._table(ktab, ["setting", "k", "dev_knn_auroc"])
    L += ["", "실제 corpus 비교군은 train 에서 무작위 1회 추출 (seed 고정)."]
    with open(out(cfg, "REPORT_final.md"), "a") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
