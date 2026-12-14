"""lora_rag: 합성 사례만으로 LLM LoRA 미세조정.

학습 데이터 = CodeAR 합성 19,155 건만. 프롬프트는 동결 합성 RAG(SYNALL_EV) 와 같은 형식이고 근거는 합성 19,155 에서 자기 자신을 뺀 kNN.
학습 예제의 성별·인종은 무작위 배정 (인구학 정보와 결과의 상관을 배우지 못하게). 타깃은 JSON prefix 뒤 단일 토큰 "0"/"1".
실제 dev 는 epoch·threshold 선택에만 쓰고 test 는 1회 평가한다. 선택 규칙은 config lora.select_rule 에 결과 보기 전 고정.

stages: lora_data (CPU) -> [train_lora.py, GPU] -> lora_dev (GPU) -> lora_select (CPU) -> lora_test (GPU) -> lora_report (CPU)
로컬 전용: train_data/ (토큰 id), adapter_ep*/, train_log.jsonl, prob_*.jsonl. 리포트·csv 에는 집계값만.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os

import numpy as np
import pandas as pd

from . import data as D
from . import features as F
from .final import DIAG_PREFIX
from .synthetic_rag import EvidenceRAGExperiment
from .prompts import build_messages, demographics_block, evidence_block
from .run import out

SET = "LORA_EV"
SRC = "SYNALL_EV"


# ----------------------------------------------------------------------------- 공용
def _ksel(cfg):
    with open(out(dict(cfg, run_tag="synthetic_rag"), "evidence_k_selection.json")) as f:
        return json.load(f)["k"]


def encode_prompt(tok, msgs):
    """vLLM 채점(final._score_items)과 같은 토큰열: chat template + DIAG_PREFIX 문자열을 tokenizer.encode 기본값으로.
    (vLLM TokenizerGroup.encode 가 tokenizer.encode(prompt) 를 그대로 부른다. lora_dev 에서 일치를 assert 한다.)"""
    return tok.encode(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + DIAG_PREFIX)


def label_token_ids(tok):
    """_score_items 가 쓰는 id 집합과 같은 정의. 숫자마다 id 가 하나여야 학습 타깃과 채점이 일치한다."""
    ids = {d: sorted({tok.convert_tokens_to_ids(d)} | set(tok.encode(d, add_special_tokens=False)[-1:])) for d in ("0", "1")}
    assert all(len(v) == 1 for v in ids.values()), f"라벨 토큰 id 가 하나가 아님: {ids}"
    return ids["0"][0], ids["1"][0]


def data_path(cfg):
    os.makedirs(out(cfg, "train_data"), exist_ok=True)
    return out(cfg, os.path.join("train_data", "train_tokens.npz"))


def adapter_dir(cfg, ep):
    return out(cfg, f"adapter_ep{ep}")


def _epochs_done(cfg):
    return [e for e in range(1, cfg["lora"]["epochs"] + 1) if os.path.exists(os.path.join(adapter_dir(cfg, e), "DONE"))]


def _load(pat):
    return pd.DataFrame([json.loads(l) for p in sorted(glob.glob(pat)) for l in open(p)])


class LoraExperiment(EvidenceRAGExperiment):
    """LORA_EV = SYNALL_EV 와 같은 프롬프트, key 에 adapter tag 를 섞는다 (동결 모델 결과와 섞이지 않게)."""

    def __init__(self, cfg, ksel=None, tag=None):
        super().__init__(cfg, ksel)
        self.tag = tag

    def item(self, qi, setting, sex=None, race=None, variant="actual"):
        if setting != SET:
            return super().item(qi, setting, sex=sex, race=race, variant=variant)
        assert self.tag, "adapter tag 필요"
        it = dict(super().item(qi, SRC, sex=sex, race=race, variant=variant))
        it["setting"] = SET
        it["key"] = hashlib.sha256(json.dumps([it["key"], self.cfg["run_tag"], self.tag]).encode()).hexdigest()[:20]
        return it


# ----------------------------------------------------------------------------- lora_data
def _neighbors(idx, k, q=None, exclude_self=True, chunk=2048):
    """corpus(합성) 안에서 각 행의 상위 k 이웃 (코사인, 동점은 case_id 순: CaseIndex.topk 와 같은 순서)."""
    Zn = idx.Zn
    Q = Zn if q is None else q
    res = np.zeros((len(Q), k), dtype=np.int64)
    sims = np.zeros((len(Q), k), dtype=np.float64)
    for a in range(0, len(Q), chunk):
        S = Q[a:a + chunk] @ Zn.T
        if exclude_self:
            S[np.arange(len(S)), np.arange(a, a + len(S))] = -np.inf     # leave-one-out
        part = np.argpartition(-S, k, axis=1)[:, :k]
        for i in range(len(S)):
            p = part[i]
            p = p[np.lexsort((idx._id_rank[p], -S[i, p]))]
            res[a + i], sims[a + i] = p, S[i, p]
    return res, sims


def _messages(summary, sex, race, nb, sims, idx, summ, k_show):
    refs = [{"case_id": str(idx.case_ids[i]), "source": "synthetic", "score": float(s), "outcome": int(idx.outcomes[i]),
             "summary": summ[i]} for i, s in zip(nb[:k_show], sims[:k_show])]
    n_pos = int(idx.outcomes[nb].sum())
    return build_messages(summary, demographics_block(sex, race), refs, True, evidence_block(len(nb), n_pos, "synthetic"),
                          ev_source="synthetic")


def stage_lora_data(cfg):
    from sklearn.metrics import roc_auc_score
    from transformers import AutoTokenizer
    L = cfg["lora"]
    ksel = _ksel(cfg)
    k = int(ksel[SRC])
    exp = EvidenceRAGExperiment(cfg, ksel)
    idx = exp.indices[SRC]
    z, meta, _ = D.load_cache(cfg)
    y = z["syn_labels"][:, D.LABEL_ORDER.index(cfg["task"])].astype(int)
    n = len(y)
    assert (idx.outcomes == y).all() and len(idx.Zn) == n == len(z["syn_values"])
    summ = F.summarize(z["syn_values"], cfg["variables"], cfg["window_hours"])

    nb, sims = _neighbors(idx, k)
    assert (nb != np.arange(n)[:, None]).all(), "근거 이웃에 자기 자신이 포함됨"
    # 형식 점검: 같은 생성 함수가 실제 평가 프롬프트(EvidenceRAGExperiment.item SYNALL_EV)를 그대로 재현하는지 (학습에는 쓰지 않음)
    for qi in range(5):
        zq = exp.q_z[qi:qi + 1]
        qn = zq / np.maximum(np.linalg.norm(zq, axis=1, keepdims=True), 1e-12)
        nb_q, s_q = _neighbors(idx, k, q=qn, exclude_self=False)
        g = exp.gold.iloc[qi]
        assert _messages(exp.q_summary[qi], g.sex, g.race, nb_q[0], s_q[0], idx, summ, cfg["k_show"]) == \
            exp.item(qi, SRC)["messages"], "학습 프롬프트 형식이 평가 프롬프트와 다름"

    rng = np.random.default_rng(L["demo_seed"])
    sexes, races = L["sexes"], cfg["race_groups"]
    sx, rc = rng.integers(0, len(sexes), n), rng.integers(0, len(races), n)       # 원본 subject 의 인구학 정보는 쓰지 않는다
    is_val = np.zeros(n, bool)
    is_val[np.random.default_rng(L["seed"]).permutation(n)[:int(round(L["val_frac"] * n))]] = True

    tok = AutoTokenizer.from_pretrained(cfg["model_id"])
    t0, t1 = label_token_ids(tok)
    ids = [encode_prompt(tok, _messages(summ[j], sexes[sx[j]], races[rc[j]], nb[j], sims[j], idx, summ, cfg["k_show"]))
           for j in range(n)]
    lens = np.array([len(x) for x in ids])
    assert lens.max() + 1 <= cfg["max_model_len"], "max_model_len 초과 예제 있음"
    # prefix 와 숫자를 따로 토큰화해 붙인 것이 한 번에 토큰화한 것과 같은 마지막 토큰인지 기록 (다르면 따로 붙이는 쪽이 채점과 일치)
    joint = tok.encode(tok.apply_chat_template([{"role": "user", "content": "x"}], tokenize=False, add_generation_prompt=True)
                       + DIAG_PREFIX + "1")[-1]
    np.savez_compressed(data_path(cfg), ids=np.concatenate(ids).astype(np.int32), offsets=np.r_[0, np.cumsum(lens)],
                        y=y, is_val=is_val, tok0=t0, tok1=t1, sex=sx, race=rc)
    ev = idx.outcomes[nb].mean(1)
    tr = ~is_val
    stats = {"model_id": cfg["model_id"], "n_examples": int(n), "n_train": int(tr.sum()), "n_val_synthetic": int(is_val.sum()),
             "positive_rate": float(y.mean()), "positive_rate_train": float(y[tr].mean()), "positive_rate_val": float(y[is_val].mean()),
             "prompt_tokens_mean": float(lens.mean()), "prompt_tokens_min": int(lens.min()), "prompt_tokens_max": int(lens.max()),
             "k_evidence": k, "k_show": cfg["k_show"], "self_excluded": True,
             "loo_knn_evidence_rate_auroc_on_synthetic": float(roc_auc_score(y, ev)),
             "neighbors_with_cosine_ge_0.9999": float((sims >= 0.9999).mean()),
             "label_token_ids": {"0": int(t0), "1": int(t1)}, "joint_tokenization_last_token_is_label": bool(joint == t1),
             "positive_rate_by_random_sex": {s: float(y[sx == i].mean()) for i, s in enumerate(sexes)},
             "positive_rate_by_random_race": {r: float(y[rc == i].mean()) for i, r in enumerate(races)},
             "real_rows_used_for_training": 0,
             "note": "질의·근거·라벨 모두 합성 사례. 실제 데이터는 검색 특징 표준화(실제 train 으로 fit, 이전 버전과 동일)에만 관여."}
    with open(out(cfg, "lora_data_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print(json.dumps(stats, indent=1))


# ----------------------------------------------------------------------------- vLLM (adapter)
def _llm(cfg):
    from vllm import LLM
    # prefix cache 는 끈다 (adapter 간 캐시 공유 가능성을 원천 차단)
    return LLM(model=cfg["model_id"], max_model_len=cfg["max_model_len"], seed=cfg["seed"],
               gpu_memory_utilization=cfg["gpu_memory_utilization"], tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
               enable_prefix_caching=False, disable_log_stats=True, enable_lora=True, max_lora_rank=cfg["lora"]["r"], max_loras=1)


def _req(cfg, ep):
    from vllm.lora.request import LoRARequest
    return LoRARequest(f"{cfg['run_tag']}_ep{ep}", ep, adapter_dir(cfg, ep))


def _sanity(cfg, llm, tok, ep, items):
    """(1) vLLM 이 문자열 프롬프트를 학습과 같은 토큰열로 만드는지, (2) 같은 토큰 입력에서 vLLM+adapter 의 P1 이
    학습 직후 HF 로 계산한 P1 과 같은지. 어긋나면 평가를 중단한다."""
    from vllm import SamplingParams
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    t0, t1 = label_token_ids(tok)
    part = items[:8]
    prompts = [tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True) + DIAG_PREFIX for it in part]
    outs = llm.generate(prompts, sp, use_tqdm=False, lora_request=_req(cfg, ep))
    for it, o in zip(part, outs):
        assert list(o.prompt_token_ids) == encode_prompt(tok, it["messages"]), "vLLM 토큰열이 학습 토큰화와 다름"
    ref = np.load(os.path.join(adapter_dir(cfg, ep), "hf_reference.npz"))
    z = np.load(data_path(cfg))
    assert int(z["tok0"]) == t0 and int(z["tok1"]) == t1
    seqs = [{"prompt_token_ids": z["ids"][z["offsets"][j]:z["offsets"][j + 1]].tolist()} for j in ref["index"]]
    outs = llm.generate(seqs, sp, use_tqdm=False, lora_request=_req(cfg, ep))
    p = []
    for o in outs:
        lp = o.outputs[0].logprobs[0]
        l0, l1 = (lp[t].logprob if t in lp else -np.inf for t in (t0, t1))
        m = max(l0, l1)
        p.append(np.exp(l1 - m) / (np.exp(l0 - m) + np.exp(l1 - m)) if np.isfinite(m) else np.nan)
    p = np.array(p)
    d = np.abs(p - ref["p1"])
    res = {"epoch": ep, "n": int(len(p)), "tokenization_match": True, "p1_mean_abs_diff_hf_vs_vllm": float(np.nanmean(d)),
           "p1_max_abs_diff_hf_vs_vllm": float(np.nanmax(d)), "p1_pearson": float(np.corrcoef(p, ref["p1"])[0, 1])}
    print("[lora sanity]", res)
    # 기준은 절대 차이 (상관계수는 P1 이 모두 0 근처면 불안정해서 기록만 한다)
    assert res["p1_mean_abs_diff_hf_vs_vllm"] < 0.02 and res["p1_max_abs_diff_hf_vs_vllm"] < 0.15, \
        "vLLM adapter 예측이 HF 와 다름 (adapter 적재 문제)"
    return res


def stage_lora_dev(cfg):
    from .final import _score_items
    eps = _epochs_done(cfg)
    assert eps, "완료된 adapter 가 없음"
    ksel = _ksel(cfg)
    dcfg = dict(cfg, query_split="dev", test_n=None)
    llm = _llm(cfg)
    tok = llm.get_tokenizer()
    san = []
    for ep in eps:
        dev = LoraExperiment(dcfg, ksel, tag=f"ep{ep}")
        items = [dev.item(i, SET) for i in range(len(dev.qids))]      # dev: 본 예측(actual)만, 실제 인구학 정보
        san.append(_sanity(cfg, llm, tok, ep, items))
        _score_items(llm, tok, items, out(cfg, f"prob_dev.ep{ep}.jsonl"), lora_request=_req(cfg, ep))
    with open(out(cfg, "lora_sanity.json"), "w") as f:
        json.dump(san, f, indent=1)


def _train_summary(cfg):
    p = out(cfg, "train_summary.json")
    return json.load(open(p)) if os.path.exists(p) else {}


def stage_lora_select(cfg):
    from sklearn.metrics import roc_auc_score
    from . import final as FN
    names = cfg["method_names"]
    ksel = _ksel(cfg)
    dev = EvidenceRAGExperiment(dict(cfg, query_split="dev", test_n=None), ksel)
    y = dev.gold.y.to_numpy()
    P5 = _load(out(dict(cfg, run_tag="synthetic_rag"), "prob_dev.shard*.jsonl")).dropna(subset=["p1"])
    ref = {}
    for s in ("ZS", SRC):
        p = P5[P5.setting == s].drop_duplicates("query_id").set_index("query_id").p1.reindex(dev.qids)
        assert p.notna().all(), f"동결 합성 RAG dev 확률 미완료: {s}"
        ref[s] = p.to_numpy()
    k = int(ksel[SRC])
    knn = np.array([sum(h.outcome for h in dev.hits(i, SRC, k)) / k for i in range(len(dev.qids))])
    ts = _train_summary(cfg).get("epochs", {})
    tab = [{"method": names[s], "dev_auroc": roc_auc_score(y, ref[s])} for s in ("ZS", SRC)]
    tab.append({"method": f"kNN evidence rate (k={k}, no LLM)", "dev_auroc": roc_auc_score(y, knn)})
    au, pe = {}, {}
    for ep in _epochs_done(cfg):
        R = _load(out(cfg, f"prob_dev.ep{ep}.jsonl")).drop_duplicates("query_id").set_index("query_id").reindex(dev.qids)
        if R.p1.isna().any():
            print(f"[lora_select] epoch {ep}: dev 확률 미완료 ({int(R.p1.isna().sum())}건 없음)")
            continue
        pe[ep] = R.p1.to_numpy(float)
        au[ep] = float(roc_auc_score(y, pe[ep]))
        t, ba = FN.choose_threshold(y, pe[ep])
        e = ts.get(str(ep), {})
        tab.append({"method": f"{names[SET]} — epoch {ep}", "dev_auroc": au[ep], "dev_BA@BAthr": ba,
                    "mean_prob_mass_on_0_1": float(R.mass01.mean()) if "mass01" in R else np.nan,
                    "synthetic_val_loss": e.get("val_loss"), "synthetic_val_auroc": e.get("val_auroc"), "train_loss": e.get("train_loss")})
    assert au, "채점된 epoch 가 없음"
    chosen = min(au, key=lambda e: (-au[e], e))                      # dev AUROC 최대, 동점이면 앞 epoch
    base = float(roc_auc_score(y, ref[SRC]))
    go = au[chosen] > base
    rng = np.random.default_rng(cfg["seed"])
    bs = []
    for _ in range(cfg["bootstrap"]):
        ix = rng.integers(0, len(y), len(y))
        bs.append(roc_auc_score(y[ix], pe[chosen][ix]) - roc_auc_score(y[ix], ref[SRC][ix]))
    lo, hi = np.percentile(bs, [2.5, 97.5])
    with open(out(cfg, "lora_decision.json"), "w") as f:
        json.dump({"chosen_epoch": int(chosen), "dev_auroc": {str(e): a for e, a in au.items()}, "frozen_rag_dev_auroc": base,
                   "go_test": bool(go), "rule": cfg["lora"]["select_rule"]}, f, indent=1)
    pd.DataFrame(tab).to_csv(out(cfg, "lora_dev_epochs.csv"), index=False)
    L = [f"# lora_rag dev 선택 — {cfg['model_id']}", "",
         "- dev 2,394명만 사용 (test 미사용). dev 는 학습에 쓰지 않았고 epoch·threshold 선택에만 쓴다.",
         f"- 사전 규칙: {cfg['lora']['select_rule']}", "", "## Table D1. dev 성능", ""]
    L += FN._table(tab, ["method", "dev_auroc", "dev_BA@BAthr", "mean_prob_mass_on_0_1", "synthetic_val_loss", "synthetic_val_auroc", "train_loss"])
    L += ["", f"dev AUROC 차이 (선택 epoch − 같은 모델 동결 합성 RAG): {au[chosen] - base:+.3f} "
              f"(paired bootstrap {cfg['bootstrap']}회 95% CI {lo:+.3f} ~ {hi:+.3f})", "",
          f"**선택: epoch {chosen} (dev AUROC {au[chosen]:.3f}) vs 동결 합성 RAG {base:.3f} → {'test 진행' if go else 'test 진행하지 않음 (효과 없음으로 보고)'}**"]
    with open(out(cfg, "REPORT_lora_dev.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


def _decision(cfg):
    with open(out(cfg, "lora_decision.json")) as f:
        return json.load(f)


def _f1_threshold(y, p):
    """보조 threshold: dev F1 최대 (가장 작은 threshold 우선)."""
    from . import metrics as M
    best = None
    for t in np.unique(p):
        f = M.perf(y, (p >= t).astype(int))["f1"]
        if best is None or f > best[1] + 1e-12:
            best = (float(t), f)
    return best


def stage_lora_test(cfg, shard, nshard):
    from .final import _score_items, build_items
    d = _decision(cfg)
    assert d["go_test"], "사전 규칙 미통과: test 실행 금지"
    ep = d["chosen_epoch"]
    test = LoraExperiment(cfg, _ksel(cfg), tag=f"ep{ep}")
    _, items = build_items(test, dict(cfg, settings=[SET]), shard, nshard)   # 본 예측 + 성별 2 + 인종 4 표기 변경
    llm = _llm(cfg)
    _score_items(llm, llm.get_tokenizer(), items, out(cfg, f"prob_test.shard{shard}of{nshard}.jsonl"), lora_request=_req(cfg, ep))


def stage_lora_report(cfg):
    from sklearn.metrics import roc_auc_score
    from . import final as FN
    from . import metrics as M
    d = _decision(cfg)
    assert d["go_test"]
    ep = d["chosen_epoch"]
    names = cfg["method_names"]
    cfg = dict(cfg, settings=["ZS", SET])
    FN._configure(cfg)
    ksel = _ksel(cfg)
    dev = LoraExperiment(dict(cfg, query_split="dev", test_n=None), ksel, tag=f"ep{ep}")
    test = LoraExperiment(cfg, ksel, tag=f"ep{ep}")
    c5 = dict(cfg, run_tag="synthetic_rag")
    arms = ["ZS", SRC, SET]
    pdv = pd.concat([_load(out(c5, "prob_dev.shard*.jsonl")), _load(out(cfg, f"prob_dev.ep{ep}.jsonl"))])
    ydev = dev.gold.set_index("query_id")
    thr, thr_f1, notes = {}, {}, []
    for s in arms:
        g = pdv[pdv.setting == s].dropna(subset=["p1"]).drop_duplicates("query_id")
        yy, pp = ydev.loc[g.query_id, "y"].to_numpy(), g.p1.to_numpy()
        thr[s], ba = FN.choose_threshold(yy, pp)
        thr_f1[s], f1 = _f1_threshold(yy, pp)
        notes.append(f"{names[s]}: dev threshold BA 최대 {thr[s]:.3g} (dev BA {ba:.3f}), F1 최대 {thr_f1[s]:.3g} (dev F1 {f1:.3f})")
    with open(out(cfg, "thresholds_from_dev.json"), "w") as f:
        json.dump({"ba_max": thr, "f1_max": thr_f1, "epoch": ep}, f, indent=1)
    T = pd.concat([_load(out(c5, "prob_test.shard*.jsonl")), _load(out(cfg, "prob_test.shard*.jsonl"))]).dropna(subset=["p1"])
    P = T.drop_duplicates("key").set_index("key").p1
    mass = T[T.setting == SET].mass01.mean() if "mass01" in T else float("nan")

    def rows_for(th):
        allit, _ = FN.build_items(test, cfg)
        rows, miss = [], 0
        for it in allit:
            if it["key"] not in P.index:
                miss += 1
                continue
            p1 = float(P[it["key"]])
            pred = int(p1 >= th[it["setting"]])
            rows.append({"query_id": it["query_id"], "setting": it["setting"], "variant": it["variant"], "key": it["key"],
                         "valid": True, "prediction": pred, "p1": p1, "citation_error": False, "cited_case_ids": [],
                         "ref_ids": it["ref_ids"], "ref_outcomes": it["ref_outcomes"], "ref_scores": it["ref_scores"],
                         "prompt_tokens": np.nan, "latency_s": np.nan,
                         "raw": json.dumps({"p_death": round(p1, 6), "threshold_from_dev": round(th[it["setting"]], 6),
                                            "prediction": pred})})
        return pd.DataFrame(rows), miss, len(allit)
    st = json.load(open(out(cfg, "lora_data_stats.json")))
    lc = cfg["lora"]
    df, miss, tot = rows_for(thr)
    assert miss == 0, f"test 확률 미완료 {miss}/{tot}"
    notes = [f"lora_rag = 동결 합성 RAG 프롬프트 그대로 + LoRA 미세조정 (r={lc['r']}, alpha={lc['alpha']}, lr={lc['lr']}, {lc['epochs']} epoch 중 "
             f"dev AUROC 로 epoch {ep} 선택). **Ours 는 미세조정한 LLM, Baseline 은 동결 LLM 이다.** 동결 LLM 결과와 구분해 읽는다.",
             f"학습 데이터 = 합성 {st['n_train']:,}건 (합성 검증 {st['n_val_synthetic']:,}건 별도, 양성 비율 {st['positive_rate']:.3f}, "
             f"프롬프트 평균 {st['prompt_tokens_mean']:.0f} 토큰). 실제 환자 기록은 학습에 0건. 근거는 자기 자신을 뺀 합성 kNN k={st['k_evidence']}.",
             "학습 예제의 성별·인종은 무작위 배정 (fairness-aware fine-tuning). 클래스 가중치 없음. 손실은 라벨 토큰 1개에만.",
             "주 threshold = dev BA 최대, 보조 = dev F1 최대 (f1thr/). 둘 다 test 전 고정. test 는 선택된 epoch 로 1회 평가.",
             f"미세조정 후 0/1 토큰 확률 질량 평균 {mass:.4f} (test LORA_EV 전 항목).",
             "Baseline / 동결 합성 RAG 의 test 확률은 synthetic_rag 결과 재사용."] + notes
    rs = _train_summary(cfg).get("resumed_after_epochs")
    if rs:
        notes.append(f"학습은 epoch {sorted(set(rs))} 뒤에서 한 번 이어서 실행했다 (저장된 adapter 에서 재개, optimizer 상태는 새로 시작, 학습률 일정은 유지).")
    extra = {"thresholds": thr, "notes": notes, "corpus_size": 19155}
    FN.stage_final_report(cfg, exp=test, df=df, missing=miss, total=tot, extra=extra)
    os.makedirs(out(cfg, "f1thr"), exist_ok=True)
    df2, miss2, tot2 = rows_for(thr_f1)
    FN.stage_final_report(dict(cfg, run_tag=cfg["run_tag"] + "/f1thr"), exp=test, df=df2, missing=miss2, total=tot2,
                          extra={"thresholds": thr_f1, "corpus_size": 19155,
                                 "notes": ["보조 판정: threshold = dev F1 최대 (test 전 고정). 주 결과는 상위 폴더 REPORT_final.md."]})

    act = {s: np.array([P.get(test.item(i, s)["key"], np.nan) for i in range(len(test.qids))]) for s in arms}
    assert not any(np.isnan(v).any() for v in act.values())
    y = test.gold.y.to_numpy()
    tab = []
    for s in arms:
        for rule, th in (("BA-max", thr), ("F1-max", thr_f1)):
            pv = M.perf(y, (act[s] >= th[s]).astype(int))
            tab.append({"method": names[s], "threshold_rule": rule, "auroc": roc_auc_score(y, act[s]), "accuracy": pv["accuracy"],
                        "f1": pv["f1"], "balanced_acc": pv["balanced_acc"], "sensitivity": pv["sensitivity"],
                        "specificity": pv["specificity"]})
    rng = np.random.default_rng(cfg["seed"])
    boots = [rng.integers(0, len(y), len(y)) for _ in range(cfg["bootstrap"])]
    full = np.arange(len(y))
    comp = []
    for b in (SRC, "ZS"):
        for rule, th in (("BA-max", thr), ("F1-max", thr_f1)):
            for metric in ("auroc", "accuracy", "f1", "balanced_acc"):
                if metric == "auroc" and rule == "F1-max":
                    continue

                def val(s, ix):
                    if metric == "auroc":
                        return roc_auc_score(y[ix], act[s][ix])
                    return M.perf(y[ix], (act[s][ix] >= th[s]).astype(int))[metric]
                bs = [val(SET, ix) - val(b, ix) for ix in boots]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                comp.append({"comparison": f"{names[SET]} − {names[b]}", "threshold_rule": "-" if metric == "auroc" else rule,
                             "metric": metric, "ours": val(SET, full), "other": val(b, full), "diff": val(SET, full) - val(b, full),
                             "ci_low": lo, "ci_high": hi,
                             "conclusion": "improved" if lo > 0 else "worse" if hi < 0 else "not significant"})
    pd.DataFrame(tab).to_csv(out(cfg, "lora_test_methods.csv"), index=False)
    pd.DataFrame(comp).to_csv(out(cfg, "lora_test_comparison.csv"), index=False)
    with open(out(cfg, "REPORT_lora_dev.md")) as f:
        devrep = f.read().split("\n", 1)[1]
    L = ["", "## Table R1. 버전 비교 (test 본 예측, 두 threshold 규칙)", ""]
    L += FN._table(tab, ["method", "threshold_rule", "auroc", "accuracy", "f1", "balanced_acc", "sensitivity", "specificity"])
    L += ["", f"## Table R2. Ours 대비 차이 (paired bootstrap {cfg['bootstrap']}회, 95% CI)", ""]
    L += FN._table(comp, ["comparison", "threshold_rule", "metric", "ours", "other", "diff", "ci_low", "ci_high", "conclusion"])
    L += ["", "보조(F1-max) 규칙의 공정성/표기 변경 표: f1thr/REPORT_final.md", "", "## 누수 점검", "",
          "- 학습 질의의 근거 이웃에서 자기 자신을 제외했다 (assert 통과).",
          f"- 학습에 쓴 실제 환자 행: {st['real_rows_used_for_training']}건. 질의·근거·라벨이 모두 합성 사례다. "
          "실제 데이터는 검색 특징 표준화(실제 train 으로 fit, 이전 버전과 동일)에만 관여한다.",
          f"- 무작위 배정한 인구학 정보별 학습 양성 비율: 성별 {st['positive_rate_by_random_sex']}, 인종 {st['positive_rate_by_random_race']}.",
          "- vLLM 채점 토큰열이 학습 토큰화와 같고, vLLM adapter 예측이 학습 직후 HF 예측과 일치함을 확인했다 (lora_sanity.json).", "",
          "## 한계", "",
          "- 합성 → 실제 일반화: 라벨은 CodeAR 생성 조건 라벨이다. 합성 전용 GBM 의 test AUROC(0.813)가 기대 상한의 참고치다 (실제 train 전체 GBM 0.862).",
          "- CodeAR 생성기는 MIMIC train 전체로 학습되었다. 다른 병원 검증이 아니다.",
          "- 인구학 정보를 무작위로 넣어 학습했으므로 표기 변경에 따른 예측 변화는 줄어드는 것이 기대된다 (Table 3). "
          "실제 집단 간 격차(Table 2)가 줄어드는지는 별개이며 그대로 보고한다.",
          "- 학습 예제의 인종은 4개 집단만 무작위로 넣었다. 실제 평가 환자에는 Other/Unknown 표기도 있다.",
          "- '학습 없는 LLM' 에서 '합성 데이터로 미세조정한 LLM' 으로 방법의 성격이 바뀌었다. seed 1개, 설정 1개 결과다.", "",
          "## dev 선택 (test 진행 결정 근거)", devrep]
    with open(out(cfg, "REPORT_final.md")) as f:
        txt = f.read()
    txt = txt.replace("- Frozen LLM. 예측", "- Ours = 합성 데이터로 LoRA 미세조정한 LLM, Baseline = 동결 LLM. 예측")
    with open(out(cfg, "REPORT_final.md"), "w") as f:
        f.write(txt + "\n".join(L) + "\n")
    print("\n".join(L))
