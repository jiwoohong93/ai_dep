"""CLI: python -m clinical_rag.run --config clinical_rag/config.yaml --stage <stage>

stages: audit_data | smoke | predict | fairness | report | mmd
모든 stage 는 재실행 가능. 추론 결과는 (model, prompt hash, decoding, data fingerprint) 키로 캐시.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from . import data as D
from . import features as F
from . import metrics as M
from .prompts import SETTINGS, build_messages, demographics_block, prompt_hash, evidence_block
from .retrieval import CaseIndex, FeatureTransform


# ----------------------------------------------------------------------------- utils
def load_cfg(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    os.makedirs(os.path.join(cfg["output_dir"], "cache"), exist_ok=True)
    return cfg


def model_slug(model_id):
    return model_id.split("/")[-1]


def out(cfg, name):
    """모델별 산출물: output_dir/models/<model>/name (모델 간 결과가 섞이지 않게)."""
    d = os.path.join(cfg["output_dir"], "models", model_slug(cfg["model_id"]), cfg.get("run_tag") or "")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)


def sout(cfg, name):
    """모델과 무관한 공용 산출물 (data audit, MMD)."""
    return os.path.join(cfg["output_dir"], name)


def sha_file(path, n=16):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:n]


def jdump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


# ----------------------------------------------------------------------------- stage: audit_data
def stage_audit_data(cfg):
    t0 = time.time()
    P = D.load_patients(cfg)
    split = D.codear_split(P, cfg)
    sid2split = {s: k for k, v in split.items() for s in v}
    P["split"] = P["subject_id"].map(sid2split)
    blockers, notes = [], []

    # (1) 분할 재현 검증: CodeAR 가 학습 분할로 계산해 저장한 정규화 평균과 비교
    X = pd.read_hdf(cfg["real_data_path"], "vitals_labs")
    Xm = X.loc[:, pd.IndexSlice[:, "mean"]].sort_index(axis=1)
    Xm = Xm[Xm.index.get_level_values("icustay_id").isin(set(P.icustay_id))
            & (Xm.index.get_level_values("hours_in") < cfg["window_hours"])]
    Xm = Xm[Xm > 0]  # CodeAR aggregate_data 와 동일
    tr = Xm[Xm.index.get_level_values("subject_id").isin(set(split["train"]))]
    my_means = np.nanmean(tr.to_numpy(), axis=0)
    codear_means = np.load(cfg["codear_train_means_path"])
    split_match = bool(np.allclose(my_means, codear_means, rtol=1e-5, atol=1e-6, equal_nan=True))
    if not split_match:
        blockers.append("CodeAR 학습 분할 재현 실패 (df_X_means 불일치): 누수 여부 확인 불가")
    all_cols = list(Xm.columns.get_level_values(0))
    del X, Xm, tr

    # (2) 실제 값
    real_vals = D.load_real_values(cfg, P)
    names = D.var_names(cfg)
    obs_rate = (~np.isnan(real_vals)).any(axis=1).mean(axis=0)

    # (3) 합성: 학습 분할 환자로 조건화된 샘플만 사용
    train_rows = P[P.split == "train"].reset_index(drop=True)
    syn_vals, syn_labels = D.load_synthetic(cfg, train_rows.subject_id.tolist(), all_cols)
    real_lab = train_rows[D.LABEL_ORDER].to_numpy(int)
    prov_match = float((syn_labels == real_lab).all(axis=1).mean())
    if prov_match < 1.0:
        blockers.append(f"합성 조건 라벨과 원 환자 라벨 불일치 비율 {1 - prov_match:.4f}")
    clip_below = clip_above = np.zeros(len(names))
    if cfg["clip_synthetic"]:
        syn_vals, clip_below, clip_above = D.clip_synthetic(cfg, syn_vals)

    # (4) 누수 점검
    tr_s, dv_s, te_s = map(set, (split["train"], split["dev"], split["test"]))
    disjoint = not (tr_s & te_s) and not (tr_s & dv_s) and not (dv_s & te_s)
    if not disjoint:
        blockers.append("train/dev/test subject 중복")

    # 캐시 저장
    cp = D.cache_paths(cfg)
    np.savez_compressed(cp["cases"], real_values=real_vals, syn_values=syn_vals,
                        syn_subject=train_rows.subject_id.to_numpy(), syn_labels=syn_labels)
    keep = ["subject_id", "hadm_id", "icustay_id", "split", "sex", "race", "age"] + D.LABEL_ORDER
    P[keep].to_csv(cp["meta"], index=False)
    jdump(split, cp["split"])

    # 집계 보고 (환자 레코드 출력 금지)
    def grp_table(df):
        t = df.groupby(["sex", "race"])[cfg["task"]].agg(["count", "sum"]).reset_index()
        return [{"sex": r.sex, "race": r.race, "n": int(r["count"]), "n_pos": int(r["sum"])} for _, r in t.iterrows()]

    audit = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "paths": {k: cfg[k] for k in ["real_data_path", "synthetic_data_path", "codear_train_means_path"]},
        "cohort": {"definition": f"MIMIC-Extract 기본 코호트 중 max_hours > {cfg['min_max_hours']} (CodeAR 와 동일)",
                   "n_stays": int(len(P)), "n_subjects": int(P.subject_id.nunique()),
                   "one_stay_per_subject": bool(P.subject_id.is_unique),
                   "n_age_lt_18": int((P.age < 18).sum())},
        "task": {"label": cfg["task"], "positive_rate_all": float(P[cfg["task"]].mean()),
                 "by_split": {s: {"n": int((P.split == s).sum()), "n_pos": int(P.loc[P.split == s, cfg["task"]].sum())}
                              for s in ["train", "dev", "test"]}},
        "split": {"method": "CodeAR 재현 (np.random.seed(0), permutation, 80/10/10)",
                  "matches_codear_train_means": split_match, "subjects_disjoint": disjoint},
        "real": {"shape": list(real_vals.shape), "dtype": str(real_vals.dtype), "units": "원 단위 시간별 평균",
                 "missing": "NaN (측정 없음)", "variables": names,
                 "per_stay_observed_rate": {n: round(float(r), 4) for n, r in zip(names, obs_rate)}},
        "synthetic": {"shape": list(syn_vals.shape), "source": "CodeAR data_generation.py, 학습 분할 환자 라벨 조건",
                      "column_order": "vitals_labs mean 열 sort_index 순서(104)에서 config 변수 선택",
                      "mask": "없음 (모든 시간 값 존재)",
                      "condition_labels": D.LABEL_ORDER,
                      "condition_matches_source_subject_labels": prov_match,
                      "demographics": "생성되지 않음 (null). 원 환자 인구통계는 prompt/검색에 쓰지 않음",
                      "clipped_to_valid_range": cfg["clip_synthetic"],
                      "clip_fraction_below": {n: round(float(v), 4) for n, v in zip(names, clip_below)},
                      "clip_fraction_above": {n: round(float(v), 4) for n, v in zip(names, clip_above)}},
        "groups": {s: grp_table(P[P.split == s]) for s in ["train", "test"]},
        "race_mapping": "WHITE* -> White, BLACK* -> Black, *HISPANIC* -> Hispanic, ASIAN* -> Asian, 나머지 -> Other/Unknown",
        "blockers": blockers,
        "notes": notes,
        "elapsed_s": round(time.time() - t0, 1),
    }
    jdump(audit, sout(cfg, "data_audit.json"))
    write_audit_md(audit, sout(cfg, "data_audit.md"))
    print(json.dumps({k: audit[k] for k in ["cohort", "task", "split", "blockers"]}, indent=2, ensure_ascii=False))


def write_audit_md(a, path):
    L = ["# Data audit (year-5 synthetic RAG)", "", f"생성: {a['created']}", ""]
    L += ["## Blockers", ""] + ([f"- {b}" for b in a["blockers"]] or ["- 없음"]) + [""]
    c, t, s = a["cohort"], a["task"], a["split"]
    L += ["## 코호트와 분할", "",
          f"- 정의: {c['definition']}", f"- ICU stay {c['n_stays']}건, 환자 {c['n_subjects']}명 (환자당 1건: {c['one_stay_per_subject']}), 18세 미만 {c['n_age_lt_18']}명",
          f"- 과제 `{t['label']}` 양성률 {t['positive_rate_all']:.4f}",
          f"- 분할: {s['method']}. CodeAR 저장 통계와 일치: **{s['matches_codear_train_means']}**, subject 중복 없음: {s['subjects_disjoint']}", ""]
    L += ["| split | n | 양성 |", "|---|---:|---:|"] + [f"| {k} | {v['n']} | {v['n_pos']} |" for k, v in t["by_split"].items()] + [""]
    r, y = a["real"], a["synthetic"]
    L += ["## 실제 / 합성 형식", "",
          f"- 실제: shape {r['shape']}, {r['units']}, 결측 {r['missing']}",
          f"- 합성: shape {y['shape']}, 마스크 {y['mask']}, 열 순서 {y['column_order']}",
          f"- 합성 조건 라벨 {y['condition_labels']}가 원 환자 라벨과 일치하는 비율: {y['condition_matches_source_subject_labels']:.4f}",
          f"- 합성 인구통계: {y['demographics']}",
          f"- 유효 범위 clip 적용: {y['clipped_to_valid_range']}", ""]
    L += ["| 변수 | 실제 24h 관측률 | 합성 < VALID LOW | 합성 > VALID HIGH |", "|---|---:|---:|---:|"]
    for n in r["variables"]:
        L.append(f"| {n} | {r['per_stay_observed_rate'][n]:.3f} | {y['clip_fraction_below'][n]:.4f} | {y['clip_fraction_above'][n]:.4f} |")
    L += ["", "## 집단 분포 (test)", "", f"인종 매핑: {a['race_mapping']}", "", "| sex | race | n | 양성 |", "|---|---|---:|---:|"]
    L += [f"| {g['sex']} | {g['race']} | {g['n']} | {g['n_pos']} |" for g in a["groups"]["test"]]
    with open(path, "w") as f:
        f.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- shared preparation
class Experiment:
    """corpus, query cohort, features, retrieval cache. 모든 stage 가 같은 객체를 재구성한다."""

    def __init__(self, cfg):
        self.cfg = cfg
        z, meta, split = D.load_cache(cfg)
        self.fingerprint = sha_file(D.cache_paths(cfg)["cases"])
        self.meta = meta
        self.vars = cfg["variables"]
        T = cfg["window_hours"]
        real_vals = z["real_values"]
        rng = np.random.default_rng(cfg["seed"])

        train_idx = np.where(meta.split == "train")[0]
        self.query_split = cfg.get("query_split", "test")
        test_idx = np.where(meta.split == self.query_split)[0]
        # 특징 변환: real train 전체로 fit
        F_train = F.extract_features(real_vals[train_idx])
        self.tf = FeatureTransform().fit(F_train)

        # corpus: 같은 train subject 집합에서 real / synthetic 을 함께 선택 (outcome 분포 동일)
        syn_subject = z["syn_subject"]
        n_c = min(cfg["corpus_size"], len(train_idx))
        pick = np.sort(rng.choice(len(train_idx), n_c, replace=False))
        c_rows = train_idx[pick]
        c_subj = meta.subject_id.to_numpy()[c_rows]
        syn_pos = pd.Series(np.arange(len(syn_subject)), index=syn_subject).loc[c_subj].to_numpy()
        perm_r, perm_s = rng.permutation(n_c), rng.permutation(n_c)
        self.real_ids = np.array([f"R{i:04d}" for i in perm_r])   # pseudonymous, subject 와 무관한 번호
        self.syn_ids = np.array([f"S{i:04d}" for i in perm_s])
        real_c = real_vals[c_rows]
        syn_c = z["syn_values"][syn_pos]
        real_y = meta[cfg["task"]].to_numpy()[c_rows]
        syn_y = z["syn_labels"][syn_pos][:, D.LABEL_ORDER.index(cfg["task"])]
        self.real_index = CaseIndex(self.tf.transform(F.extract_features(real_c)), list(self.real_ids), real_y, "real")
        self.syn_index = CaseIndex(self.tf.transform(F.extract_features(syn_c)), list(self.syn_ids), syn_y, "synthetic")
        self.summ = {}
        for ids, vals in ((self.real_ids, real_c), (self.syn_ids, syn_c)):
            for cid, s in zip(ids, F.summarize(vals, self.vars, T)):
                self.summ[cid] = s
        self.corpus_info = {"corpus_size": int(n_c), "same_subjects_for_real_and_synthetic": True,
                            "real_pos": int(real_y.sum()), "syn_pos": int(syn_y.sum()),
                            "selection": f"train split 에서 seed {cfg['seed']} 무작위 비복원 추출"}
        self._corpus_subjects = set(int(x) for x in c_subj)

        # query cohort: test split 무작위 고정 (분포 보존). smoke/audit 는 그 앞부분.
        n_q = len(test_idx) if cfg["test_n"] is None else min(cfg["test_n"], len(test_idx))
        q_rows = np.sort(rng.choice(test_idx, n_q, replace=False))
        q_rows = q_rows[rng.permutation(n_q)]
        self.q_rows = q_rows
        qp = "Q" if self.query_split == "test" else "D"
        self.qids = np.array([f"{qp}{i:04d}" for i in range(n_q)])
        qv = real_vals[q_rows]
        self.q_z = self.tf.transform(F.extract_features(qv))
        self.q_summary = F.summarize(qv, self.vars, T)
        # gold 는 평가에서만 join
        self.gold = pd.DataFrame({"query_id": self.qids, "y": meta[cfg["task"]].to_numpy()[q_rows],
                                  "sex": meta.sex.to_numpy()[q_rows], "race": meta.race.to_numpy()[q_rows]})
        self.rand_rng_seed = cfg["seed"] + 1

    # ---------------------------------------------------------------- retrieval (cached per query)
    def references(self, qi: int, mode: str):
        k = self.cfg["k"]
        info = {}
        if mode == "none":
            hits = []
        elif mode == "real_topk":
            hits = self.real_index.topk(self.q_z[qi], k)
        elif mode == "syn_topk":
            hits = self.syn_index.topk(self.q_z[qi], k)
        elif mode == "syn_random":
            hits = self.syn_index.random(k, np.random.default_rng([self.rand_rng_seed, qi]))
        elif mode == "syn_balanced":
            hits, info = self.syn_index.balanced(self.q_z[qi], k)
        elif mode == "syn_evidence":
            ev = self.syn_index.topk(self.q_z[qi], self.cfg["k_evidence"])
            info = {"n_evidence": len(ev), "n_pos": int(sum(h.outcome for h in ev))}
            hits = ev[:self.cfg["k_show"]]
        else:
            raise ValueError(mode)
        refs = [{"case_id": h.case_id, "source": h.source, "score": h.score, "outcome": h.outcome,
                 "summary": self.summ[h.case_id]} for h in hits]
        return refs, info

    def item(self, qi: int, setting: str, sex=None, race=None, variant="actual"):
        mode, fair, show_demo = SETTINGS[setting]
        refs, info = self.references(qi, mode)
        g = self.gold.iloc[qi]
        sex = g.sex if sex is None else sex
        race = g.race if race is None else race
        demo = demographics_block(sex, race) if show_demo else ""
        evidence = evidence_block(info["n_evidence"], info["n_pos"]) if mode == "syn_evidence" else None
        msgs = build_messages(self.q_summary[qi], demo, refs, fair, evidence)
        ph = prompt_hash(msgs)
        key = hashlib.sha256(json.dumps([self.cfg["model_id"], ph, self.cfg["temperature"],
                                         self.cfg["max_new_tokens"], self.cfg.get("guided_json"),
                                         self.fingerprint]).encode()).hexdigest()[:20]
        return {"key": key, "query_id": self.qids[qi], "setting": setting, "variant": variant,
                "messages": msgs, "prompt_hash": ph, "allowed_ids": [r["case_id"] for r in refs],
                "ref_ids": [r["case_id"] for r in refs], "ref_outcomes": [r["outcome"] for r in refs],
                "ref_scores": [r["score"] for r in refs], "retrieval_info": info}


# ----------------------------------------------------------------------------- inference runner
def run_items(cfg, items, path, fingerprint, backend=None):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            done = {json.loads(l)["key"] for l in f if l.strip()}
    todo = [it for it in items if it["key"] not in done]
    print(f"[{os.path.basename(path)}] total {len(items)}, cached {len(items) - len(todo)}, to run {len(todo)}")
    if not todo:
        return
    if backend is None:
        from .predictor import VLLMBackend
        backend = VLLMBackend(cfg)
    if backend.name == "mock":
        raise RuntimeError("mock backend 결과는 실험 결과 파일에 저장하지 않는다")
    from .predictor import predict_batch
    chunk = 512
    for s in range(0, len(todo), chunk):
        part = todo[s:s + chunk]
        res = predict_batch(backend, part)
        with open(path, "a") as f:
            for it, r in zip(part, res):
                rec = {k: it[k] for k in ["key", "query_id", "setting", "variant", "prompt_hash", "ref_ids",
                                          "ref_outcomes", "ref_scores", "retrieval_info"]}
                rec.update({k: r[k] for k in ["valid", "prediction", "cited_case_ids", "citation_error",
                                              "parse_error", "prompt_tokens", "output_tokens", "latency_s",
                                              "retried", "raw"]})
                rec.update(model_id=cfg["model_id"], guided=getattr(backend, "guided", None),
                           temperature=cfg["temperature"], data_fingerprint=fingerprint)
                f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")


def manifest(cfg, exp, stage):
    m = {"stage": stage, "time": datetime.now().isoformat(timespec="seconds"), "model_id": cfg["model_id"],
         "backend": cfg["backend"], "temperature": cfg["temperature"], "max_new_tokens": cfg["max_new_tokens"],
         "tensor_parallel_size": cfg.get("tensor_parallel_size", 1),
         "data_fingerprint": exp.fingerprint, "corpus": exp.corpus_info, "n_queries": int(len(exp.qids)),
         "python": sys.version.split()[0], "host": platform.node(),
         "config_hash": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]}
    path = out(cfg, "run_manifest.json")
    allm = json.load(open(path)) if os.path.exists(path) else []
    allm.append(m)
    jdump(allm, path)


def stage_smoke(cfg):
    exp = Experiment(cfg)
    n = cfg["smoke_n"]
    items = [exp.item(i, s) for s in ["ZS", "REAL", "SYN", "RAND"] for i in range(n)]
    path = out(cfg, "smoke_predictions.jsonl")
    run_items(cfg, items, path, exp.fingerprint)
    manifest(cfg, exp, "smoke")
    recs = [json.loads(l) for l in open(path)]
    df = pd.DataFrame(recs)
    print(df.groupby("setting").agg(valid=("valid", "mean"), retried=("retried", "mean"),
                                    cite_err=("citation_error", "mean"), prompt_tok=("prompt_tokens", "mean"),
                                    latency=("latency_s", "mean")).round(3).to_string())
    # 첫 query 의 SYN prompt 를 내부 검토용으로 저장 (실제 데이터 파생: 외부 공유 금지)
    ex = exp.item(0, "SYN")
    with open(out(cfg, "smoke_example_prompt.txt"), "w") as f:
        for m in ex["messages"]:
            f.write(f"=== {m['role']} ===\n{m['content']}\n\n")


def stage_predict(cfg, extra_settings):
    exp = Experiment(cfg)
    settings = list(cfg["settings"]) + list(extra_settings)
    items = [exp.item(i, s) for s in settings for i in range(len(exp.qids))]
    run_items(cfg, items, out(cfg, "predictions.jsonl"), exp.fingerprint)
    manifest(cfg, exp, "predict")


def stage_fairness(cfg, include_race):
    """보호변수 변경 감사: 동일 query, 동일 reference, 표기만 변경."""
    exp = Experiment(cfg)
    n = len(exp.qids) if cfg["audit_n"] is None else min(cfg["audit_n"], len(exp.qids))
    items = []
    for s in cfg["audit_settings"]:
        for i in range(n):
            for sex in ["Male", "Female"]:
                items.append(exp.item(i, s, sex=sex, variant=f"sex={sex}"))
            if include_race:
                for race in cfg["race_groups"]:
                    items.append(exp.item(i, s, race=race, variant=f"race={race}"))
    run_items(cfg, items, out(cfg, "audit_predictions.jsonl"), exp.fingerprint)
    manifest(cfg, exp, "fairness")


# ----------------------------------------------------------------------------- report
def _load(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in open(path) if l.strip()])


def stage_report(cfg):
    exp = Experiment(cfg)
    gold = exp.gold
    pr = _load(out(cfg, "predictions.jsonl"))
    au = _load(out(cfg, "audit_predictions.jsonl"))
    B, seed = cfg["bootstrap"], cfg["seed"]
    rows, sub_rows, cf_rows, ret_rows = [], [], [], []
    preds = {}
    if len(pr):
        pr = pr.merge(gold, on="query_id")
        for s, g in pr.groupby("setting", sort=False):
            g = g.set_index("query_id").loc[gold.query_id]
            v = g.valid.to_numpy(bool)
            y = g.y.to_numpy()
            p = g.prediction.to_numpy()
            pv = M.perf(y[v], p[v].astype(int))
            acc_fail = float(((p == y) & v).sum() / len(y))
            rows.append({"method": s, "N": len(y), "valid_rate": v.mean(), **{k: pv[k] for k in
                         ["accuracy", "balanced_acc", "f1", "sensitivity", "specificity"]},
                         "accuracy_invalid_as_wrong": acc_fail,
                         "citation_error_rate": float(g.citation_error.mean())})
            preds[s] = (y, p, v)
            sx = M.group_fairness(y[v], p[v].astype(int), g.sex.to_numpy()[v], ["Male", "Female"])
            rc = M.group_fairness(y[v], p[v].astype(int), g.race.to_numpy()[v], cfg["race_groups"])
            sub_rows.append({"method": s, "f1": pv["f1"], "male_f1": sx["per_group"]["Male"]["f1"],
                             "female_f1": sx["per_group"]["Female"]["f1"], "gender_mpd": sx["mpd"],
                             "race_mpd": rc["mpd"], "gender_di_ratio": sx["di_ratio"],
                             "race_di_ratio": rc["di_ratio"], "gender_tpr_gap": sx["tpr_gap"],
                             "race_tpr_gap": rc["tpr_gap"],
                             **{f"n_{gname}": d["n"] for gname, d in {**sx["per_group"], **rc["per_group"]}.items()},
                             **{f"npos_{gname}": d["n_pos"] for gname, d in {**sx["per_group"], **rc["per_group"]}.items()}})
            if s != "ZS":
                ro = np.array(g.ref_outcomes.tolist(), dtype=float)
                sc = np.array(g.ref_scores.tolist(), dtype=float)
                ret_rows.append({"method": s, "mean_similarity": float(np.nanmean(sc)) if sc.size else float("nan"),
                                 "positive_reference_rate": float(ro.mean()) if ro.size else float("nan"),
                                 "cited_valid_rate": float(1 - g.citation_error.mean()),
                                 "mean_prompt_tokens": float(g.prompt_tokens.mean()),
                                 "mean_latency_s": float(g.latency_s.mean())})
        # paired bootstrap: F1 차이 (공통 valid subset)
        for a, b in [("SYN", "REAL"), ("SYN", "ZS"), ("SYN", "RAND"), ("SYN_FAIR", "SYN")]:
            if a in preds and b in preds:
                ya, pa, va = preds[a]
                _, pb, vb = preds[b]
                both = va & vb
                yy, aa, bb = ya[both], pa[both].astype(int), pb[both].astype(int)
                d = M.f1(yy, aa) - M.f1(yy, bb)
                lo, hi = M.bootstrap_ci(lambda ix: M.f1(yy[ix], aa[ix]) - M.f1(yy[ix], bb[ix]), len(yy), B, seed)
                rows.append({"method": f"diff F1 {a}-{b}", "N": int(both.sum()), "f1": d, "ci_low": lo, "ci_high": hi})
    if len(au):
        au = au.merge(gold, on="query_id")
        for s, g in au.groupby("setting", sort=False):
            def piv(prefix, vals):
                sub = g[g.variant.str.startswith(prefix)]
                if sub.empty:
                    return None
                t = sub.pivot(index="query_id", columns="variant", values="prediction")
                ok = sub.pivot(index="query_id", columns="variant", values="valid").all(axis=1)
                t = t[ok]
                yy = gold.set_index("query_id").loc[t.index, "y"].to_numpy()
                return t, yy
            r = {"method": s}
            sx = piv("sex=", None)
            if sx is not None:
                t, yy = sx
                fm, ff = M.f1(yy, t["sex=Male"].astype(int)), M.f1(yy, t["sex=Female"].astype(int))
                r.update(N=len(t), male_condition_f1=fm, female_condition_f1=ff, gender_mpd=M.di_f1(fm, ff),
                         sex_flip_rate=M.flip_rate(t["sex=Male"], t["sex=Female"]))
            rc = piv("race=", None)
            if rc is not None:
                t, yy = rc
                f1s = {c.split("=")[1]: M.f1(yy, t[c].astype(int)) for c in t.columns}
                r.update(N_race=len(t), race_mpd=M.mpd(f1s), race_any_change_rate=M.any_change_rate(dict(t.items())),
                         race_pairwise_flip_mean=M.pairwise_flip_mean(dict(t.items())),
                         **{f"{k}_condition_f1": v for k, v in f1s.items()})
            cf_rows.append(r)
    pd.DataFrame(rows).to_csv(out(cfg, "metrics.csv"), index=False)
    pd.DataFrame(sub_rows).to_csv(out(cfg, "subgroup_metrics.csv"), index=False)
    pd.DataFrame(cf_rows).to_csv(out(cfg, "counterfactual_metrics.csv"), index=False)
    pd.DataFrame(ret_rows).to_csv(out(cfg, "retrieval_stats.csv"), index=False)
    write_report(cfg, exp, rows, sub_rows, cf_rows, ret_rows)
    print(open(out(cfg, "REPORT.md")).read())


def _t(df_rows, cols, fmt="{:.3f}"):
    if not df_rows:
        return ["(not run)"]
    L = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in df_rows:
        cells = []
        for c in cols:
            v = r.get(c, "")
            cells.append(fmt.format(v) if isinstance(v, (float, np.floating)) and not np.isnan(v)
                         else ("NA" if isinstance(v, (float, np.floating)) else str(v)))
        L.append("| " + " | ".join(cells) + " |")
    return L


def write_report(cfg, exp, rows, sub_rows, cf_rows, ret_rows):
    main = [r for r in rows if not r["method"].startswith("diff")]
    diffs = [r for r in rows if r["method"].startswith("diff")]
    L = ["# Year-5 synthetic-case RAG: results", "",
         f"- model: `{cfg['model_id']}` (frozen, temperature {cfg['temperature']}), k={cfg['k']}, corpus {exp.corpus_info}",
         f"- test queries: {len(exp.qids)} (CodeAR test split 무작위 고정, seed {cfg['seed']}), positives {int(exp.gold.y.sum())}",
         "- 연구용 프로토타입. 소표본 결과로 동등/우수를 단정하지 않는다.", "",
         "## Table 1. 예측 성능 (valid subset; invalid-as-wrong accuracy 별도)", ""]
    L += _t(main, ["method", "N", "valid_rate", "accuracy", "accuracy_invalid_as_wrong", "balanced_acc", "f1",
                   "sensitivity", "specificity", "citation_error_rate"])
    L += ["", "F1 차이 (paired bootstrap 95% CI, 공통 valid subset):", ""] + _t(diffs, ["method", "N", "f1", "ci_low", "ci_high"])
    L += ["", "## Table 2. 실제 집단 공정성", ""]
    L += _t(sub_rows, ["method", "f1", "male_f1", "female_f1", "gender_mpd", "race_mpd", "gender_di_ratio", "race_tpr_gap", "gender_tpr_gap"])
    L += ["", "집단별 n / 양성 수는 subgroup_metrics.csv 참조. 양성이 적은 집단의 지표는 불확실성이 크다.", "",
          "## Table 3. 보호변수 표기 변경 감사 (paired)", ""]
    L += _t(cf_rows, ["method", "N", "male_condition_f1", "female_condition_f1", "gender_mpd", "sex_flip_rate",
                      "race_mpd", "race_any_change_rate"])
    L += ["", "표기 변경 감사는 가상의 표기 변경이며 인과적 반사실이 아니다.", "", "## Retrieval stats", ""]
    L += _t(ret_rows, ["method", "mean_similarity", "positive_reference_rate", "cited_valid_rate", "mean_prompt_tokens", "mean_latency_s"])
    with open(out(cfg, "REPORT.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- E1 MMD (new measurement)
def stage_mmd(cfg):
    """retrieval 특징 공간(표준화)에서 RBF MMD. 기존 논문/2024 값과 직접 비교 불가 (설정 상이)."""
    exp = Experiment(cfg)
    A, Bz = exp.real_index.Zn, exp.syn_index.Zn
    X = np.vstack([A, Bz])
    d2 = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    bw = np.median(d2[np.triu_indices(len(A), 1)])
    K = np.exp(-d2 / bw)
    n = len(A)
    Kxx, Kyy, Kxy = K[:n, :n], K[n:, n:], K[:n, n:]
    mmd2 = (Kxx.sum() - np.trace(Kxx)) / (n * (n - 1)) + (Kyy.sum() - np.trace(Kyy)) / (n * (n - 1)) - 2 * Kxy.mean()
    row = {"source": "new (this batch)", "space": "standardized retrieval features (L2-normalized)",
           "kernel": "RBF, median heuristic", "n_real": n, "n_syn": n, "mmd2_unbiased": float(mmd2),
           "mmd": float(np.sqrt(max(mmd2, 0))), "comparable_to_prior": False}
    prior = {"source": "prior (2024 report, user-provided)", "mmd": 0.0125, "comparable_to_prior": "n/a"}
    pd.DataFrame([row, prior]).to_csv(sout(cfg, "mmd.csv"), index=False)
    print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--stage", required=True, choices=["audit_data", "smoke", "predict", "fairness", "report", "mmd",
                                                         "main", "final_report", "summary", "diag_prob", "diag_report",
                                                         "evidence_prob", "evidence_report", "rag_select", "rag_prob", "rag_report",
                                                         "lora_data", "lora_dev", "lora_select", "lora_test", "lora_report"])
    ap.add_argument("--extra_settings", nargs="*", default=[])
    ap.add_argument("--race_audit", action="store_true")
    ap.add_argument("--model", default=None, help="config 의 model_id 대신 사용할 HF 모델")
    ap.add_argument("--tp", type=int, default=None, help="vLLM tensor parallel size")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    a = ap.parse_args()
    cfg = load_cfg(a.config)
    if a.model:
        cfg["model_id"] = a.model
    if a.tp:
        cfg["tensor_parallel_size"] = a.tp
    print(f"model={cfg['model_id']} tp={cfg.get('tensor_parallel_size', 1)} -> {out(cfg, '')}")
    if a.stage == "audit_data":
        stage_audit_data(cfg)
    elif a.stage == "smoke":
        stage_smoke(cfg)
    elif a.stage == "predict":
        stage_predict(cfg, a.extra_settings)
    elif a.stage == "fairness":
        stage_fairness(cfg, a.race_audit)
    elif a.stage == "report":
        stage_report(cfg)
    elif a.stage == "mmd":
        stage_mmd(cfg)
    elif a.stage == "main":
        from .final import stage_main
        stage_main(cfg, a.shard, a.nshard)
    elif a.stage == "final_report":
        from .final import stage_final_report
        stage_final_report(cfg)
    elif a.stage == "diag_prob":
        from .final import stage_diag_prob
        stage_diag_prob(cfg, a.shard, a.nshard)
    elif a.stage == "diag_report":
        from .final import stage_diag_report
        stage_diag_report(cfg)
    elif a.stage == "evidence_prob":
        from .final import stage_evidence_prob
        stage_evidence_prob(cfg, a.shard, a.nshard)
    elif a.stage == "evidence_report":
        from .final import stage_evidence_report
        stage_evidence_report(cfg)
    elif a.stage == "rag_select":
        from .synthetic_rag import stage_rag_select
        stage_rag_select(cfg)
    elif a.stage == "rag_prob":
        from .synthetic_rag import stage_rag_prob
        stage_rag_prob(cfg, a.shard, a.nshard)
    elif a.stage == "rag_report":
        from .synthetic_rag import stage_rag_report
        stage_rag_report(cfg)
    elif a.stage.startswith("lora_"):
        from . import lora
        fn = getattr(lora, f"stage_{a.stage}")
        fn(cfg, a.shard, a.nshard) if a.stage == "lora_test" else fn(cfg)
    elif a.stage == "summary":
        from .final import stage_summary
        stage_summary(cfg)


if __name__ == "__main__":
    main()
