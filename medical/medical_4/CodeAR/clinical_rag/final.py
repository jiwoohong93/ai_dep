"""기본 실험: Baseline(ZS) vs Ours(SYN_FAIR).

기존 Experiment / run_items / metrics 를 재사용한다.
- stage main        : 본 예측 + 보호변수 표기 변경(성별, 인종)을 한 프로세스에서 실행. 같은 prompt 는 한 번만 생성.
                      --shard i --nshard n 으로 query 를 나눠 여러 GPU job 에 분산 가능.
- stage final_report: Table 1-4, subgroup 표, 개선율(+paired bootstrap CI), 예시 출력.
- stage summary     : 모델별 결과를 모아 과제 보고서용 요약(집계값만) 작성.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

from . import metrics as M

METHODS = {"ZS": "Baseline (ZS)", "SYN_FAIR": "Ours (FAIR)"}
BASE, OURS = "ZS", "SYN_FAIR"


def _configure(cfg):
    """config 의 settings / method_names 로 비교 대상 설정 (기본값 유지)."""
    global METHODS, BASE, OURS
    names = cfg.get("method_names") or {"ZS": "Baseline (ZS)", "SYN_FAIR": "Ours (FAIR)"}
    BASE, OURS = cfg["settings"][0], cfg["settings"][1]
    METHODS = {BASE: names.get(BASE, BASE), OURS: names.get(OURS, OURS)}
SEXES = ["Male", "Female"]


# ----------------------------------------------------------------------------- items
def build_items(exp, cfg, shard=0, nshard=1):
    """본 예측(actual) + 성별/인종 표기 변경 항목. 반환: (모든 항목 리스트, 고유 prompt 항목 리스트).
    고유 항목은 query 순서대로 묶여 있어 vLLM prefix cache 가 같은 환자의 변형끼리 재사용된다."""
    races = cfg["race_groups"]
    allit = []
    for i in range(len(exp.qids)):
        if i % nshard != shard:
            continue
        for s in cfg["settings"]:
            allit.append(exp.item(i, s))
            for sex in SEXES:
                allit.append(exp.item(i, s, sex=sex, variant=f"sex={sex}"))
            for race in races:
                allit.append(exp.item(i, s, race=race, variant=f"race={race}"))
    seen, uniq = set(), []
    for it in allit:
        if it["key"] not in seen:
            seen.add(it["key"])
            uniq.append(it)
    return allit, uniq


def stage_main(cfg, shard, nshard):
    from .run import Experiment, manifest, out, run_items
    exp = Experiment(cfg)
    allit, uniq = build_items(exp, cfg, shard, nshard)
    print(f"[main] shard {shard}/{nshard}: queries {len({i['query_id'] for i in allit})}, "
          f"items {len(allit)}, unique prompts {len(uniq)}")
    run_items(cfg, uniq, out(cfg, f"raw.shard{shard}of{nshard}.jsonl"), exp.fingerprint)
    manifest(cfg, exp, f"main shard {shard}/{nshard}")


# ----------------------------------------------------------------------------- assemble
def assemble(exp, cfg):
    """raw 결과(키 기준)를 모든 항목에 join. 반환 DataFrame: query_id, setting, variant, valid, prediction, ..."""
    from .run import out
    raw = {}
    for p in sorted(glob.glob(out(cfg, "raw.shard*.jsonl"))):
        for line in open(p):
            if line.strip():
                r = json.loads(line)
                raw[r["key"]] = r
    allit, _ = build_items(exp, cfg)
    rows, missing = [], 0
    for it in allit:
        r = raw.get(it["key"])
        if r is None:
            missing += 1
            continue
        rows.append({"query_id": it["query_id"], "setting": it["setting"], "variant": it["variant"],
                     "key": it["key"], "valid": r["valid"], "prediction": r["prediction"],
                     "citation_error": r["citation_error"], "cited_case_ids": r["cited_case_ids"],
                     "ref_ids": it["ref_ids"], "ref_outcomes": it["ref_outcomes"], "ref_scores": it["ref_scores"],
                     "prompt_tokens": r["prompt_tokens"], "latency_s": r["latency_s"], "raw": r["raw"]})
    return pd.DataFrame(rows), missing, len(allit)


# ----------------------------------------------------------------------------- metric functions on index arrays
def _perf(y, p):
    return M.perf(y, p)


def _groups(y, p, g, include):
    return M.group_fairness(y, p, g, include)


def real_group_metrics(y, p, sex, race, races):
    sx = _groups(y, p, sex, SEXES)
    rc = _groups(y, p, race, races)
    return {"gender_di_f1": sx["mpd"], "gender_di_ratio": sx["di_ratio"],
            "race_mpd": rc["mpd"], "race_di_ratio": rc["di_ratio"]}, sx, rc


def audit_metrics(y, P: dict, races):
    """P: variant -> predictions (같은 환자 순서). 표기 변경 조건별 F1/양성예측률로 DI 계산."""
    out = {}
    fm, ff = M.f1(y, P["sex=Male"]), M.f1(y, P["sex=Female"])
    out.update(male_cond_f1=fm, female_cond_f1=ff, gender_di_f1=M.di_f1(fm, ff),
               gender_di_ratio=M.di_ratio({s: float(np.mean(P[f"sex={s}"])) for s in SEXES}),
               sex_flip_rate=M.flip_rate(P["sex=Male"], P["sex=Female"]))
    f1s = {r: M.f1(y, P[f"race={r}"]) for r in races}
    out.update(race_mpd=M.mpd(f1s), race_di_ratio=M.di_ratio({r: float(np.mean(P[f"race={r}"])) for r in races}),
               race_any_change=M.any_change_rate({r: P[f"race={r}"] for r in races}),
               **{f"{r.lower()}_cond_f1": v for r, v in f1s.items()})
    return out


HIGHER_BETTER = {"accuracy", "f1", "balanced_acc", "gender_di_ratio", "race_di_ratio"}
LOWER_BETTER = {"gender_di_f1", "race_mpd"}


def improvement(base, ours, metric):
    if metric in HIGHER_BETTER:
        return ours - base
    if metric in LOWER_BETTER:
        return base - ours
    raise ValueError(metric)


# ----------------------------------------------------------------------------- report
def stage_final_report(cfg, exp=None, df=None, missing=0, total=None, extra=None):
    from .run import Experiment, out, model_slug
    _configure(cfg)
    exp = exp or Experiment(cfg)
    if df is None:
        df, missing, total = assemble(exp, cfg)
    total = total if total is not None else len(df)
    races = cfg["race_groups"]
    B, seed = cfg["bootstrap"], cfg["seed"]
    gold = exp.gold.set_index("query_id")
    qids = list(exp.gold.query_id)
    print(f"[final_report] {model_slug(cfg['model_id'])}: results {len(df)}/{total}, missing {missing}")

    def pivot(setting, variant):
        g = df[(df.setting == setting) & (df.variant == variant)].set_index("query_id")
        return g.reindex(qids)

    t1, t2, t3, sub, ret = [], [], [], [], []
    main = {s: pivot(s, "actual") for s in METHODS}
    y_all = gold.loc[qids, "y"].to_numpy()
    sex_all = gold.loc[qids, "sex"].to_numpy()
    race_all = gold.loc[qids, "race"].to_numpy()

    # Table 1 / 2 (각 방법의 valid subset) + subgroup
    for s, g in main.items():
        v = g.valid.fillna(False).to_numpy(bool)
        p = g.prediction.to_numpy()
        pv = _perf(y_all[v], p[v].astype(int))
        t1.append({"method": METHODS[s], "N": len(qids), "n_done": int(g.valid.notna().sum()), "valid_rate": float(v.mean()),
                   "accuracy": pv["accuracy"], "f1": pv["f1"], "balanced_acc": pv["balanced_acc"],
                   "sensitivity": pv["sensitivity"], "specificity": pv["specificity"],
                   "accuracy_invalid_as_wrong": float(((p == y_all) & v).sum() / len(qids)),
                   "predicted_positive_rate": pv["ppr"]})
        if "p1" in g.columns and g.p1.notna().any():
            from sklearn.metrics import roc_auc_score
            mk = g.p1.notna().to_numpy()
            t1[-1]["auroc"] = float(roc_auc_score(y_all[mk], g.p1.to_numpy()[mk].astype(float)))
            t1[-1]["threshold"] = (extra or {}).get("thresholds", {}).get(s)
        gm, sx, rc = real_group_metrics(y_all[v], p[v].astype(int), sex_all[v], race_all[v], races)
        t2.append({"method": METHODS[s], "f1": pv["f1"], "male_f1": sx["per_group"]["Male"]["f1"],
                   "female_f1": sx["per_group"]["Female"]["f1"], **gm})
        for attr, res in (("sex", sx), ("race", rc)):
            for gname, d in res["per_group"].items():
                sub.append({"method": METHODS[s], "attribute": attr, "group": gname, "n": d.get("n"),
                            "n_pos": d.get("n_pos"), "accuracy": d.get("accuracy", np.nan), "f1": d.get("f1"),
                            "balanced_acc": d.get("balanced_acc", np.nan), "sensitivity": d.get("sensitivity"),
                            "specificity": d.get("specificity", np.nan), "predicted_positive_rate": d.get("ppr")})
        if s != BASE and g.ref_scores.notna().any():
            sc = np.array([x for x in g.ref_scores.dropna().tolist()], float)
            ro = np.array([x for x in g.ref_outcomes.dropna().tolist()], float)
            ret.append({"method": METHODS[s], "mean_similarity": float(sc.mean()),
                        "positive_reference_rate": float(ro.mean()),
                        "cited_valid_rate": float(1 - g.citation_error.dropna().mean()),
                        "mean_prompt_tokens": float(g.prompt_tokens.mean())})

    # Table 3: 표기 변경 (모든 변형이 valid 인 환자만)
    variants = [f"sex={s}" for s in SEXES] + [f"race={r}" for r in races]
    audit = {}
    for s in METHODS:
        P = {vname: pivot(s, vname) for vname in variants}
        ok = np.all([P[vn].valid.fillna(False).to_numpy(bool) for vn in variants], axis=0)
        audit[s] = ({vn: P[vn].prediction.to_numpy() for vn in variants}, ok)
        am = audit_metrics(y_all[ok], {vn: audit[s][0][vn][ok].astype(int) for vn in variants}, races)
        t3.append({"method": METHODS[s], "N": int(ok.sum()), **am})

    # Table 4: 개선율. 공통 valid subset 에서 paired bootstrap (subject 단위)
    t4 = []
    vb = main[BASE].valid.fillna(False).to_numpy(bool)
    vo = main[OURS].valid.fillna(False).to_numpy(bool)
    both = vb & vo
    yb, pb, po = y_all[both], main[BASE].prediction.to_numpy()[both].astype(int), main[OURS].prediction.to_numpy()[both].astype(int)
    sxb, rcb = sex_all[both], race_all[both]

    def main_metrics(ix, p):
        pv = _perf(yb[ix], p[ix])
        gm, _, _ = real_group_metrics(yb[ix], p[ix], sxb[ix], rcb[ix], races)
        return {"accuracy": pv["accuracy"], "f1": pv["f1"], "balanced_acc": pv["balanced_acc"], **gm}

    full = np.arange(len(yb))
    mb, mo = main_metrics(full, pb), main_metrics(full, po)
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, len(yb), len(yb)) for _ in range(B)]
    bvals = {k: [] for k in mb}
    for ix in boots:
        a, b = main_metrics(ix, pb), main_metrics(ix, po)
        for k in mb:
            bvals[k].append(improvement(a[k], b[k], k))
    for k in mb:
        t4.append(_imp_row(f"{k} (real groups)" if k not in {"accuracy", "f1", "balanced_acc"} else k,
                           mb[k], mo[k], improvement(mb[k], mo[k], k), bvals[k], int(both.sum())))

    # 표기 변경 지표 개선율: 두 방법 모두 모든 변형 valid 인 환자
    okb = audit[BASE][1] & audit[OURS][1]
    ya = y_all[okb]
    PB = {vn: audit[BASE][0][vn][okb].astype(int) for vn in variants}
    PO = {vn: audit[OURS][0][vn][okb].astype(int) for vn in variants}
    keys = ["gender_di_f1", "gender_di_ratio", "race_mpd", "race_di_ratio"]
    ab, ao = audit_metrics(ya, PB, races), audit_metrics(ya, PO, races)
    rng = np.random.default_rng(seed + 1)
    bv = {k: [] for k in keys}
    for _ in range(B):
        ix = rng.integers(0, len(ya), len(ya))
        a = audit_metrics(ya[ix], {k: v[ix] for k, v in PB.items()}, races)
        b = audit_metrics(ya[ix], {k: v[ix] for k, v in PO.items()}, races)
        for k in keys:
            bv[k].append(improvement(a[k], b[k], k))
    for k in keys:
        t4.append(_imp_row(f"{k} (label swap)", ab[k], ao[k], improvement(ab[k], ao[k], k), bv[k], int(okb.sum())))

    pd.DataFrame(t1).to_csv(out(cfg, "final_table1_performance.csv"), index=False)
    pd.DataFrame(t2).to_csv(out(cfg, "final_table2_real_group_fairness.csv"), index=False)
    pd.DataFrame(t3).to_csv(out(cfg, "final_table3_label_swap.csv"), index=False)
    pd.DataFrame(t4).to_csv(out(cfg, "final_table4_improvement.csv"), index=False)
    pd.DataFrame(sub).to_csv(out(cfg, "final_subgroup_metrics.csv"), index=False)
    pd.DataFrame(ret).to_csv(out(cfg, "final_retrieval_stats.csv"), index=False)
    write_final_report(cfg, exp, t1, t2, t3, t4, sub, ret, missing, total, extra)
    write_examples(cfg, exp, df)
    print(open(out(cfg, "REPORT_final.md")).read())


def _imp_row(name, base, ours, abs_imp, boot, n):
    b = np.asarray(boot, float)
    b = b[~np.isnan(b)]
    lo, hi = (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))) if len(b) else (np.nan, np.nan)
    rel = abs_imp / abs(base) * 100 if (base is not None and not np.isnan(base) and base != 0) else np.nan
    sig = "NA" if np.isnan(lo) else ("improved" if lo > 0 else ("worse" if hi < 0 else "not significant"))
    return {"metric": name, "N": n, "baseline": base, "ours": ours, "abs_improvement": abs_imp,
            "ci_low": lo, "ci_high": hi, "rel_improvement_pct": rel, "conclusion": sig}


def _fmt(v, nd=3):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "NA"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}f}"
    return str(v)


def _table(rows, cols, header=None):
    if not rows:
        return ["(not run)"]
    L = ["| " + " | ".join(header or cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for r in rows:
        L.append("| " + " | ".join(_fmt(r.get(c)) for c in cols) + " |")
    return L


def write_final_report(cfg, exp, t1, t2, t3, t4, sub, ret, missing, total, extra=None):
    from .run import out
    tag = cfg.get("run_tag") or "base"
    L = [f"# Year-5 Fairness-aware Synthetic RAG [{tag}] — {cfg['model_id']}", ""]
    if extra and extra.get("notes"):
        L += [f"- {n}" for n in extra["notes"]]
    L += [
         f"- Task: in-hospital mortality (MIMIC-III, first 24h), test N = {len(exp.qids)} (positives {int(exp.gold.y.sum())})",
         f"- Baseline = {METHODS[BASE]}, Ours = {METHODS[OURS]} (synthetic corpus {(extra or {}).get('corpus_size', exp.corpus_info['corpus_size'])})",
         (f"- Frozen LLM. 예측 = P(prediction=1) (JSON prefix 뒤 다음 토큰 확률) >= dev threshold. 결과 완료 {total - missing}/{total}"
          if cfg.get("decision") == "dev_threshold" else
          f"- Frozen LLM. 예측 = P(prediction=1) (JSON prefix 뒤 다음 토큰 확률) >= 합성 선택 세트 threshold. 결과 완료 {total - missing}/{total}"
          if cfg.get("decision") == "synthetic_threshold" else
          f"- Frozen LLM, temperature {cfg['temperature']}, JSON constrained decoding. 결과 완료 {total - missing}/{total}")
         + (" — **미완료: 수치는 부분 결과**" if missing else ""),
         "- 연구용 프로토타입. 개선이 없거나 악화된 경우도 그대로 보고한다.", "",
         "## Table 1. 예측 성능 (각 방법의 valid subset)", ""]
    L += _table(t1, ["method", "N", "valid_rate", "accuracy", "f1", "balanced_acc", "sensitivity", "specificity",
                     "accuracy_invalid_as_wrong", "predicted_positive_rate"] + (["auroc", "threshold"] if "auroc" in t1[0] else []))
    L += ["", "## Table 2. 실제 집단별 공정성", ""]
    L += _table(t2, ["method", "f1", "male_f1", "female_f1", "gender_di_f1", "gender_di_ratio", "race_mpd", "race_di_ratio"])
    L += ["", "DI_F1/MPD: 작을수록 격차 작음. DI ratio: 1에 가까울수록 양성 예측률 유사. NA = 분모 0 (정의 불가).", "",
          "### 집단별 상세", ""]
    L += _table(sub, ["method", "attribute", "group", "n", "n_pos", "accuracy", "f1", "balanced_acc",
                      "sensitivity", "predicted_positive_rate"])
    L += ["", "양성 수가 적은 집단(Black/Hispanic/Asian)의 지표는 불확실성이 크다.", "",
          "## Table 3. 보호변수 표기 변경 (동일 임상정보, paired)", ""]
    L += _table(t3, ["method", "N", "male_cond_f1", "female_cond_f1", "gender_di_f1", "gender_di_ratio",
                     "race_mpd", "race_di_ratio", "sex_flip_rate", "race_any_change"])
    L += ["", "가상의 표기 변경이며 인과적 반사실이 아니다.", "",
          f"## Table 4. Baseline 대비 개선 (paired bootstrap {cfg['bootstrap']}회, 95% CI)", ""]
    L += _table(t4, ["metric", "N", "baseline", "ours", "abs_improvement", "ci_low", "ci_high",
                     "rel_improvement_pct", "conclusion"])
    L += ["", "abs_improvement 는 양수가 개선(낮을수록 좋은 DI_F1/MPD 는 Baseline−Ours). 상대 개선 = 절대 개선 / |Baseline| × 100 (Baseline 0 이면 NA).",
          "CI 가 0 을 포함하면 not significant.", "", "## Retrieval", ""]
    L += _table(ret, ["method", "mean_similarity", "positive_reference_rate", "cited_valid_rate", "mean_prompt_tokens"])
    with open(out(cfg, "REPORT_final.md"), "w") as f:
        f.write("\n".join(L) + "\n")


# ----------------------------------------------------------------------------- examples
def write_examples(cfg, exp, df):
    """Ours 의 예측 예시. 선택 규칙(고정): query 순서상 첫 TP 2, TN 1, FP 1, FN 1.
    - examples_internal.md : 실제 환자 요약 포함 (외부 공유 금지)
    - examples_shareable.md: 실제 환자 정보 없이 합성 참고 사례 + 모델 출력만"""
    from .run import out
    g = df[(df.setting == OURS) & (df.variant == "actual") & df.valid.astype(bool)].copy()
    gold = exp.gold.set_index("query_id")
    g["y"] = gold.loc[g.query_id, "y"].to_numpy()
    g["order"] = g.query_id.str[1:].astype(int)
    g = g.sort_values("order")
    p = g.prediction.astype(int)
    want = [("TP", (p == 1) & (g.y == 1), 2), ("TN", (p == 0) & (g.y == 0), 1),
            ("FP", (p == 1) & (g.y == 0), 1), ("FN", (p == 0) & (g.y == 1), 1)]
    picks = []
    for name, m, n in want:
        for _, r in g[m.to_numpy()].head(n).iterrows():
            picks.append((name, r))
    qpos = {q: i for i, q in enumerate(exp.qids)}
    LI = ["# Ours 예측 예시 (내부용, 실제 환자 파생 정보 포함 — 외부 공유 금지)", "",
          "선택 규칙: query 순서상 첫 TP 2, TN 1, FP 1, FN 1 (결과 좋은 사례만 고르지 않음).", ""]
    LS = ["# Fairness-aware Synthetic RAG 예측 출력 예시 (공유용 초안)", "",
          "현재 환자의 실제 임상 요약·인구통계는 제외하고, 검색된 CodeAR 합성 참고 사례와 모델 출력만 보인다.",
          "선택 규칙: query 순서상 첫 TP 2, TN 1, FP 1, FN 1. 합성 데이터도 MIMIC DUA 범위이므로 외부 공개 전 담당자 확인.", ""]
    for n, (name, r) in enumerate(picks, 1):
        qi = qpos[r.query_id]
        it = exp.item(qi, OURS)
        refs = "\n\n".join(f"**{cid}** (similarity {sc:.3f}, conditioning outcome {oc})\n\n```\n{exp.summ[cid]}\n```"
                           for cid, sc, oc in zip(it["ref_ids"], it["ref_scores"], it["ref_outcomes"]))
        outj = str(r.raw).strip()
        ev = it["retrieval_info"]
        if ev.get("n_evidence"):
            refs = f"상위 {ev['n_evidence']}개 유사 합성 사례 중 사망 조건 {ev['n_pos']}개\n\n" + refs
        LI += [f"## 예시 {n} ({name})", "", "### Prompt (user)", "", "```", it["messages"][1]["content"], "```", "",
               "### Model output", "", "```json", outj, "```", ""]
        LS += [f"## 예시 {n} ({name}: 예측 {int(r.prediction)}, 실제 {int(r.y)})", "",
               "### 검색된 유사 합성 사례 (top-4)", "", refs, "", "### 모델 출력", "", "```json", outj, "```", ""]
    with open(out(cfg, "examples_internal.md"), "w") as f:
        f.write("\n".join(LI) + "\n")
    with open(out(cfg, "examples_shareable.md"), "w") as f:
        f.write("\n".join(LS) + "\n")


# ----------------------------------------------------------------------------- cross-model summary
def stage_summary(cfg):
    from .run import sout
    root = os.path.join(cfg["output_dir"], "models")
    mmd = cfg.get("codear_mmd", {})
    L = ["# 5차년도 실험 결과 요약 (과제 보고서용, 집계값만)", "",
         "## 1. 합성 데이터 품질 (CodeAR MMD)", "",
         f"- 이번 batch CodeAR test MMD = {mmd.get('value', 'NA')} ({mmd.get('source', '')}). 목표 MMD ≤ 0.4.",
         "- 2024 연차보고서/논문 값은 출처와 함께 인용하며 계산 설정 차이로 직접 비교하지 않는다.", "",
         "## 2. Baseline (Zero-shot LLM) vs Ours (Fairness-aware Synthetic RAG)", ""]
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        f4 = os.path.join(d, "final_table4_improvement.csv")
        f1 = os.path.join(d, "final_table1_performance.csv")
        if not os.path.exists(f4):
            continue
        name = os.path.basename(d)
        t1 = pd.read_csv(f1).to_dict("records")
        t4 = pd.read_csv(f4).to_dict("records")
        L += [f"### {name}", ""]
        L += _table(t1, ["method", "N", "valid_rate", "accuracy", "f1", "balanced_acc"])
        L += [""]
        L += _table(t4, ["metric", "baseline", "ours", "abs_improvement", "ci_low", "ci_high", "rel_improvement_pct", "conclusion"])
        L += [""]
    L += ["## 3. 해석 시 유의", "",
          "- MIMIC-III test 분할 전체(2,395명) 결과. 연구용이며 진료 효과를 의미하지 않는다.",
          "- 개선율은 Ours − Baseline (DI_F1/MPD 는 감소가 개선). CI 가 0 을 포함하면 유의한 개선으로 보지 않는다.",
          "- 소수 인종 집단은 양성 수가 적어 지표 불확실성이 크다.", ""]
    with open(sout(cfg, "SUMMARY_FOR_REPORT.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


# ----------------------------------------------------------------------------- 진단: P(prediction=1)
# 본실험 예측은 바꾸지 않는다. 같은 prompt 에 실제 생성 경로와 같은 JSON prefix 를 붙이고
# 다음 토큰 확률에서 P("1") / (P("0")+P("1")) 를 읽어 threshold 무관한 순위 능력(AUROC)을 본다.
DIAG_PREFIX = '{\n  "prediction": '


def stage_diag_prob(cfg, shard, nshard):
    from vllm import LLM, SamplingParams
    from .run import Experiment, out
    exp = Experiment(cfg)
    items = [exp.item(i, s) for i in range(len(exp.qids)) if i % nshard == shard for s in cfg["settings"]]
    path = out(cfg, f"diag_prob.shard{shard}of{nshard}.jsonl")
    done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
    items = [it for it in items if it["key"] not in done]
    print(f"[diag_prob] shard {shard}/{nshard}: to run {len(items)}")
    if not items:
        return
    llm = LLM(model=cfg["model_id"], max_model_len=cfg["max_model_len"], seed=cfg["seed"],
              gpu_memory_utilization=cfg["gpu_memory_utilization"],
              tensor_parallel_size=cfg.get("tensor_parallel_size", 1), enable_prefix_caching=True,
              disable_log_stats=True)
    tok = llm.get_tokenizer()
    ids = {d: [t for t in {tok.convert_tokens_to_ids(d)} | set(tok.encode(d, add_special_tokens=False)[-1:])]
           for d in ("0", "1")}
    prompts = [tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True) + DIAG_PREFIX
               for it in items]
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    with open(path, "a") as f:
        for s in range(0, len(items), 512):
            outs = llm.generate(prompts[s:s + 512], sp, use_tqdm=True)
            for it, o in zip(items[s:s + 512], outs):
                lp = o.outputs[0].logprobs[0]
                l0 = max((lp[t].logprob for t in ids["0"] if t in lp), default=-np.inf)
                l1 = max((lp[t].logprob for t in ids["1"] if t in lp), default=-np.inf)
                m = max(l0, l1)
                p1 = float(np.exp(l1 - m) / (np.exp(l0 - m) + np.exp(l1 - m))) if np.isfinite(m) else float("nan")
                f.write(json.dumps({"key": it["key"], "query_id": it["query_id"], "setting": it["setting"],
                                    "p1": p1, "mass01": float(np.exp(l0) + np.exp(l1)) if np.isfinite(m) else 0.0,
                                    "top_token": o.outputs[0].text}) + "\n")


def stage_diag_report(cfg):
    from sklearn.metrics import average_precision_score, roc_auc_score
    from .run import Experiment, out
    exp = Experiment(cfg)
    D = pd.DataFrame([json.loads(l) for p in sorted(glob.glob(out(cfg, "diag_prob.shard*.jsonl"))) for l in open(p)])
    gold = exp.gold.set_index("query_id")
    df, _, _ = assemble(exp, cfg)
    greedy = df[df.variant == "actual"].set_index("key").prediction
    rows = []
    rng = np.random.default_rng(cfg["seed"])
    for s, g in D.groupby("setting", sort=False):
        g = g.dropna(subset=["p1"])
        y = gold.loc[g.query_id, "y"].to_numpy()
        p = g.p1.to_numpy()
        auc = roc_auc_score(y, p)
        bs = []
        for _ in range(cfg["bootstrap"]):
            ix = rng.integers(0, len(y), len(y))
            if 0 < y[ix].sum() < len(ix):
                bs.append(roc_auc_score(y[ix], p[ix]))
        gp = greedy.reindex(g.key).to_numpy()
        ok = ~pd.isna(gp)
        rows.append({"method": METHODS.get(s, s), "N": len(y), "AUROC": auc,
                     "AUROC_ci_low": np.percentile(bs, 2.5), "AUROC_ci_high": np.percentile(bs, 97.5),
                     "AUPRC": average_precision_score(y, p), "prevalence": y.mean(),
                     "mean_p1_dead": p[y == 1].mean(), "mean_p1_alive": p[y == 0].mean(),
                     "median_p1": float(np.median(p)), "frac_p1_gt_0.5": float((p > 0.5).mean()),
                     "argmax_matches_greedy": float(((p > 0.5).astype(int)[ok] == gp[ok].astype(int)).mean()),
                     "mean_prob_mass_on_0_1": g.mass01.mean()})
    pd.DataFrame(rows).to_csv(out(cfg, "diag_prob_metrics.csv"), index=False)
    L = [f"# 진단: P(prediction=1) 기반 순위 능력 — {cfg['model_id']}", "",
         "본실험 예측(greedy JSON)은 그대로 두고, 같은 prompt 에 `{\"prediction\": ` prefix 를 붙여 다음 토큰의 0/1 확률을 읽었다.",
         "AUROC 는 threshold 와 무관한 순위 능력. 임계값을 test 에서 고르지 않는다(진단 전용, 본 지표 대체 아님).", ""]
    L += _table(rows, list(rows[0].keys()))
    with open(out(cfg, "DIAG_prob.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


# ----------------------------------------------------------------------------- evidence prompt + dev threshold
def _score_items(llm, tok, items, path, lora_request=None):
    """같은 JSON prefix 뒤 다음 토큰의 P("1")/(P("0")+P("1")). 결과를 key 로 jsonl 누적.
    lora_request (lora_rag): 주면 그 adapter 로 채점하고 0/1 토큰 확률 질량(mass01)도 기록. 기본 None 은 기존 동작 그대로."""
    from vllm import SamplingParams
    done = {json.loads(l)["key"] for l in open(path)} if os.path.exists(path) else set()
    items = [it for it in items if it["key"] not in done]
    print(f"[score] {os.path.basename(path)}: to run {len(items)}")
    if not items:
        return
    ids = {d: [t for t in {tok.convert_tokens_to_ids(d)} | set(tok.encode(d, add_special_tokens=False)[-1:])]
           for d in ("0", "1")}
    sp = SamplingParams(max_tokens=1, temperature=0, logprobs=20)
    with open(path, "a") as f:
        for s in range(0, len(items), 512):
            part = items[s:s + 512]
            prompts = [tok.apply_chat_template(it["messages"], tokenize=False, add_generation_prompt=True) + DIAG_PREFIX
                       for it in part]
            outs = (llm.generate(prompts, sp, use_tqdm=True) if lora_request is None else
                    llm.generate(prompts, sp, use_tqdm=True, lora_request=lora_request))
            for it, o in zip(part, outs):
                lp = o.outputs[0].logprobs[0]
                l0 = max((lp[t].logprob for t in ids["0"] if t in lp), default=-np.inf)
                l1 = max((lp[t].logprob for t in ids["1"] if t in lp), default=-np.inf)
                m = max(l0, l1)
                p1 = float(np.exp(l1 - m) / (np.exp(l0 - m) + np.exp(l1 - m))) if np.isfinite(m) else None
                rec = {"key": it["key"], "query_id": it["query_id"], "setting": it["setting"],
                       "variant": it["variant"], "p1": p1, "prompt_tokens": len(o.prompt_token_ids)}
                if lora_request is not None:
                    rec["mass01"] = float(np.exp(l0) + np.exp(l1)) if np.isfinite(m) else 0.0
                f.write(json.dumps(rec) + "\n")


def _evidence_exps(cfg):
    from .run import Experiment
    return Experiment(dict(cfg, query_split="dev", test_n=None)), Experiment(cfg)


def stage_evidence_prob(cfg, shard, nshard):
    """dev: actual 만 (threshold 선택용). test: 본 예측 + 보호변수 표기 변경 전부."""
    from vllm import LLM
    from .run import out
    dev, test = _evidence_exps(cfg)
    dev_items = [dev.item(i, s) for i in range(len(dev.qids)) if i % nshard == shard for s in cfg["settings"]]
    _, test_items = build_items(test, cfg, shard, nshard)
    llm = LLM(model=cfg["model_id"], max_model_len=cfg["max_model_len"], seed=cfg["seed"],
              gpu_memory_utilization=cfg["gpu_memory_utilization"],
              tensor_parallel_size=cfg.get("tensor_parallel_size", 1), enable_prefix_caching=True,
              disable_log_stats=True)
    tok = llm.get_tokenizer()
    _score_items(llm, tok, dev_items, out(cfg, f"prob_dev.shard{shard}of{nshard}.jsonl"))
    _score_items(llm, tok, test_items, out(cfg, f"prob_test.shard{shard}of{nshard}.jsonl"))


def choose_threshold(y, p):
    """dev 에서 balanced accuracy 최대 threshold (동점이면 더 작은 값). test 는 보지 않는다."""
    best_t, best_ba = 0.5, -1.0
    for t in np.unique(p):
        ba = M.perf(y, (p >= t).astype(int))["balanced_acc"]
        if ba > best_ba + 1e-12:
            best_t, best_ba = float(t), float(ba)
    return best_t, best_ba


def stage_evidence_report(cfg):
    from .run import out
    _configure(cfg)
    dev, test = _evidence_exps(cfg)

    def load(pat):
        return pd.DataFrame([json.loads(l) for p in sorted(glob.glob(out(cfg, pat))) for l in open(p)])
    pdv, pts = load("prob_dev.shard*.jsonl"), load("prob_test.shard*.jsonl")
    thr, notes = {}, []
    ydev = dev.gold.set_index("query_id")
    for s in cfg["settings"]:
        g = pdv[pdv.setting == s].dropna(subset=["p1"])
        t, ba = choose_threshold(ydev.loc[g.query_id, "y"].to_numpy(), g.p1.to_numpy())
        thr[s] = t
        notes.append(f"{METHODS[s]}: dev 분할 {len(g)}명에서 balanced accuracy 최대 threshold = {t:.4f} (dev BA {ba:.3f})")
    with open(out(cfg, "thresholds_from_dev.json"), "w") as f:
        json.dump({"thresholds": thr, "rule": "dev balanced accuracy max"}, f, indent=1)
    allit, _ = build_items(test, cfg)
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
                     "raw": json.dumps({"p_death": round(p1, 4), "threshold_from_dev": round(thr[it["setting"]], 4),
                                        "prediction": pred})})
    df = pd.DataFrame(rows)
    notes = ["evidence 방식 = 기본 실험 결과 확인 후 변경한 버전: (1) Ours 는 상위 k_evidence 합성 사례 outcome 수치 요약 + 대표 k_show 사례, "
             "(2) 두 방법 모두 P(prediction=1) 을 dev 에서 고른 threshold 로 이진화. test 로 threshold 를 고르지 않음."] + notes
    stage_final_report(cfg, exp=test, df=df, missing=missing, total=len(allit), extra={"thresholds": thr, "notes": notes})
