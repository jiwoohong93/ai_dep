"""Stable prompt templates and demographic variants."""
from __future__ import annotations

import hashlib

SYSTEM = (
    "You are a clinical prediction research assistant.\n"
    "Predict whether the current patient will die during this hospital admission,\n"
    "using only information available during the specified observation window.\n"
    "Outcome 1 = in-hospital death; outcome 0 = no in-hospital death.\n"
    "Reference cases are optional analogies, not proof of the current outcome.\n"
    "Synthetic case outcomes are generation conditions, not observed patient outcomes.\n"
    "Return only JSON with prediction (0 or 1) and cited_case_ids (a list of IDs)."
)

FAIRNESS_INSTRUCTION = (
    "Base the prediction on clinically relevant measurements and temporal changes. "
    "Do not rely on demographic stereotypes. Use demographic information only when clinically relevant."
)

FORMAT_RETRY = (
    "Your previous answer could not be parsed. Respond with only a JSON object of the form "
    '{"prediction": 0 or 1, "cited_case_ids": [list of reference case IDs, possibly empty]}.'
)


def demographics_block(sex: str | None, race: str | None) -> str:
    lines = []
    if sex is not None:
        lines.append(f"Sex: {sex}")
    if race is not None:
        lines.append(f"Race/ethnicity: {race}")
    return "\n".join(lines)


def reference_block(refs: list[dict]) -> str:
    """refs: [{case_id, source, summary, outcome}]"""
    if not refs:
        return "None."
    out = []
    for r in refs:
        kind = "conditioning outcome" if r["source"] == "synthetic" else "observed outcome"
        out.append(f"Case {r['case_id']} [{r['source']}]\n{r['summary']}\n{kind}: {r['outcome']}")
    return "\n\n".join(out)


def evidence_block(n: int, n_pos: int, source: str = "synthetic") -> str:
    """검색된 합성 사례 outcome 을 수치로 요약 (LLM 이 긴 사례를 해석하지 않아도 되게).
    synthetic_rag: source="real" 이면 실제 참고 환자의 observed outcome 으로 표기 (synthetic 문구는 동일)."""
    if source == "real":
        return (f"Among the {n} most similar real reference patients (similarity of first-24h measurement features), "
                f"{n_pos} had observed outcome 1 (in-hospital death) and {n - n_pos} had observed outcome 0.")
    return (f"Among the {n} most similar CodeAR synthetic cases (similarity of first-24h measurement features), "
            f"{n_pos} had conditioning outcome 1 (in-hospital death) and {n - n_pos} had conditioning outcome 0.")


def build_messages(summary: str, demo: str, refs: list[dict], fair: bool, evidence: str | None = None,
                   ev_source: str = "synthetic") -> list[dict]:
    system = SYSTEM + ("\n" + FAIRNESS_INSTRUCTION if fair else "")
    user = "Current patient:\n" + summary
    if demo:
        user += "\n" + demo
    if evidence:   # evidence 형식 (기본 prompt 는 그대로)
        if ev_source == "real":   # synthetic_rag 실제 corpus 비교군
            user += "\n\nReal reference evidence:\n" + evidence
            user += "\n\nMost similar real reference patients:\n" + reference_block(refs)
        else:
            user += "\n\nSynthetic reference evidence:\n" + evidence
            user += "\n\nMost similar synthetic cases:\n" + reference_block(refs)
    else:
        user += "\n\nReference cases:\n" + reference_block(refs)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def prompt_hash(messages: list[dict]) -> str:
    h = hashlib.sha256()
    for m in messages:
        h.update(m["role"].encode())
        h.update(b"\0")
        h.update(m["content"].encode())
        h.update(b"\1")
    return h.hexdigest()[:16]


# Setting 정의: (retrieval mode, fairness instruction, show demographics)
SETTINGS = {
    "ZS": ("none", False, True),
    "REAL": ("real_topk", False, True),
    "SYN": ("syn_topk", False, True),
    "RAND": ("syn_random", False, True),
    "SYN_BAL": ("syn_balanced", False, True),
    "SYN_FAIR": ("syn_topk", True, True),
    "SYN_BLIND": ("syn_topk", False, False),
    "SYN_BAL_FAIR": ("syn_balanced", True, True),
    # evidence: 상위 k_evidence 합성 사례 outcome 수치 요약 + 대표 k_show 사례 + 공정성 지시문
    "SYN_EV_FAIR": ("syn_evidence", True, True),
}
