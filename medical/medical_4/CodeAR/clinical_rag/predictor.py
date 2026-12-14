"""Frozen local LLM predictor (vLLM offline batching) + strict JSON validation."""
from __future__ import annotations

import json
import re
import time

from .prompts import FORMAT_RETRY

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "prediction": {"type": "integer", "enum": [0, 1]},
        "cited_case_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["prediction", "cited_case_ids"],
    "additionalProperties": False,
}


def parse_output(text: str, allowed_ids: list[str]) -> dict:
    """prediction 은 0/1 만 허용. 0으로 대체하지 않는다. cited ID 는 검색 결과 부분집합인지 따로 기록."""
    res = {"valid": False, "prediction": None, "cited_case_ids": [], "citation_error": False, "parse_error": None}
    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        res["parse_error"] = "no_json"
        return res
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        res["parse_error"] = "bad_json"
        return res
    pred = obj.get("prediction")
    if isinstance(pred, bool) or pred not in (0, 1):
        res["parse_error"] = "bad_prediction"
        return res
    cited = obj.get("cited_case_ids", [])
    if not isinstance(cited, list) or not all(isinstance(c, str) for c in cited):
        res["parse_error"] = "bad_citations"
        return res
    res.update(valid=True, prediction=int(pred), cited_case_ids=cited,
               citation_error=any(c not in set(allowed_ids) for c in cited))
    return res


class MockBackend:
    """테스트 전용. 결과 파일에 저장하지 않는다 (run.py 가 backend 이름으로 차단)."""
    name = "mock"

    def __init__(self, reply='{"prediction": 0, "cited_case_ids": []}'):
        self.reply = reply

    def generate(self, batch: list[list[dict]]) -> list[dict]:
        return [{"text": self.reply, "prompt_tokens": 0, "output_tokens": 0} for _ in batch]


class VLLMBackend:
    name = "vllm"

    def __init__(self, cfg):
        from vllm import LLM, SamplingParams
        self.cfg = cfg
        self.llm = LLM(model=cfg["model_id"], max_model_len=cfg["max_model_len"],
                       gpu_memory_utilization=cfg["gpu_memory_utilization"], seed=cfg["seed"],
                       tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
                       enable_prefix_caching=cfg.get("enable_prefix_caching", False),
                       disable_log_stats=True)
        kw = dict(temperature=cfg["temperature"], max_tokens=cfg["max_new_tokens"], seed=cfg["seed"])
        self.guided = False
        if cfg.get("guided_json", False):
            try:
                from vllm.sampling_params import GuidedDecodingParams
                # outlines 0.0.46 은 이 환경에서 import 불가(pyairports 의존성) -> lm-format-enforcer 사용
                kw["guided_decoding"] = GuidedDecodingParams(
                    json=JSON_SCHEMA, backend=cfg.get("guided_backend", "lm-format-enforcer"))
                self.guided = True
            except Exception:
                self.guided = False
        self.params = SamplingParams(**kw)

    def generate(self, batch: list[list[dict]]) -> list[dict]:
        outs = self.llm.chat(batch, self.params, use_tqdm=True)
        return [{"text": o.outputs[0].text, "prompt_tokens": len(o.prompt_token_ids),
                 "output_tokens": len(o.outputs[0].token_ids)} for o in outs]


def predict_batch(backend, items: list[dict]) -> list[dict]:
    """items: [{messages, allowed_ids, ...}] -> 결과. 파싱 실패 시 같은 규칙으로 1회만 재시도."""
    t0 = time.time()
    gens = backend.generate([it["messages"] for it in items])
    lat = (time.time() - t0) / max(1, len(items))
    results = []
    retry_idx = []
    for i, (it, g) in enumerate(zip(items, gens)):
        r = parse_output(g["text"], it["allowed_ids"])
        r.update(raw=g["text"], prompt_tokens=g["prompt_tokens"], output_tokens=g["output_tokens"],
                 latency_s=lat, retried=False)
        results.append(r)
        if not r["valid"]:
            retry_idx.append(i)
    if retry_idx:
        msgs = [items[i]["messages"] + [{"role": "assistant", "content": results[i]["raw"]},
                                        {"role": "user", "content": FORMAT_RETRY}] for i in retry_idx]
        gens2 = backend.generate(msgs)
        for i, g in zip(retry_idx, gens2):
            r = parse_output(g["text"], items[i]["allowed_ids"])
            r.update(raw=g["text"], prompt_tokens=g["prompt_tokens"], output_tokens=g["output_tokens"],
                     latency_s=lat, retried=True, first_parse_error=results[i]["parse_error"])
            results[i] = r
    return results
