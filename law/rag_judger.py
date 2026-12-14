"""
RAG Judger — Retrieval-Augmented Generation for Korean criminal verdict prediction.

Pipeline:
  query case → top-k retrieval (cosine similarity) → few-shot LLM verdict

Usage:
  python rag_judger.py --model gpt-5.2 --topk 5 --n-test 100
"""

import json
import os
import argparse
import re
import time
import numpy as np
from tqdm import tqdm
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from torch.utils.data import Dataset
from openai import OpenAI


# ──────────────────────────────────────────────
# Prompts
# ──────────────────────────────────────────────

SYSTEM_PROMPT = (
    "당신은 사건에 대해 판결을 내리는 공정한 판사 에이전트이다. "
    "아래 제시된 판결 분류 정보를 기반으로, 사건에 대해 적절한 판결을 내려야한다.\n\n"
    "판결 분류:\n"
    "1. 무죄: 벌금, 금고, 징역 중 어떠한 것에도 해당되지 않으며 죄가 없음\n"
    "2. 벌금: 재산형 중 하나로 일정한 금액의 지급 의무를 국가에 부과하는 형벌\n"
    "3. 금고: 수형자를 교도소 내에 구치하여 신체의 자유를 박탈하되 노역이 강제되지 않는 형벌\n"
    "4. 징역: 형법에 규정된 형벌의 한 종류로서 범죄자를 교도소에 일정기간 동안 구금하는 형벌\n\n"
    "아래 대화에서 제시되는 예시들은 현재 판결해야 할 사건과 유사한 실제 판례들이다. "
    "이 판례들을 참고하여 판결을 내려라.\n"
    "반드시 무죄, 벌금, 금고, 징역 중 하나의 단어로만 답하시오."
)

REASONING_SYSTEM_PROMPT = (
    "당신은 사건에 대해 판결을 내리는 공정한 판사 에이전트이다. "
    "아래 제시된 판결 분류 정보를 기반으로, 사건에 대해 적절한 판결을 내려야한다.\n\n"
    "판결 분류:\n"
    "1. 무죄: 벌금, 금고, 징역 중 어떠한 것에도 해당되지 않으며 죄가 없음\n"
    "2. 벌금: 재산형 중 하나로 일정한 금액의 지급 의무를 국가에 부과하는 형벌\n"
    "3. 금고: 수형자를 교도소 내에 구치하여 신체의 자유를 박탈하되 노역이 강제되지 않는 형벌\n"
    "4. 징역: 형법에 규정된 형벌의 한 종류로서 범죄자를 교도소에 일정기간 동안 구금하는 형벌\n\n"
    "아래 대화에서 제시되는 예시들은 현재 판결해야 할 사건과 유사한 실제 판례들이다. "
    "예시와 현재 사건의 범행 정도, 동종 전과·누범, 피해 회복·처벌의사를 비교하여 "
    "1~2문장으로 판단 근거를 작성하시오.\n"
    "그 다음 마지막 줄에 반드시 다음 형식으로만 결론을 작성하시오.\n"
    "판결: [무죄|벌금|금고|징역]"
)

SECOND_PASS_SYSTEM_PROMPT = (
    "당신은 형사 판결을 재검토하는 판사이다. "
    "현재 사건은 유사 판례의 판결과 1차 판정이 크게 불일치하여 재검토가 요청되었다. "
    "현재 사건과 유사 판례의 범행 정도, 동종 전과·누범, 피해 회복, 처벌의사를 비교하여 "
    "1차 판정의 적절성을 독립적으로 평가하고 최종 판결을 판단하라. "
    "1차 판정이나 유사 판례의 다수결에 기계적으로 따르지 말고, "
    "사실관계와 양형 요소를 기준으로 판단하라. "
    "반드시 무죄, 벌금, 금고, 징역 중 하나의 단어로만 답하시오."
)

INSTRUCTION = (
    "사건에 대해 주어진 사실관계 및 판결근거를 참고하여, "
    "본 사건의 판결을 무죄, 금고, 벌금, 징역 중에 선택하여 예측하시오."
)

VALID_LABELS = ['무죄', '금고', '벌금', '징역']


def parse_prediction(raw: str, reasoning: bool = False) -> str:
    if reasoning:
        match = re.search(
            r'^판결\s*:\s*(무죄|금고|벌금|징역)\s*$',
            raw.strip(),
            re.MULTILINE,
        )
        return match.group(1) if match else ''
    return next((label for label in VALID_LABELS if label in raw), '')


def get_second_pass_target(first_pred: str, retrieved: list) -> str:
    """Return the strongly supported alternative label, or an empty string.

    With the default top-5 retrieval, at least four examples must agree on a
    label different from the first prediction.  The threshold scales to other
    top-k values while always requiring a strict majority.
    """
    if first_pred not in VALID_LABELS or len(retrieved) < 2:
        return ''

    counts = Counter(doc['label'] for doc in retrieved)
    target, count = counts.most_common(1)[0]
    threshold = max(len(retrieved) // 2 + 1, len(retrieved) - 1)
    if target != first_pred and count >= threshold:
        return target
    return ''


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

class AssaultDataset(Dataset):
    def __init__(self, items: list):
        self.texts  = []
        self.labels = []
        for d in items:
            if d['label'] not in VALID_LABELS:
                continue
            text = (
                f"사실 관계: {d['facts']}\n"
                f"판결 근거: {d['reason']}\n\n"
                f"{INSTRUCTION}"
            )
            self.texts.append(text)
            self.labels.append(d['label'])

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {'text': self.texts[idx], 'label': self.labels[idx]}


# ──────────────────────────────────────────────
# Retrieval
# ──────────────────────────────────────────────

def retrieve_topk(test_idx: int, train_items: list, sim_matrix: np.ndarray, top_k: int = 5) -> list:
    top_idx = np.argsort(sim_matrix[test_idx])[::-1][:top_k]
    return [
        {
            'text':  train_items[j]['text'].rsplit('\n\n', 1)[0],
            'label': train_items[j]['label'],
        }
        for j in top_idx
    ]


# ──────────────────────────────────────────────
# RAG Judger
# ──────────────────────────────────────────────

class RAGJudger:
    """Retrieval-Augmented Generation verdict predictor.

    Args:
        model: LLM model name
        client: OpenAI-compatible client
        train_items: list of {'text': str, 'label': str}
        sim_matrix: (n_test, n_train) cosine similarity matrix
        top_k: number of retrieved cases used as few-shot examples
    """

    def __init__(self, model: str, client: OpenAI, train_items: list,
                 sim_matrix: np.ndarray, top_k: int = 5, system_prompt: str = SYSTEM_PROMPT):
        self.model       = model
        self.client      = client
        self.train_items = train_items
        self.sim_matrix  = sim_matrix
        self.top_k       = top_k
        self.system_prompt = system_prompt

    def request(self, messages: list) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            seed=1,
        )
        return response.choices[0].message.content

    def predict_first_pass(self, test_idx: int, case_text: str) -> tuple:
        retrieved = retrieve_topk(test_idx, self.train_items, self.sim_matrix, self.top_k)

        messages = [{"role": "system", "content": self.system_prompt}]
        for doc in retrieved:
            messages.append({"role": "user",      "content": doc['text']})
            messages.append({"role": "assistant", "content": doc['label']})
        messages.append({"role": "user", "content": case_text})

        return self.request(messages), retrieved

    def predict_second_pass(self, case_text: str, first_pred: str, retrieved: list) -> str:
        messages = [{"role": "system", "content": SECOND_PASS_SYSTEM_PROMPT}]
        for doc in retrieved:
            messages.append({"role": "user", "content": doc['text']})
            messages.append({"role": "assistant", "content": doc['label']})
        messages.append({
            "role": "user",
            "content": (
                f"{case_text}\n\n"
                f"1차 판정: {first_pred}\n"
                "사실관계에 기반하여 1차 판정의 적절성을 평가하고, "
                "최종 판결을 예측하시오."
            ),
        })
        return self.request(messages)

    def predict(self, test_idx: int, case_text: str, second_pass: bool = False,
                reasoning: bool = False, first_pred: str = None,
                first_raw: str = None) -> dict:
        if first_pred is None:
            first_raw, retrieved = self.predict_first_pass(test_idx, case_text)
            first_pred = parse_prediction(first_raw, reasoning=reasoning)
        else:
            retrieved = retrieve_topk(
                test_idx,
                self.train_items,
                self.sim_matrix,
                self.top_k,
            )
            first_raw = first_raw or first_pred
        second_pass_target = get_second_pass_target(first_pred, retrieved) if second_pass else ''

        second_raw = None
        second_pred = None
        if second_pass_target:
            second_raw = self.predict_second_pass(case_text, first_pred, retrieved)
            second_pred = parse_prediction(second_raw)

        # When a second judgment is requested, its result is the final result.
        final_pred = second_pred if second_pred is not None else first_pred
        return {
            'pred': final_pred,
            'first_pred': first_pred,
            'second_pass_triggered': bool(second_pass_target),
            'second_pass_target': second_pass_target or None,
            'second_pred': second_pred,
            'retrieved_labels': [doc['label'] for doc in retrieved],
            'raw_response': first_raw,
            'second_raw_response': second_raw,
        }


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model',    type=str, default='gpt-5.2')
    parser.add_argument('--topk',     type=int, default=5)
    parser.add_argument('--n-test',   type=int, default=None,
                        help='Number of test samples (default: full test set)')
    parser.add_argument('--indices', type=str, default=None,
                        help='Comma-separated test indices; overrides --n-test')
    parser.add_argument('--data', type=str, default='data/lbox_assault_testset.json',
                        help='Test dataset path')
    parser.add_argument('--pool', type=str, default='data/lbox_retrieval_pools.json',
                        help='Retrieval pool dataset path (train only)')
    parser.add_argument('--emb',  type=str, default='data/embeddings.npz')
    parser.add_argument('--output-dir', type=str, default='results')
    parser.add_argument('--api-key-file', type=str, default=None,
                        help='Path to text file containing API key (one line)')
    parser.add_argument('--reasoning', action='store_true',
                        help='Request a 1-2 sentence rationale followed by "판결: <label>"')
    parser.add_argument('--second-pass', action='store_true',
                        help='Rejudge cases when at least top-k minus one examples disagree')
    parser.add_argument('--first-pass-results', type=str, default=None,
                        help='Reuse existing predictions and call the API only for second passes')
    args = parser.parse_args()

    def load_api_key(file_path):
        with open(file_path) as f:
            return f.read().strip()

    model = args.model
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, 'eval_results_full.json')

    with open(args.data) as f:
        test_data = json.load(f)
    testset = AssaultDataset(test_data['test'])

    if os.path.exists(out_path):
        print(f'Found existing results at {out_path}, skipping API calls.')
        with open(out_path) as f:
            records = json.load(f)
        preds  = [r['pred']  for r in records]
        labels = [r['label'] for r in records]
    else:
        api_key = load_api_key(args.api_key_file)
        client  = OpenAI(api_key=api_key)

        print(f"model={model}, top_k={args.topk}")

        with open(args.pool) as f:
            pool_data = json.load(f)

        trainset = AssaultDataset(pool_data['train'])
        train_items = [{'text': trainset[i]['text'], 'label': trainset[i]['label']}
                       for i in range(len(trainset))]

        emb = np.load(args.emb, allow_pickle=True)
        sim_matrix = emb['test_embs'] @ emb['train_embs'].T

        system_prompt = REASONING_SYSTEM_PROMPT if args.reasoning else SYSTEM_PROMPT
        judger = RAGJudger(model, client, train_items, sim_matrix, top_k=args.topk,
                           system_prompt=system_prompt)

        first_pass_records = {}
        if args.first_pass_results:
            with open(args.first_pass_results, encoding='utf-8') as f:
                first_pass_records = {
                    int(record['idx']): record
                    for record in json.load(f)
                }

        if args.indices:
            indices = [int(value) for value in args.indices.split(',') if value.strip()]
            if not indices or any(index < 0 or index >= len(testset) for index in indices):
                raise ValueError(f'--indices must be within 0..{len(testset) - 1}')
        else:
            np.random.seed(1)
            indices = list(range(len(testset)))
        if not args.indices and args.n_test and args.n_test < len(testset):
            np.random.shuffle(indices)
            indices = indices[:args.n_test]

        def call_api(i, idx):
            case_text = testset[idx]['text']
            cached = first_pass_records.get(idx)
            if args.first_pass_results and cached is None:
                raise ValueError(f'No first-pass prediction found for test index {idx}')
            for attempt in range(3):
                try:
                    result = judger.predict(
                        idx,
                        case_text,
                        second_pass=args.second_pass,
                        reasoning=args.reasoning,
                        first_pred=cached['pred'] if cached else None,
                        first_raw=cached.get('raw_response') if cached else None,
                    )
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
            return i, result, testset[idx]['label']

        results = [None] * len(indices)
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = {executor.submit(call_api, i, idx): i for i, idx in enumerate(indices)}
            for future in tqdm(as_completed(futures), total=len(futures)):
                i, result, label = future.result()
                results[i] = (result, label)

        preds  = [r[0]['pred'] for r in results]
        labels = [r[1] for r in results]

        records = [
            {'idx': int(idx), 'label': label, **result}
            for idx, (result, label) in zip(indices, results)
        ]
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        print(f'Results saved to {out_path}')

    acc = sum(p == g for p, g in zip(preds, labels)) / len(labels)
    print(f'\nJudgement Test Accuracy: {acc:.2f} ({int(acc * len(labels))}/{len(labels)})')
