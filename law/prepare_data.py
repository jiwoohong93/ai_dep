"""
Prepare assault (폭행) dataset from lbox/lbox_open.

Filters:
  - casename == '폭행' (skipped with --all-cases)
  - label text is non-empty and one of: 금고, 벌금, 징역, 무죄

Output: data/lbox_assault_dataset.json
  {
    "train": [{"id": ..., "facts": ..., "reason": ..., "label": ...}, ...],
    "test":  [...]
  }

Usage:
  python prepare_data.py
  python prepare_data.py --output data/lbox_assault_dataset.json
  python prepare_data.py --splits valid,test2 --output data/lbox_assault_additional.json

  # 검색 풀(retrieval pool): 죄명 제한 없이 train 전체 (8,272건)
  python prepare_data.py --all-cases --splits train --output data/lbox_retrieval_pools.json
"""

import json
import os
import argparse
from datasets import load_dataset

VALID_LABELS = {'금고', '벌금', '징역', '무죄'}


def extract_label(label_dict: dict):
    text = label_dict.get('text', '').strip()
    for label in VALID_LABELS:
        if text.startswith(label):
            return label
    return None


def prepare(output_path: str = 'data/lbox_assault_dataset.json', splits=('train', 'test'),
            all_cases: bool = False):
    print("Loading lbox/lbox_open ljp_criminal ...")
    ds = load_dataset('lbox/lbox_open', 'ljp_criminal')

    result = {}
    for split in splits:
        if split not in ds:
            raise ValueError(f'Unknown split: {split}. Available splits: {list(ds.keys())}')
        items = []
        skipped_label = 0
        skipped_case  = 0
        for d in ds[split]:
            if not all_cases and d['casename'] != '폭행':
                skipped_case += 1
                continue
            label = extract_label(d['label'])
            if label is None:
                skipped_label += 1
                continue
            items.append({
                'id':     d['id'],
                'facts':  d['facts'],
                'reason': d['reason'],
                'label':  label,
            })
        result[split] = items
        print(f"  {split}: {len(items)}건 (casename 제외 {skipped_case}, label 없음 {skipped_label})")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Saved to {output_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=str, default='data/lbox_assault_dataset.json')
    parser.add_argument('--splits', type=str, default='train,test',
                        help='Comma-separated source splits (default: train,test)')
    parser.add_argument('--all-cases', action='store_true',
                        help='Keep every casename (used to build the retrieval pool)')
    args = parser.parse_args()
    prepare(args.output, tuple(s.strip() for s in args.splits.split(',') if s.strip()),
            all_cases=args.all_cases)
