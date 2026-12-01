import os

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_sources import ROOT

RELEASED = {
    "base": "release/base_2025",
    "replay": "release/replay_2026",
}


class BERTDataset(Dataset):
    def __init__(self, dataset, sent_key, label_key, bert_tokenizer, max_length=128, pair_key=None):
        pairs = dataset[pair_key].tolist() if pair_key and pair_key in dataset else [None] * len(dataset)
        self.sentences = [
            bert_tokenizer(str(text), pair if isinstance(pair, str) and pair else None,
                           truncation="only_second" if isinstance(pair, str) and pair else True,
                           padding="max_length", max_length=max_length, return_tensors="pt")
            for text, pair in zip(dataset[sent_key].tolist(), pairs)
        ]
        self.labels = [np.int64(i) for i in dataset[label_key]] if label_key else [np.int64(0) for _ in dataset[sent_key]]
        self.mode = "train" if label_key else "test"

    def __getitem__(self, i):
        item = {key: val.squeeze() for key, val in self.sentences[i].items()}
        if self.mode == "train":
            item["labels"] = torch.tensor(self.labels[i], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)


def collate_fn(batch):
    collated = {
        "input_ids": torch.stack([item["input_ids"] for item in batch]),
        "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
    }
    if "labels" in batch[0]:
        collated["labels"] = torch.stack([item["labels"] for item in batch])
    return collated


def load_tokenizer_and_model(model_checkpoint, num_labels):
    tokenizer = AutoTokenizer.from_pretrained(model_checkpoint, use_fast=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_checkpoint, num_labels=num_labels, ignore_mismatched_sizes=True)
    return tokenizer, model


def resolve_model_path(name):
    candidates = []
    if name in RELEASED:
        candidates.append(os.path.join(ROOT, RELEASED[name]))
    candidates += [
        name,
        os.path.join(ROOT, name),
        os.path.join(ROOT, "output", name, "best_model"),
        os.path.join(ROOT, "output", f"replay_{name}", "best_model"),
    ]
    for c in candidates:
        if os.path.isfile(os.path.join(c, "config.json")):
            return c
    hint = " (sh download_weights.sh 로 배포 모델을 먼저 내려받으세요)" if name in RELEASED else ""
    raise FileNotFoundError(f"모델을 찾을 수 없음: {name}{hint}")


def resolve_checkpoint(name):
    try:
        return resolve_model_path(name)
    except FileNotFoundError:
        if name in RELEASED or os.path.exists(name):
            raise
        return name
