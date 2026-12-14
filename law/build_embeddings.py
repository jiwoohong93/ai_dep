"""Build KoE5 embeddings for the assault RAG evaluation.

KoE5 is trained with ``query:`` and ``passage:`` prefixes.  Test cases are
encoded as queries and retrieval-pool cases as passages, then L2-normalized so
their dot product is cosine similarity.

Usage:
  python build_embeddings.py
  python build_embeddings.py --output data/embeddings_koe5.npz
"""

import argparse
import json

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "nlpai-lab/KoE5"
BATCH_SIZE = 8
MAX_LENGTH = 512
VALID_LABELS = {"금고", "벌금", "징역", "무죄"}


def mean_pool(last_hidden_states, attention_mask):
    """Mean pooling used by multilingual-E5 / KoE5 sentence embeddings."""
    mask = attention_mask.unsqueeze(-1).expand(last_hidden_states.size()).float()
    return (last_hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


def encode(texts, tokenizer, model, device, prefix):
    all_embeddings = []
    for start in tqdm(range(0, len(texts), BATCH_SIZE), desc=f"Encoding {prefix[:-2]}"):
        batch = [prefix + text for text in texts[start:start + BATCH_SIZE]]
        encoded = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            outputs = model(**encoded)
        embeddings = mean_pool(outputs.last_hidden_state, encoded["attention_mask"])
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        all_embeddings.append(embeddings.cpu().float().numpy())
    return np.concatenate(all_embeddings, axis=0)


def build_text(item):
    return f"사실 관계: {item['facts']}\n판결 근거: {item['reason']}\n"


def to_items(rows):
    return [
        {"text": build_text(row), "label": row["label"]}
        for row in rows
        if row["label"] in VALID_LABELS
    ]


def build_embeddings(pool_path, test_path, output_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {MODEL_NAME} on {device} ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)
    model.eval()

    with open(pool_path, encoding="utf-8") as f:
        pool_data = json.load(f)
    with open(test_path, encoding="utf-8") as f:
        test_data = json.load(f)

    train_items = to_items(pool_data["train"])
    test_items = to_items(test_data["test"])
    print(f"  retrieval pool: {len(train_items)}, test: {len(test_items)}")

    train_embs = encode([item["text"] for item in train_items], tokenizer, model, device, "passage: ")
    test_embs = encode([item["text"] for item in test_items], tokenizer, model, device, "query: ")

    np.savez(
        output_path,
        train_embs=train_embs,
        test_embs=test_embs,
        train_labels=np.array([item["label"] for item in train_items]),
        test_labels=np.array([item["label"] for item in test_items]),
        model_name=np.array(MODEL_NAME),
    )
    print(f"Saved to {output_path}")
    print(f"  train_embs: {train_embs.shape}, test_embs: {test_embs.shape}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="data/lbox_retrieval_pools.json")
    parser.add_argument("--data", default="data/lbox_assault_testset.json")
    parser.add_argument("--output", default="data/embeddings_koe5.npz")
    args = parser.parse_args()
    build_embeddings(args.pool, args.data, args.output)
