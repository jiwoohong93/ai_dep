"""Build Qwen3-Embedding-4B embeddings for the RAG Judger (default retriever).

The released results use ``data/embeddings.npz`` from the data download
(see README).  This script regenerates an equivalent file from the prepared
JSON files.  Retrieval-pool cases are encoded as documents and test cases as
queries (``prompt_name='query'``); every vector is L2-normalized so that the
dot product used in ``rag_judger.py`` equals cosine similarity.

Text format (same for pool and test cases):
  "사실 관계: {facts}\\n판결 근거: {reason}\\n"

Note: regenerated embeddings can differ slightly from the released file
(library versions, GPU kernels), which may change a few retrieved cases.
Use the released ``embeddings.npz`` to reproduce the reported numbers.

Usage (GPU recommended, e.g. Colab T4 or better):
  pip install -r requirements_embedding.txt
  python build_embeddings_qwen.py
  python build_embeddings_qwen.py --output data/embeddings_regen.npz
"""

import argparse
import json

import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "Qwen/Qwen3-Embedding-4B"
VALID_LABELS = {"금고", "벌금", "징역", "무죄"}


def to_items(rows):
    return [
        {"text": f"사실 관계: {row['facts']}\n판결 근거: {row['reason']}\n", "label": row["label"]}
        for row in rows
        if row["label"] in VALID_LABELS
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", default="data/lbox_retrieval_pools.json")
    parser.add_argument("--data", default="data/lbox_assault_testset.json")
    parser.add_argument("--output", default="data/embeddings.npz")
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    with open(args.pool, encoding="utf-8") as f:
        train_items = to_items(json.load(f)["train"])
    with open(args.data, encoding="utf-8") as f:
        test_items = to_items(json.load(f)["test"])
    print(f"retrieval pool: {len(train_items)}, test: {len(test_items)}")

    model = SentenceTransformer(MODEL_NAME, model_kwargs={"torch_dtype": "auto"})
    encode = lambda texts, **kw: model.encode(  # noqa: E731
        texts, batch_size=args.batch_size, normalize_embeddings=True,
        show_progress_bar=True, **kw).astype(np.float32)

    train_embs = encode([x["text"] for x in train_items])
    test_embs = encode([x["text"] for x in test_items], prompt_name="query")

    np.savez(
        args.output,
        train_embs=train_embs,
        test_embs=test_embs,
        train_labels=np.array([x["label"] for x in train_items]),
        test_labels=np.array([x["label"] for x in test_items]),
        model_name=np.array(MODEL_NAME),
    )
    print(f"Saved to {args.output}: train {train_embs.shape}, test {test_embs.shape}")


if __name__ == "__main__":
    main()
