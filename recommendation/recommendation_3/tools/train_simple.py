import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd  # noqa: E402
from transformers import Trainer, TrainingArguments  # noqa: E402

from data_sources import LABEL_COL, ROOT, load_config, load_train_sources  # noqa: E402
from models import BERTDataset, load_tokenizer_and_model  # noqa: E402
from models.bert import resolve_checkpoint  # noqa: E402
from trainers.replay import split_val  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402
from utils.preprocess import preprocess_titles  # noqa: E402

os.environ["WANDB_MODE"] = "offline"


def main(args):
    old, new = load_train_sources(load_config(args.data))
    data = preprocess_titles(pd.concat([old, new], ignore_index=True))
    train, val = split_val(data, val_size=0.15, seed=args.seed)

    tokenizer, model = load_tokenizer_and_model(resolve_checkpoint(args.checkpoint), 3)
    assert model.config.num_labels == 3

    out_dir = os.path.join(ROOT, "output", f"replay_{args.exp}")
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=out_dir, eval_strategy="steps", save_strategy="steps", eval_steps=100, save_steps=100,
            load_best_model_at_end=True, metric_for_best_model="eval_f1", greater_is_better=True,
            learning_rate=args.lr, per_device_train_batch_size=args.bs, per_device_eval_batch_size=64,
            num_train_epochs=args.epochs, max_steps=args.max_steps, warmup_steps=0.1, weight_decay=0.01,
            lr_scheduler_type="linear", save_total_limit=2, seed=args.seed, report_to=[]),
        train_dataset=BERTDataset(train, "title", LABEL_COL, tokenizer, args.max_length),
        eval_dataset=BERTDataset(val, "title", LABEL_COL, tokenizer, args.max_length),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    best_dir = os.path.join(out_dir, "best_model")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"[simple] saved -> {best_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="old + new 단순 결합 추가 학습 (비교 실험)")
    p.add_argument("--data", default="db")
    p.add_argument("--exp", default="simple")
    p.add_argument("--checkpoint", default="base")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--bs", type=int, default=16)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
