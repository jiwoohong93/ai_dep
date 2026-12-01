import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.model_selection import train_test_split  # noqa: E402
from transformers import EarlyStoppingCallback, Trainer, TrainingArguments, set_seed  # noqa: E402

from data_sources import LABEL_COL, ROOT, load_config, load_train_sources  # noqa: E402
from models import BERTDataset, load_tokenizer_and_model  # noqa: E402
from models.bert import resolve_checkpoint  # noqa: E402
from utils.metrics import compute_metrics  # noqa: E402
from utils.preprocess import preprocess_titles  # noqa: E402
from utils.seed import set_random_seed  # noqa: E402

os.environ["WANDB_MODE"] = "offline"


def training_args(output_dir, lr, bs, epochs, wd, seed=None, max_steps=-1):
    return TrainingArguments(
        output_dir=output_dir,
        eval_strategy="steps", save_strategy="steps", eval_steps=100, save_steps=100,
        load_best_model_at_end=True, metric_for_best_model="accuracy", greater_is_better=True,
        learning_rate=lr, per_device_train_batch_size=bs, per_device_eval_batch_size=bs,
        num_train_epochs=epochs, max_steps=max_steps, weight_decay=wd, save_total_limit=2,
        report_to=[], **({"seed": seed} if seed is not None else {}),
    )


def hp_search(data_train, data_val, model_init, output_dir, n_trials=3):
    import optuna

    def objective(trial):
        lr = trial.suggest_float("learning_rate", 1e-5, 1e-2, log=True)
        bs = trial.suggest_int("batch_size", 8, 32, step=8)
        wd = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
        trainer = Trainer(model_init=model_init, args=training_args(output_dir, lr, bs, 10, wd),
                          train_dataset=data_train, eval_dataset=data_val, compute_metrics=compute_metrics,
                          callbacks=[EarlyStoppingCallback(early_stopping_patience=3)])
        trainer.train()
        return trainer.evaluate()["eval_accuracy"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    print(f"[finetune] best trial #{study.best_trial.number}: {study.best_trial.params} acc={study.best_trial.value:.4f}")
    return study.best_trial.params


def main(args):
    set_random_seed(args.seed)
    set_seed(args.seed)
    old, new = load_train_sources(load_config(args.data), sample_new=False)
    data = preprocess_titles(old if args.part == "old" else new)
    train_df, val_df = train_test_split(data, test_size=0.2, random_state=args.seed, stratify=data[LABEL_COL])

    checkpoint = resolve_checkpoint(args.checkpoint)
    tokenizer, _ = load_tokenizer_and_model(checkpoint, 3)
    data_train = BERTDataset(train_df, "title", LABEL_COL, tokenizer)
    data_val = BERTDataset(val_df, "title", LABEL_COL, tokenizer)

    def model_init():
        return load_tokenizer_and_model(checkpoint, 3)[1]

    output_dir = os.path.join(ROOT, "output", args.out or f"finetune_{args.part}")
    lr, bs, wd = args.lr, args.bs, args.wd
    if args.hp_search:
        best = hp_search(data_train, data_val, model_init, output_dir)
        lr, bs, wd = best["learning_rate"], best["batch_size"], best.get("weight_decay", 0.0)

    trainer = Trainer(model_init=model_init,
                      args=training_args(output_dir, lr, bs, args.epochs, wd, args.seed, args.max_steps),
                      train_dataset=data_train, eval_dataset=data_val, compute_metrics=compute_metrics)
    trainer.train()

    best_dir = os.path.join(output_dir, "best_model")
    os.makedirs(best_dir, exist_ok=True)
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    trainer.state.save_to_json(os.path.join(best_dir, "trainer_state.json"))
    print(f"[finetune] saved -> {best_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="한 시기 데이터만으로 학습")
    p.add_argument("--data", default="db")
    p.add_argument("--part", choices=["old", "new"], default="new")
    p.add_argument("--checkpoint", default="base", help="base / 모델 경로 / HF 모델 id")
    p.add_argument("--out", default=None, help="결과 폴더 이름 (기본: finetune_<part>)")
    p.add_argument("--hp_search", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--lr", type=float, default=2e-5, help="--no_hp_search 일 때 사용")
    p.add_argument("--bs", type=int, default=32, help="--no_hp_search 일 때 사용")
    p.add_argument("--wd", type=float, default=0.01, help="--no_hp_search 일 때 사용")
    p.add_argument("--epochs", type=float, default=10)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--seed", type=int, default=42)
    main(p.parse_args())
