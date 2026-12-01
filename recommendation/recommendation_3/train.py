import argparse
import json
import os

import pandas as pd
from transformers import EarlyStoppingCallback, TrainingArguments

from data_sources import LABEL_COL, ROOT, load_config, load_train_sources
from models import BERTDataset, load_tokenizer_and_model
from models.bert import resolve_checkpoint
from trainers import WeightedTrainer
from trainers.replay import add_body, build_hard_pool, build_mixture, split_val
from utils.metrics import compute_metrics
from utils.preprocess import load_resources, preprocess_titles

os.environ["WANDB_MODE"] = "offline"


def build_train_data(cfg):
    """(train, sel_va, new_va, pair_key) 를 만든다. 모델 학습과 분리해 두어 데이터 구성만 따로 확인할 수 있다."""
    data_cfg = load_config(cfg.data)
    res = load_resources()
    old, new = load_train_sources(data_cfg)
    old, new = preprocess_titles(old, res), preprocess_titles(new, res)

    old_tr, old_va = split_val(old, cfg.val_size, cfg.seed)
    new_tr, new_va = split_val(new, cfg.val_size, cfg.seed)

    # 보조 데이터: KLUE ynat train (테스트셋의 KLUE 부분은 validation split 이라 누수 아님)
    klue_tr = klue_va = None
    if cfg.klue_ratio > 0:
        if data_cfg["source"] == "klue":
            raise ValueError("--data klue 에서는 old/new 가 이미 KLUE 이므로 --klue_ratio 0 으로 실행하세요")
        from data_sources.klue import load_klue_train
        klue_tr, klue_va = split_val(preprocess_titles(load_klue_train(), res), cfg.val_size, cfg.seed)

    # 체크포인트 선택용 val = 테스트셋과 같은 출처(old + KLUE)만 사용. new val 은 모니터링용.
    sel_va = pd.concat([old_va] + ([klue_va] if klue_va is not None else []), ignore_index=True)
    print(f"[replay] val sel n={len(sel_va)} (old {len(old_va)} / klue "
          f"{0 if klue_va is None else len(klue_va)}) | val new n={len(new_va)}")

    hard = None
    if cfg.hard_pool:
        if not os.path.exists(cfg.hard_pool):
            raise FileNotFoundError(f"hard pool 파일 없음: {cfg.hard_pool}")
        hard = preprocess_titles(pd.read_pickle(cfg.hard_pool), res)
    elif cfg.mine_hard:
        hard = build_hard_pool(old_tr, resolve_checkpoint(cfg.checkpoint), resolve_checkpoint(cfg.new_model))

    if cfg.new_only > 0:
        # 대조 실험: Replay 없이 new 데이터 n건만으로 추가 학습
        train = new_tr.sample(n=min(cfg.new_only, len(new_tr)), random_state=cfg.seed).reset_index(drop=True)
        print(f"[replay] new_only n={len(train)} dist={train[LABEL_COL].value_counts().to_dict()}")
    else:
        train = build_mixture(old_tr, new_tr, ratio=tuple(cfg.ratio), hard_pool=hard,
                              hard_boost=cfg.hard_boost, balance_classes=cfg.balance, seed=cfg.seed)
    if klue_tr is not None and cfg.new_only == 0:
        n_old = int((train["origin"] == "old").sum())
        n_k = min(len(klue_tr), int(n_old * cfg.klue_ratio))
        train = pd.concat([train, klue_tr.sample(n=n_k, random_state=cfg.seed)],
                          ignore_index=True).sample(frac=1.0, random_state=cfg.seed)
        print(f"[replay] + klue {n_k} -> total {len(train)} origin={train['origin'].value_counts().to_dict()}")

    pair_key = None
    if cfg.input == "title_body":
        pair_key = "body"
        train = add_body(train, cfg.body_chars, cfg.body_drop, cfg.seed)
        sel_va, new_va = add_body(sel_va, cfg.body_chars), add_body(new_va, cfg.body_chars)
    return train, sel_va, new_va, pair_key


def run(cfg):
    train, sel_va, new_va, pair_key = build_train_data(cfg)

    tokenizer, model = load_tokenizer_and_model(resolve_checkpoint(cfg.checkpoint), 3)
    # 분류 헤드가 새로 초기화되면 기존 지식이 통째로 사라진다. 반드시 확인.
    assert model.config.num_labels == 3, "num_labels mismatch -> head re-init 위험"

    if cfg.freeze_layers > 0:
        for p in model.bert.embeddings.parameters():
            p.requires_grad = False
        for layer in model.bert.encoder.layer[:cfg.freeze_layers]:
            for p in layer.parameters():
                p.requires_grad = False
        print(f"[replay] frozen: embeddings + encoder layers 0..{cfg.freeze_layers - 1}")

    args = TrainingArguments(
        output_dir=cfg.out,
        eval_strategy="steps", save_strategy="steps",
        eval_steps=cfg.eval_steps, save_steps=cfg.eval_steps, logging_steps=50,
        load_best_model_at_end=True, greater_is_better=True,
        # old(+KLUE) val 기준으로 선택. new_only 는 기존 데이터를 보지 않도록 new val 기준
        metric_for_best_model="eval_new_f1" if cfg.new_only > 0 else "eval_sel_f1",
        learning_rate=cfg.lr,
        per_device_train_batch_size=cfg.bs, per_device_eval_batch_size=64,
        num_train_epochs=cfg.epochs, max_steps=cfg.max_steps,
        warmup_steps=cfg.warmup, weight_decay=cfg.wd,  # transformers 5.x: 1 미만 값은 비율(warmup_ratio)로 해석
        lr_scheduler_type="linear", max_grad_norm=1.0,
        save_total_limit=2, seed=cfg.seed, report_to=[],
    )

    trainer = WeightedTrainer(
        class_weights=cfg.class_weights, label_smoothing=cfg.label_smoothing,
        model=model, args=args,
        train_dataset=BERTDataset(train, "title", LABEL_COL, tokenizer, cfg.max_length, pair_key),
        eval_dataset={
            "sel": BERTDataset(sel_va, "title", LABEL_COL, tokenizer, cfg.max_length, pair_key),
            "new": BERTDataset(new_va, "title", LABEL_COL, tokenizer, cfg.max_length, pair_key),
        },
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.patience)],
    )
    trainer.train()

    out = os.path.join(cfg.out, "best_model")
    os.makedirs(out, exist_ok=True)
    trainer.save_model(out)
    tokenizer.save_pretrained(out)
    # evaluate.py 가 이 파일을 읽어 학습 때와 같은 입력 형식으로 평가한다
    with open(os.path.join(out, "replay_cfg.json"), "w", encoding="utf-8") as f:
        json.dump(vars(cfg), f, ensure_ascii=False, indent=2)
    print(f"[replay] saved -> {out}")
    return out


def collect_args(argv=None):
    p = argparse.ArgumentParser(description="Replay 추가 학습")
    p.add_argument("--config", default=None, help="실험 설정 json (configs/experiments/*.json). 명령행 인자가 우선")
    p.add_argument("--data", default="db", help="데이터 설정 이름 또는 경로 (db / klue)")
    p.add_argument("--exp", default="exp1", help="결과 폴더 이름: output/replay_<exp>/")
    p.add_argument("--checkpoint", default="base", help="시작 모델 (base = release/base_2025, 경로, HF 모델 id)")
    p.add_argument("--ratio", type=int, nargs=2, default=[1, 1], help="old : new 비율")
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--max_steps", type=int, default=-1, help=">0 이면 해당 step 만 학습")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--warmup", type=float, default=0.1)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=3)
    p.add_argument("--eval_steps", type=int, default=100)
    p.add_argument("--val_size", type=float, default=0.15)
    p.add_argument("--balance", action=argparse.BooleanOptionalAction, default=False,
                   help="old / new 각각 클래스 수를 맞춤")
    p.add_argument("--freeze_layers", type=int, default=0)
    p.add_argument("--label_smoothing", type=float, default=0.0)
    p.add_argument("--class_weights", type=float, nargs=3, default=None, help="정치 사회 경제 loss 가중치")
    p.add_argument("--hard_pool", default=None, help="미리 만든 hard pool pickle")
    p.add_argument("--hard_boost", type=int, default=2, help="hard pool 반복 횟수")
    p.add_argument("--mine_hard", action=argparse.BooleanOptionalAction, default=False,
                   help="--checkpoint 와 --new_model 로 hard pool 채굴 (끄기: --no-mine_hard)")
    p.add_argument("--new_model", default="output/finetune_new/best_model",
                   help="new 데이터 단독 추가 학습 모델 (tools/train_finetune.py 로 생성)")
    p.add_argument("--new_only", type=int, default=0, help=">0: Replay 없이 new n건만 학습 (대조 실험)")
    p.add_argument("--klue_ratio", type=float, default=0.0, help="KLUE train 수 = old 수 * ratio")
    p.add_argument("--input", choices=["title", "title_body"], default="title")
    p.add_argument("--body_chars", type=int, default=300)
    p.add_argument("--body_drop", type=float, default=0.3, help="학습 시 본문을 비우는 비율")
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--seed", type=int, default=42)

    pre, _ = p.parse_known_args(argv)
    if pre.config:
        with open(pre.config, encoding="utf-8") as f:
            p.set_defaults(**json.load(f))
    cfg = p.parse_args(argv)
    cfg.out = os.path.join(ROOT, "output", f"replay_{cfg.exp}")
    return cfg


if __name__ == "__main__":
    run(collect_args())
