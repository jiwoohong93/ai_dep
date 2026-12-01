"""고정 테스트셋 평가.
    python evaluate.py replay --data db      # 2026 모델 (release/replay_2026)
    python evaluate.py base --data db        # 2025 모델 (release/base_2025)
    python evaluate.py 2026 --data db        # 직접 학습한 모델 (output/replay_2026/best_model)
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data_sources import LABEL_COL, LABELS, ROOT, load_config, load_test
from models import BERTDataset, collate_fn, resolve_model_path
from trainers.replay import add_body
from utils.preprocess import preprocess_titles
from utils.seed import set_random_seed


def predict(model_path, test, batch_size=32):
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path).eval()

    cfg_path = os.path.join(model_path, "replay_cfg.json")
    cfg = json.load(open(cfg_path, encoding="utf-8")) if os.path.exists(cfg_path) else {}
    if cfg.get("input") == "title_body":
        test = add_body(test, cfg.get("body_chars", 300))  # 본문이 없는 행(KLUE 등)은 제목 단독
        dataset = BERTDataset(test, "title", None, tokenizer, cfg.get("max_length", 256), "body")
    else:
        dataset = BERTDataset(test, "title", None, tokenizer, cfg.get("max_length", 128))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    probs = []
    with torch.no_grad():
        for batch in DataLoader(dataset, batch_size=batch_size, collate_fn=collate_fn):
            logits = model(**{k: v.to(device) for k, v in batch.items()}).logits
            probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
    return test, np.concatenate(probs)


def summarize(y, pred):
    return {
        "n": int(len(y)),
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, average="weighted", zero_division=0),
        "recall": recall_score(y, pred, average="weighted", zero_division=0),
        "f1": f1_score(y, pred, average="weighted", zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "class_f1": dict(zip(LABELS.values(),
                             f1_score(y, pred, average=None, labels=list(LABELS), zero_division=0).tolist())),
    }


def report(test, pred):
    y = test[LABEL_COL].values
    s = summarize(y, pred)
    s["confusion_matrix"] = confusion_matrix(y, pred, labels=list(LABELS)).tolist()
    s["by_origin"] = {o: summarize(y[m], pred[m]) for o, m in
                      ((o, (test["origin"] == o).values) for o in test["origin"].unique())}

    print("\nConfusion matrix (행: 정답, 열: 예측)")
    print("            " + "  ".join(f"{v:>5s}" for v in LABELS.values()))
    for name, row in zip(LABELS.values(), s["confusion_matrix"]):
        print(f"  {name:6s}  " + "  ".join(f"{v:6d}" for v in row))
    print(f"\nWeighted  P {s['precision']:.3f} | R {s['recall']:.3f} | F1 {s['f1']:.3f} | Acc {s['accuracy']:.3f}")
    print(f"Macro F1  {s['macro_f1']:.3f} | " + " ".join(f"{k} {v:.3f}" for k, v in s["class_f1"].items()))
    if len(s["by_origin"]) > 1:
        for o, d in s["by_origin"].items():
            print(f"  [{o}] n={d['n']} F1 {d['f1']:.3f} | " + " ".join(f"{k} {v:.3f}" for k, v in d["class_f1"].items()))
    return s


def bias_sweep(test, probs):
    y = test[LABEL_COL].values
    logit = np.log(np.clip(probs, 1e-9, 1))
    best = (f1_score(y, logit.argmax(1), average="weighted"), (0.0, 0.0))
    for b1 in np.arange(0, 2.51, 0.1):
        for b2 in np.arange(-1, 1.01, 0.1):
            f = f1_score(y, (logit + np.array([0, b1, b2])).argmax(1), average="weighted")
            if f > best[0]:
                best = (f, (round(b1, 2), round(b2, 2)))
    print(f"\n[bias sweep] 사회 +{best[1][0]}, 경제 {best[1][1]:+} -> F1 {best[0]:.4f}")
    print("  (이 bias 는 검증셋에서 정하고 테스트셋에는 한 번만 적용할 것)")


def main(args):
    set_random_seed(42)
    model_path = resolve_model_path(args.model)
    data_cfg = load_config(args.data)
    test = preprocess_titles(load_test(data_cfg))

    test, probs = predict(model_path, test)
    pred = probs.argmax(1)
    test["pred"] = pred
    test["pred_probs"] = probs.tolist()
    s = report(test, pred)
    if args.sweep:
        bias_sweep(test, probs)

    out_dir = os.path.join(ROOT, "output", "eval", f"{args.model.strip('./').replace('/', '_')}_{data_cfg['name']}")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"model": model_path, "data": data_cfg["name"], **s}, f, ensure_ascii=False, indent=2)
    if not args.no_save_pred:
        test.to_excel(os.path.join(out_dir, "predictions.xlsx"), index=False)
    print(f"\nweighted F1 {100 * s['f1']:.2f} | macro F1 {100 * s['macro_f1']:.2f} | accuracy {100 * s['accuracy']:.2f}"
          f"  -> {out_dir}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="섹션 분류 모델 평가")
    p.add_argument("model", help="base / replay (배포 모델), 실험 이름(output/replay_<exp>), 또는 모델 폴더 경로")
    p.add_argument("--data", default="db", help="데이터 설정 이름 또는 경로 (db / klue)")
    p.add_argument("--sweep", action="store_true", help="사회/경제 로짓 bias 탐색 (분석용)")
    p.add_argument("--no_save_pred", action="store_true", help="예측 결과 xlsx 저장 생략")
    main(p.parse_args())
