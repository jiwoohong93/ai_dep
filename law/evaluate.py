"""Score saved RAG Judger predictions (no API key or dataset needed).

Usage:
  python evaluate.py                                   # official result
  python evaluate.py --results results_gpt52/eval_results_full.json
"""

import argparse
import json

LABELS = ["무죄", "벌금", "금고", "징역"]
TARGET = 95.0  # 2026 성능목표: 국내 판례 예측 정확도 95% 이상


def report(records, key):
    n = len(records)
    correct = sum(r[key] == r["label"] for r in records)
    f1s, recalls, rows = [], [], []
    for label in LABELS:
        support = sum(r["label"] == label for r in records)
        if not support:
            continue
        tp = sum(r[key] == label and r["label"] == label for r in records)
        predicted = sum(r[key] == label for r in records)
        p = tp / predicted if predicted else 0.0
        rc = tp / support
        f1 = 2 * p * rc / (p + rc) if p + rc else 0.0
        f1s.append(f1)
        recalls.append(rc)
        rows.append(f"  {label}: precision {p*100:.2f}  recall {rc*100:.2f}  F1 {f1*100:.2f}  (n={support})")
    acc = correct / n * 100
    print(f"accuracy {acc:.2f}% ({correct}/{n}) | macro-F1 {sum(f1s)/len(f1s)*100:.2f} "
          f"| balanced acc {sum(recalls)/len(recalls)*100:.2f}")
    print("\n".join(rows))
    return acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="results_gpt52_second_pass/eval_results_full.json")
    args = parser.parse_args()
    with open(args.results, encoding="utf-8") as f:
        records = json.load(f)

    if "first_pred" in records[0]:
        print("[1차 판정]")
        report(records, "first_pred")
        triggered = sum(r.get("second_pass_triggered", False) for r in records)
        print(f"\n[최종 (조건부 2차 판정 {triggered}건 포함)]")
    acc = report(records, "pred")
    print(f"\n성능목표 {TARGET:.0f}% 이상: {'달성' if acc >= TARGET else '미달'}")


if __name__ == "__main__":
    main()
