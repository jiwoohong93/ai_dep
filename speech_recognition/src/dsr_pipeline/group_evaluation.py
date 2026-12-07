"""Reproducible two-group ASR evaluation on one fixed input population.

Group labels must be predefined in a complete metadata table, not inferred from
system predictions. All scored IDs must have exactly one group assignment.
This is single-reference corpus CER/WER, not the official SAPC2 metric.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .evaluation import aggregate, read_texts, score
from .runner import write_json


def read_groups(path, group_column="group", id_column=None):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    else:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    if not rows or not isinstance(rows[0], dict):
        raise ValueError("Group metadata must be a nonempty CSV/JSONL table")
    column = id_column or next((c for c in ("id", "sap_id") if c in rows[0]), None)
    if column is None or group_column not in rows[0]:
        raise ValueError("Metadata must contain ID and requested group columns")
    mapping = {}
    for i, row in enumerate(rows, 1):
        if not isinstance(row, dict) or column not in row or group_column not in row:
            raise ValueError(f"Invalid metadata row {i}")
        ident = str(row[column]).strip() if row[column] is not None else ""
        group = str(row[group_column]).strip() if row[group_column] is not None else ""
        if not ident or not group or ident in mapping:
            raise ValueError(f"Missing ID/group or duplicate ID in metadata row {i}")
        mapping[ident] = group
    return mapping


def group_score(predictions, references, groups):
    if set(predictions) != set(references) or set(groups) != set(references):
        raise ValueError("Prediction, reference and group metadata IDs must match exactly; no silent exclusions")
    labels = sorted(set(groups.values()))
    if len(labels) != 2:
        raise ValueError(f"Exactly two predefined groups required; found {len(labels)}: {labels}")
    total, rows = score(predictions, references)
    by_id = {r["id"]: r for r in rows}
    results = {}
    for label in labels:
        subset = [by_id[i] for i in references if groups[i] == label]
        results[label] = {
            "n_utterances": len(subset),
            "word": aggregate(subset, "word"),
            "character": aggregate(subset, "character"),
        }
    a, b = (results[g]["character"]["corpus_error_rate"] for g in labels)
    if a is None or b is None:
        raise ValueError("Cannot calculate CER disparity: a group has no reference characters")
    return {
        "overall": total,
        "group_definition": "Provided in a separate, pre-specified metadata file; exactly two groups.",
        "groups": results,
        "comparison": {
            "labels": labels,
            "corpus_cer_disparity_pp": 100 * abs(a - b),
            "recognition_rate_definition": "100 * (1 - corpus CER); may be negative when CER > 100%",
            "thresholds": {"overall_cer_percent_max": 33, "group_gap_pp_max": 8},
            "overall_cer_percent": 100 * total["character"]["corpus_error_rate"],
            "both_targets_met": 100 * total["character"]["corpus_error_rate"] <= 33 and 100 * abs(a - b) <= 8,
        },
        "cautions": [
            "This is not the official SAPC2 two-reference clipped metric.",
            "Single-reference; canonical normalization and spaces excluded as documented in overall.normalization.",
            "The required model/checkpoint/config identity must be documented separately for the predictions file.",
            "Exactly two population groups; different group constructions are not interchangeable.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--metadata", required=True)
    parser.add_argument("--group-column", default="group")
    parser.add_argument("--id-column")
    parser.add_argument("--prediction-column")
    parser.add_argument("--reference-column")
    parser.add_argument("--baseline-predictions", help="Optional source ASR predictions on exactly the same IDs")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    predictions, _ = read_texts(args.predictions, args.prediction_column, id_column=args.id_column)
    references, _ = read_texts(args.references, args.reference_column, reference=True, id_column=args.id_column)
    groups = read_groups(args.metadata, args.group_column, id_column=args.id_column)
    report = {"candidate": group_score(predictions, references, groups)}
    if args.baseline_predictions:
        baseline, _ = read_texts(args.baseline_predictions, args.prediction_column, id_column=args.id_column)
        report["source_baseline"] = group_score(baseline, references, groups)
    report["inputs"] = {k: str(Path(v).resolve()) for k, v in {
        "predictions": args.predictions, "references": args.references, "metadata": args.metadata,
        **({"baseline_predictions": args.baseline_predictions} if args.baseline_predictions else {}),
    }.items()}
    report["group_column"] = args.group_column
    output = Path(args.output).resolve()
    if output in (Path(path).resolve() for path in report["inputs"].values()):
        raise ValueError("Report output must not overwrite an input file")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    main()
