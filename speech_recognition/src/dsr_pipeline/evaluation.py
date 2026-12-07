"""Score labeled predictions separately from inference using canonical normalization.

This is a single-reference WER/CER evaluator, not the official SAPC2 scorer.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from .policy import normalize
from .runner import write_json


def read_texts(path, text_column=None, reference=False, id_column=None):
    path = Path(path)
    if path.suffix.lower() == ".jsonl":
        with path.open(encoding="utf-8-sig") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
    else:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError(f"Empty text table: {path}")
    if not isinstance(rows[0], dict):
        raise ValueError(f"Rows must be objects: {path}")
    aliases = ("norm_text_without_disfluency", "text", "reference", "transcript") if reference else ("raw_hypos", "prediction", "hypothesis", "text")
    selected = text_column or next((name for name in aliases if name in rows[0]), None)
    selected_id = id_column or next((name for name in ("id", "sap_id") if name in rows[0]), None)
    if selected is None or selected_id is None:
        raise ValueError(f"Cannot identify ID/text columns in {path}; set the column options explicitly")
    result = {}
    for number, row in enumerate(rows, 1):
        if not isinstance(row, dict) or selected not in row or selected_id not in row:
            raise ValueError(f"Missing column in {path}, row {number}")
        raw_id = row[selected_id]
        ident = "" if raw_id is None else str(raw_id).strip()
        if not ident or ident in result:
            raise ValueError(f"Missing/duplicate ID in {path}, row {number}: {ident!r}")
        text = row[selected]
        if not isinstance(text, str):
            raise ValueError(f"Text must be a string (empty strings are allowed): {path}, ID {ident}")
        result[ident] = text
    return result, selected


def edit_counts(reference, hypothesis):
    """Levenshtein counts with substitution, deletion, insertion tie order."""
    # State: errors, substitutions, deletions, insertions, hits.
    previous = [(index, 0, 0, index, 0) for index in range(len(hypothesis) + 1)]
    for index, ref in enumerate(reference, 1):
        current = [(index, 0, index, 0, 0)]
        for column, hyp in enumerate(hypothesis, 1):
            diagonal = previous[column - 1]
            if ref == hyp:
                current.append((*diagonal[:4], diagonal[4] + 1))
            else:
                deletion, insertion = previous[column], current[-1]
                candidates = [
                    (diagonal[0] + 1, diagonal[1] + 1, *diagonal[2:]),
                    (deletion[0] + 1, deletion[1], deletion[2] + 1, deletion[3], deletion[4]),
                    (insertion[0] + 1, insertion[1], insertion[2], insertion[3] + 1, insertion[4]),
                ]
                current.append(min(candidates, key=lambda value: value[0]))
        previous = current
    errors, substitutions, deletions, insertions, hits = previous[-1]
    return dict(errors=errors, substitutions=substitutions, deletions=deletions,
                insertions=insertions, hits=hits, reference_units=len(reference))


def aggregate(rows, key):
    counts = {name: sum(row[key][name] for row in rows) for name in
              ("errors", "substitutions", "deletions", "insertions", "hits", "reference_units")}
    nonempty = [row[key] for row in rows if row[key]["reference_units"] > 0]
    empty = [row[key] for row in rows if row[key]["reference_units"] == 0]
    # With no reference units at all, an error rate has no denominator.
    corpus = counts["errors"] / counts["reference_units"] if counts["reference_units"] else None
    macro = sum(row["errors"] / row["reference_units"] for row in nonempty) / len(nonempty) if nonempty else None
    return dict(corpus_error_rate=corpus, macro_error_rate=macro, counts=counts,
                macro_population=len(nonempty), empty_reference_count=len(empty),
                empty_reference_insertions=sum(row["insertions"] for row in empty))


def score(predictions, references):
    missing, extra = set(references) - set(predictions), set(predictions) - set(references)
    if missing or extra:
        raise ValueError(f"Prediction/reference IDs differ: missing={len(missing)} {sorted(missing)[:5]}, extra={len(extra)} {sorted(extra)[:5]}")
    if not references:
        raise ValueError("Cannot score an empty population")
    rows = []
    for ident, reference in references.items():
        ref, hyp = normalize(reference), normalize(predictions[ident])
        rows.append(dict(id=ident, normalized_reference=ref, normalized_hypothesis=hyp,
                         word=edit_counts(ref.split(), hyp.split()),
                         character=edit_counts(ref.replace(" ", ""), hyp.replace(" ", ""))))
    report = dict(population=len(rows), word=aggregate(rows, "word"), character=aggregate(rows, "character"),
                  normalization="Lowercase; delete ASCII punctuation and ，。！？；：（）【】; collapse whitespace.",
                  cer_spaces="Spaces excluded after canonical normalization.",
                  empty_reference_policy="Count all insertions in corpus totals; exclude zero-denominator utterances from macro averages. A zero total denominator yields null.",
                  metric_note="Rates are fractions, not percentages; WER/CER are not clipped. This is single-reference scoring, not the official SAPC2 metric.")
    return report, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--references", required=True)
    parser.add_argument("--output", required=True, help="JSON report path")
    parser.add_argument("--prediction-column")
    parser.add_argument("--reference-column")
    parser.add_argument("--id-column", help="ID column shared by both inputs (default: id or sap_id)")
    parser.add_argument("--details", help="Optional per-utterance JSONL path")
    args = parser.parse_args(argv)
    predictions, prediction_column = read_texts(args.predictions, args.prediction_column, id_column=args.id_column)
    references, reference_column = read_texts(args.references, args.reference_column, reference=True, id_column=args.id_column)
    report, rows = score(predictions, references)
    report.update(predictions=str(Path(args.predictions).resolve()), references=str(Path(args.references).resolve()),
                  prediction_column=prediction_column, reference_column=reference_column)
    output = Path(args.output).resolve()
    details = Path(args.details).resolve() if args.details else None
    if details == output:
        raise ValueError("--details and --output must be different paths")
    sources = {Path(args.predictions).resolve(), Path(args.references).resolve()}
    if output in sources or details in sources:
        raise ValueError("Scoring outputs must not overwrite prediction/reference inputs")
    output.parent.mkdir(parents=True, exist_ok=True)
    write_json(output, report)
    if details is not None:
        details.parent.mkdir(parents=True, exist_ok=True)
        temporary = details.with_name(details.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        temporary.replace(details)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


if __name__ == "__main__":
    main()
