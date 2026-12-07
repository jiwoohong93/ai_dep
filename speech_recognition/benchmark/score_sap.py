"""Score the four-etiology SAP development cohort using the KAIST single-reference protocol."""

import argparse
import csv
import hashlib
import io
import json
import string
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from fractions import Fraction
from pathlib import Path

GROUPS = {
    "ALS + Cerebral Palsy": ("ALS", "Cerebral Palsy"),
    "Down Syndrome": ("Down Syndrome",),
    "Stroke": ("Stroke",),
}
DIAGNOSES = tuple(diagnosis for group in GROUPS.values() for diagnosis in group)
KNOWN_LABELS = {*DIAGNOSES, "Parkinson's Disease"}
MISSING = {"", "unknown", "n/a", "na", "none", "nan", "null", "unspecified", "not available"}
PUNCTUATION = str.maketrans("", "", string.punctuation + "，。！？；：（）【】")
COUNT_FIELDS = ("speakers", "utterances", "reference_words", "reference_chars",
                "source_word_edits", "source_char_edits", "selective_word_edits", "selective_char_edits")
# Sorted utterance ID, speaker, choice, reference words, and both branches' word edit counts.
PAPER_ROUTING_SHA256 = "ad117cce0fe70b1f81a94a5b2aa72eeb437a47ce3a2f0f0c7aba3fdee7bb0b33"


def csv_rows(path, required):
    if path is None:
        readme = Path(__file__).with_name("README.md").read_text(encoding="utf-8")
        marker = "<!-- published-counts -->\n```csv\n"
        start = readme.index(marker) + len(marker)
        stream = io.StringIO(readme[start:readme.index("\n```", start)])
    elif path == "-":
        stream = nullcontext(sys.stdin)
    else:
        stream = open(path, encoding="utf-8-sig", newline="")
    with stream as handle:
        reader = csv.DictReader(handle)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or set(required) - set(names):
            raise ValueError(f"{path}: expected unique headers including {', '.join(required)}")
        for row in reader:
            if None in row or any(row[key] is None for key in required):
                raise ValueError(f"{path}: malformed row at line {reader.line_num}")
            yield row


def index_rows(path, id_field, fields):
    rows = {}
    for row in csv_rows(path, (id_field, *fields)):
        ident = row[id_field]
        if not ident.strip() or ident in rows:
            raise ValueError(f"{path}: blank or duplicate {id_field} {ident!r}")
        rows[ident] = row
    return rows


def distance(left, right):
    if left == right:
        return 0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1]


def normalize(text):
    return " ".join(text.lower().translate(PUNCTUATION).split())


def cohort(manifest):
    """The private evaluation roster defines the denominator, independently of ASR outputs."""
    splits = {}
    labels = {}
    for row in manifest.values():
        speaker = row["speaker"]
        split = row["split"]
        if not speaker.strip() or split not in ("eval", "tune"):
            raise ValueError(f"Invalid speaker or split {split!r} in manifest")
        if splits.setdefault(speaker, split) != split:
            raise ValueError("The same speaker appears in both tune and eval")
        if split == "eval":
            label = row["etiology"].strip()
            if label.casefold() in MISSING:
                continue
            if label not in KNOWN_LABELS or labels.setdefault(speaker, label) != label:
                raise ValueError(f"Unknown or conflicting etiology: {label!r}")
    eval_rows = {k: row for k, row in manifest.items() if row["split"] == "eval"}
    if any(row["speaker"] not in labels for row in eval_rows.values()):
        raise ValueError("At least one evaluation speaker has no known etiology")
    return {k: (row["speaker"], labels[row["speaker"]]) for k, row in eval_rows.items()
            if labels[row["speaker"]] in DIAGNOSES}


def score_texts(roster, transcripts):
    by_label = defaultdict(Counter)
    speakers = defaultdict(set)
    for ident, (speaker, label) in roster.items():
        ref, source, selected = transcripts(ident)
        ref = normalize(ref)
        words, chars = ref.split(), ref.replace(" ", "")
        if not words:
            raise ValueError(f"Empty normalized reference for {ident!r}")
        row = by_label[label]
        row.update(utterances=1, reference_words=len(words), reference_chars=len(chars))
        speakers[label].add(speaker)
        for system, text in (("source", source), ("selective", selected)):
            text = normalize(text)
            row[f"{system}_word_edits"] += distance(words, text.split())
            row[f"{system}_char_edits"] += distance(chars, text.replace(" ", ""))
    for label in by_label:
        by_label[label]["speakers"] = len(speakers[label])
    return by_label


def score_predictions(args):
    manifest = index_rows(args.manifest, "id", ("speaker", "etiology", "split"))
    roster = cohort(manifest)
    refs = index_rows(args.reference, "id", ("text",))
    source = index_rows(args.source, "id", ("raw_hypos",))
    selected = index_rows(args.selected, "id", ("raw_hypos",))
    if source.keys() != selected.keys() or source.keys() - manifest.keys():
        raise ValueError("Both systems must cover identical IDs present in the manifest")
    if roster.keys() - source.keys() or roster.keys() - refs.keys():
        raise ValueError("Missing prediction or reference for an eligible evaluation utterance")
    return score_texts(roster, lambda k: (refs[k]["text"], source[k]["raw_hypos"], selected[k]["raw_hypos"]))


def score_archive(args):
    routing = index_rows(args.routing, "utt_id", ("speaker", "split", "accept", "gen", "n_ref", "err_X", "err_Y"))
    sample_fields = ("speaker", "etiology", "gt_text", "source_audit_text", "recon_audit_text")
    samples = index_rows(args.per_sample, "id", sample_fields)
    manifest = {}
    digest = hashlib.sha256()
    for ident, row in sorted(routing.items()):
        split = row["split"]
        label = ""
        if split == "eval":
            if ident not in samples or row["speaker"] != samples[ident]["speaker"]:
                raise ValueError("Evaluation ID missing or speaker differs between the two archives")
            sample = samples[ident]
            label = sample["etiology"]
            if row["accept"] not in ("0", "1") or row["gen"] not in ("0", "1") or (row["accept"] == "1" and row["gen"] == "0"):
                raise ValueError(f"Invalid routing flags for {ident!r}")
            words = normalize(sample["gt_text"]).split()
            source_errors = distance(words, normalize(sample["source_audit_text"]).split())
            recon_errors = distance(words, normalize(sample["recon_audit_text"]).split())
            word_counts = (len(words), source_errors, recon_errors)
            if word_counts != tuple(int(row[k]) for k in ("n_ref", "err_X", "err_Y")):
                raise ValueError(f"Transcript word counts disagree with routing export for {ident!r}")
            fields = (ident, row["speaker"], row["accept"], *word_counts)
            digest.update(("\t".join(map(str, fields)) + "\n").encode())
        manifest[ident] = {"speaker": row["speaker"], "split": split, "etiology": label}
    if digest.hexdigest() != PAPER_ROUTING_SHA256:
        raise ValueError("Evaluation IDs, speakers, routing or word edits differ from the frozen archive")
    roster = cohort(manifest)

    def transcripts(ident):
        sample = samples[ident]
        final = "recon_audit_text" if routing[ident]["accept"] == "1" else "source_audit_text"
        return sample["gt_text"], sample["source_audit_text"], sample[final]

    return score_texts(roster, transcripts)


def read_counts(args):
    by_label = {}
    for row in csv_rows(args.csv, ("etiology", *COUNT_FIELDS)):
        if row.get("scope") == "overall":
            continue
        label = row["etiology"]
        if label not in KNOWN_LABELS or label in by_label:
            raise ValueError(f"Unknown or duplicate etiology: {label!r}")
        counts = Counter({key: int(row[key]) for key in COUNT_FIELDS})
        if min(counts.values()) < 0 or not all(counts[k] for k in COUNT_FIELDS[:4]):
            raise ValueError(f"Invalid counts for {label}")
        by_label[label] = counts
    return {k: v for k, v in by_label.items() if k in DIAGNOSES}


def report(counts):
    if set(counts) != set(DIAGNOSES):
        raise ValueError("The benchmark requires data for all four eligible etiologies")
    overall = sum(counts.values(), Counter())
    groups = {name: sum((counts[label] for label in labels), Counter()) for name, labels in GROUPS.items()}

    def rates(row, system):
        return {metric: Fraction(100 * row[f"{system}_{unit}_edits"], row[f"reference_{unit}s"])
                for metric, unit in (("cer_percent", "char"), ("wer_percent", "word"))}

    def gap(table):
        cers = [row["cer_percent"] for row in table.values()]
        return max(cers) - min(cers)

    result = {"speakers": overall["speakers"], "utterances": overall["utterances"],
              "pooled_counts": {key: overall[key] for key in COUNT_FIELDS}}
    for system in ("source", "selective"):
        all_rates = rates(overall, system)
        grouped = {name: rates(row, system) for name, row in groups.items()}
        single = {label: rates(counts[label], system) for label in DIAGNOSES}

        result[system] = {
            "pooled": all_rates, "three_groups": grouped, "three_group_gap_pp": gap(grouped),
            "etiologies": single, "four_etiology_gap_pp": gap(single),
            "meets_33_and_8_on_three_groups": all_rates["cer_percent"] <= 33 and gap(grouped) <= 8,
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    totals = modes.add_parser("counts", help="Recalculate metrics from aggregate edit counts")
    totals.add_argument("csv", nargs="?", help="Group counts CSV, or - for stdin. Default: the published README counts")
    totals.set_defaults(run=read_counts)
    archive = modes.add_parser("archive", help="Re-score the frozen private routing and ASR transcript archives")
    archive.add_argument("--per-sample", required=True)
    archive.add_argument("--routing", required=True)
    archive.set_defaults(run=score_archive)
    preds = modes.add_parser("predictions", help="Score two systems on the same private roster")
    for flag in ("manifest", "reference", "source", "selected"):
        preds.add_argument(f"--{flag}", required=True)
    preds.set_defaults(run=score_predictions)
    args = parser.parse_args()
    provenance = {"counts": "Recalculated from aggregated counts",
                  "archive": "Re-scored frozen archive transcripts and verified routing fingerprint",
                  "predictions": "Scored supplied reference and prediction transcripts"}
    print(json.dumps({"input_mode": args.mode, "calculation": provenance[args.mode], **report(args.run(args))},
                     ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, csv.Error) as exc:
        sys.exit(str(exc))
