"""Restore the released lambda=0 comparison model, verifying archive and file hashes."""

import argparse
import json
from pathlib import Path
import tempfile
import urllib.request
import zipfile

from download_data import sha256_file, _write_missing_atomically
from download_weights import destination, matches, missing_entries

ROOT = Path(__file__).resolve().parents[1]
RELEASE_URL = "https://github.com/thdwpfl/dee-mc/releases/download/maf-checkpoints-20261202/DEE-MC-baseline-lambda0.zip"
PREFIX = "DEE-MC-baseline-lambda0"
NAMES = {"config.json", "models/model_001.pt", "models/model_002.pt", "models/mf_model.pt"}


def load_manifest(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if doc["url"] != RELEASE_URL:
        raise ValueError("Unexpected baseline release URL")
    entries = doc["files"]
    if len(entries) != len(NAMES) or {e["member"] for e in entries} != {f"{PREFIX}/{n}" for n in NAMES}:
        raise ValueError("Unexpected baseline archive members")
    for e in entries:
        if e["path"] != "checkpoints/" + e["member"]:
            raise ValueError("Unexpected baseline destination")
    for e in [doc, *entries]:
        if not isinstance(e["bytes"], int) or not 0 < e["bytes"] <= 100 * 1024**2:
            raise ValueError("Invalid baseline file size")
        if len(e["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in e["sha256"]):
            raise ValueError("Invalid baseline SHA-256")
    return doc


def install(root, doc, archive=None):
    pending = missing_entries(root, doc["files"])
    if not pending:
        return 0
    with tempfile.TemporaryDirectory(prefix="dee_mc_baseline_") as temp:
        archive = Path(archive) if archive is not None else Path(temp) / "baseline.zip"
        if not archive.exists():
            request = urllib.request.Request(doc["url"], headers={"User-Agent": "DEE-MC/1.0"})
            print("Downloading lambda=0 checkpoints", flush=True)
            with urllib.request.urlopen(request, timeout=60) as response, archive.open("wb") as output:
                size = 0
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > doc["bytes"]:
                        raise ValueError("Oversized baseline archive")
                    output.write(chunk)
        if not matches(archive, doc):
            raise ValueError("Baseline archive size/SHA-256 mismatch")
        verified = []
        with zipfile.ZipFile(archive) as z:
            for i, entry in enumerate(pending):
                info = z.getinfo(entry["member"])
                if info.file_size != entry["bytes"]:
                    raise ValueError("Baseline member size mismatch")
                # Only explicitly named members are read; no archive paths are extracted.
                source = Path(temp) / f"verified_{i}"
                source.write_bytes(z.read(info))
                if not matches(source, entry):
                    raise ValueError("Baseline member SHA-256 mismatch")
                verified.append((entry, source))
        for entry, source in verified:
            target = destination(root, entry)
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_missing_atomically(target, source.read_bytes(), entry["sha256"])
    return len(pending)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, help="Use an already downloaded baseline ZIP")
    a = p.parse_args()
    if a.archive is not None and not a.archive.is_file():
        p.error("The supplied archive does not exist")
    count = install(ROOT, load_manifest(ROOT / "baseline_weights.json"), a.archive)
    print(f"Baseline config and checkpoints verified; installed {count} file(s).")


if __name__ == "__main__":
    main()
