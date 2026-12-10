"""The comparison archive must not replace local files or install corrupt data."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_baseline as baseline


class BaselineDownloadTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "project"
        self.root.mkdir()
        self.archive = Path(temp.name) / "baseline.zip"
        entries = []
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name in sorted(baseline.NAMES):
                content = ("verified " + name).encode()
                member = f"{baseline.PREFIX}/{name}"
                archive.writestr(member, content)
                entries.append({"member": member, "path": "checkpoints/" + member,
                                "bytes": len(content),
                                "sha256": hashlib.sha256(content).hexdigest()})
        self.doc = {"url": baseline.RELEASE_URL, "bytes": self.archive.stat().st_size,
                    "sha256": hashlib.sha256(self.archive.read_bytes()).hexdigest(),
                    "files": entries}

    def test_install_and_verified_skip_without_network(self):
        self.assertEqual(baseline.install(self.root, self.doc, self.archive), 4)
        with patch.object(baseline.urllib.request, "urlopen", side_effect=AssertionError("network")):
            self.assertEqual(baseline.install(self.root, self.doc), 0)

    def test_corrupt_archive_installs_nothing(self):
        self.archive.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "archive size/SHA-256 mismatch"):
            baseline.install(self.root, self.doc, self.archive)
        self.assertFalse((self.root / "checkpoints").exists())

    def test_corrupt_last_member_installs_nothing(self):
        self.doc["files"][-1]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "member SHA-256 mismatch"):
            baseline.install(self.root, self.doc, self.archive)
        self.assertFalse((self.root / "checkpoints").exists())

    def test_existing_local_model_is_preserved(self):
        target = self.root / self.doc["files"][0]["path"]
        target.parent.mkdir(parents=True)
        target.write_bytes(b"my checkpoint")
        with self.assertRaisesRegex(ValueError, "not overwritten"):
            baseline.install(self.root, self.doc, self.archive)
        self.assertEqual(target.read_bytes(), b"my checkpoint")

    def test_manifest_rejects_outside_destination(self):
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(self.doc))
        self.assertEqual(baseline.load_manifest(manifest), self.doc)
        self.doc["files"][0]["path"] = "../../outside.pt"
        manifest.write_text(json.dumps(self.doc))
        with self.assertRaisesRegex(ValueError, "destination"):
            baseline.load_manifest(manifest)


if __name__ == "__main__":
    unittest.main()
