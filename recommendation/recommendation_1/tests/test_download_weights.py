"""Checkpoint acquisition must reject damaged files without changing local data."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_weights as weights


class WeightDownloadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "project"
        self.source = Path(tmp.name) / "assets"
        self.root.mkdir()
        self.source.mkdir()
        self.entries = []
        for name in sorted(weights.MODEL_NAMES):
            data = (name + " checkpoint content").encode()
            (self.source / name).write_bytes(data)
            self.entries.append({"path": f"{weights.MODEL_DIR}/{name}", "asset": name,
                                 "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    def test_offline_install_and_idempotent_verified_skip(self):
        self.assertEqual(weights.install(self.root, self.entries, self.source), 3)
        with patch.object(weights, "download", side_effect=AssertionError("unnecessary download")):
            self.assertEqual(weights.install(self.root, self.entries), 0)

    def test_last_corrupt_asset_prevents_any_installation(self):
        (self.source / self.entries[-1]["asset"]).write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "mismatch"):
            weights.install(self.root, self.entries, self.source)
        self.assertFalse((self.root / weights.MODEL_DIR).exists())

    def test_existing_local_checkpoint_is_never_overwritten(self):
        path = self.root / self.entries[0]["path"]
        path.parent.mkdir(parents=True)
        path.write_bytes(b"my model")
        with self.assertRaisesRegex(ValueError, "not overwritten"):
            weights.install(self.root, self.entries, self.source)
        self.assertEqual(path.read_bytes(), b"my model")
        self.assertEqual(len(list(path.parent.iterdir())), 1)

    def test_symlink_parent_cannot_write_outside_project(self):
        (self.root / "original").symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Unsafe checkpoint path"):
            weights.install(self.root, self.entries, self.source)

    def test_manifest_cannot_redirect_download_or_change_destinations(self):
        path = self.root / "weights.json"
        doc = {"download_base": weights.DOWNLOAD_BASE, "files": self.entries}
        path.write_text(json.dumps(doc))
        self.assertEqual(weights.load_entries(path), self.entries)
        doc["files"][0]["path"] = "../../outside.pt"
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "destination"):
            weights.load_entries(path)
        doc["download_base"] = "https://example.com/"
        path.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "URL"):
            weights.load_entries(path)


if __name__ == "__main__":
    unittest.main()
