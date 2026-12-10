"""Offline regression checks for verified, non-overwriting dataset installation."""

import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest
import zipfile


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
SPEC = importlib.util.spec_from_file_location("download_data", SCRIPT)
download = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(download)


class DownloadDataTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.destination = self.root / "data"
        self.archive = self.root / "ml-1m.zip"
        self.payloads = {
            "movielens_1m_dataset.dat": b"1::2::5::123\n",
            "users.dat": b"1::F::18::4::00000\n",
            "movies.dat": b"2::A Movie (2000)::Drama\n",
        }
        self.hashes = {name: hashlib.sha256(data).hexdigest() for name, data in self.payloads.items()}

    def make_archive(self, changes=None, extras=None, omit=()):
        payloads = dict(self.payloads)
        payloads.update(changes or {})
        with zipfile.ZipFile(self.archive, "w") as archive:
            for name, member in download.ARCHIVE_MEMBERS.items():
                if name not in omit:
                    archive.writestr(member, payloads[name])
            for member, data in (extras or {}).items():
                archive.writestr(member, data)

    def test_installs_only_selected_members_and_renames_ratings(self):
        self.make_archive(extras={"../../escaped.txt": b"do not extract", "ml-1m/README": b"reference"})
        installed = download.install_archive(self.archive, self.destination, self.hashes)
        self.assertEqual(set(installed), set(self.payloads))
        self.assertEqual({path.name for path in self.destination.iterdir()}, set(self.payloads))
        for name, payload in self.payloads.items():
            self.assertEqual((self.destination / name).read_bytes(), payload)
        self.assertFalse((self.root / "escaped.txt").exists())

    def test_bad_hash_does_not_install_even_preceding_good_members(self):
        self.make_archive(changes={"movies.dat": b"changed after the other two valid members"})
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            download.install_archive(self.archive, self.destination, self.hashes)
        self.assertFalse(self.destination.exists())

    def test_existing_mismatch_is_preserved_and_blocks_missing_files(self):
        self.make_archive()
        self.destination.mkdir()
        existing = self.destination / "users.dat"
        existing.write_bytes(b"local data must survive")
        with self.assertRaisesRegex(ValueError, "Existing file does not match"):
            download.install_archive(self.archive, self.destination, self.hashes)
        self.assertEqual(existing.read_bytes(), b"local data must survive")
        self.assertEqual([path.name for path in self.destination.iterdir()], ["users.dat"])

    def test_matching_files_are_skipped_and_missing_files_restored(self):
        self.make_archive()
        self.destination.mkdir()
        existing = self.destination / "users.dat"
        existing.write_bytes(self.payloads["users.dat"])
        before = existing.stat().st_ino
        installed = download.install_archive(self.archive, self.destination, self.hashes)
        self.assertNotIn("users.dat", installed)
        self.assertEqual(existing.stat().st_ino, before)
        self.assertEqual(download.install_archive(self.root / "absent.zip", self.destination, self.hashes), [])

    def test_missing_required_member_is_rejected(self):
        self.make_archive(omit=("movies.dat",))
        with self.assertRaisesRegex(ValueError, "Expected exactly one archive member"):
            download.install_archive(self.archive, self.destination, self.hashes)
        self.assertFalse(self.destination.exists())

    def test_symlink_destination_is_not_followed(self):
        self.make_archive()
        self.destination.mkdir()
        external = self.root / "external.dat"
        external.write_bytes(self.payloads["users.dat"])
        (self.destination / "users.dat").symlink_to(external)
        with self.assertRaisesRegex(ValueError, "Refusing a symlink"):
            download.install_archive(self.archive, self.destination, self.hashes)
        self.assertEqual(external.read_bytes(), self.payloads["users.dat"])


if __name__ == "__main__":
    unittest.main()
