"""The benchmark registry must cover every benchmark directory, offline."""
from __future__ import annotations

import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
STATUSES = {"confirmed", "promising", "unresolved", "rejected", "descriptive", "template", "blocked"}


class RegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = yaml.safe_load((ROOT / "benchmarks" / "registry.yaml").read_text())
        cls.entries = cls.registry["benchmarks"]

    def test_every_directory_is_registered_once(self) -> None:
        directories = {
            path.name
            for path in (ROOT / "benchmarks").iterdir()
            if path.is_dir() and not path.name.startswith(".")
        }
        ids = [entry["id"] for entry in self.entries]
        self.assertEqual(len(ids), len(set(ids)), "duplicate registry ids")
        self.assertEqual(directories, set(ids))

    def test_entries_are_well_formed(self) -> None:
        tracks = {track["id"] for track in self.registry["tracks"]}
        for entry in self.entries:
            with self.subTest(entry["id"]):
                self.assertIn(entry["track"], tracks)
                self.assertIn(entry["status"], STATUSES)
                self.assertTrue(entry["title"] and entry["question"])
                if "results" in entry:
                    self.assertTrue((ROOT / entry["results"]).exists())
                if "ci" in entry:
                    low, high = entry["ci"]
                    self.assertLessEqual(low, entry["effect"])
                    self.assertLessEqual(entry["effect"], high)


if __name__ == "__main__":
    unittest.main()
