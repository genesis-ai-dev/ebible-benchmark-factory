import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "seal_gold_corruption_cells.py"


def _load():
    spec = importlib.util.spec_from_file_location("seal_gold_corruption_cells", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TrainSubsetTests(unittest.TestCase):
    def test_keeps_every_stratum_and_halves(self):
        seal = _load()
        verses = [
            {"verse_id": f"{name} {i}", "stratum": name}
            for name in ("gospels", "acts", "pauline", "general_epistles", "revelation")
            for i in range(12)
        ]
        practice = [row["verse_id"] for row in verses]
        train = seal.train_subset(practice, verses, 20260820)
        by = {}
        for row in verses:
            if row["verse_id"] in set(train):
                by.setdefault(row["stratum"], 0)
                by[row["stratum"]] += 1
        self.assertEqual(len(train), 30)
        self.assertEqual(by, {name: 6 for name in by})
        self.assertEqual(train, seal.train_subset(practice, verses, 20260820))
