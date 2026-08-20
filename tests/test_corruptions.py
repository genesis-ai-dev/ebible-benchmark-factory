import json
import tempfile
import unittest
from pathlib import Path

from ebiblebench.alignment import IBM1LexicalAligner
from ebiblebench.corpus import CorpusPair
from ebiblebench.corruptions import (
    _excluded_verse_ids,
    corrupt_char_edit,
    corrupt_name_number,
    corrupt_neighbor_graft,
    corrupt_omit,
    corrupt_wrong_verse,
    generate_corruptions,
    token_idf,
    word_spans,
)
from ebiblebench.sampling import stable_seed

FIXTURES = Path(__file__).parent / "fixtures"


class CorruptionOperatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = CorpusPair.load(
            FIXTURES / "source.txt",
            FIXTURES / "target.txt",
            FIXTURES / "vref.txt",
        )
        cls.idf = token_idf(cls.corpus.target_lines)
        cls.aligner = IBM1LexicalAligner.fit(
            list(zip(cls.corpus.source_lines, cls.corpus.target_lines)),
            iterations=6,
        )

    def test_omit_drops_one_word_and_keeps_the_rest(self):
        gold = self.corpus.record(0).target
        import random

        hit = corrupt_omit(gold, self.idf, random.Random(1))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.error_kind, "omit")
        self.assertNotEqual(hit.gold_corrupted, gold)
        self.assertEqual(len(word_spans(hit.gold_corrupted)), len(word_spans(gold)) - 1)
        self.assertIsNone(hit.donor_index)

    def test_wrong_verse_uses_another_gold(self):
        gold = self.corpus.record(0).target
        hit = corrupt_wrong_verse(self.corpus, 0, 7)
        self.assertIsNotNone(hit)
        self.assertEqual(hit.error_kind, "wrong_verse")
        self.assertEqual(hit.gold_corrupted, self.corpus.record(7).target)
        self.assertNotEqual(hit.gold_corrupted, gold)
        self.assertEqual(hit.donor_index, 7)

    def test_char_edit_changes_one_token(self):
        import random

        gold = self.corpus.record(4).target
        hit = corrupt_char_edit(gold, random.Random(3))
        self.assertIsNotNone(hit)
        self.assertEqual(hit.error_kind, "char_edit")
        self.assertNotEqual(hit.gold_corrupted, gold)
        self.assertEqual(len(word_spans(hit.gold_corrupted)), len(word_spans(gold)))

    def test_graft_inserts_a_neighbor_token(self):
        import random

        gold = self.corpus.record(0).target
        neighbor = self.corpus.record(13)
        hit = corrupt_neighbor_graft(
            gold,
            self.corpus.record(0).source,
            neighbor.target,
            neighbor.source,
            neighbor.index,
            neighbor.verse_reference,
            self.aligner,
            self.idf,
            random.Random(2),
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit.error_kind, "neighbor_graft")
        self.assertNotEqual(hit.gold_corrupted, gold)
        self.assertTrue(hit.inserted)
        self.assertIn(hit.inserted.casefold(), neighbor.target.casefold())

    def test_name_number_can_swap_a_digit(self):
        import random

        hit = corrupt_name_number(
            "El niño tenía 12 monedas.",
            "The child had 12 coins.",
            "El rey tenía 7 siervos.",
            "The king had 7 servants.",
            6,
            "TST 2:1",
            None,
            random.Random(1),
        )
        self.assertIsNotNone(hit)
        self.assertEqual(hit.error_kind, "name_number")
        self.assertEqual(hit.replaced, "12")
        self.assertEqual(hit.inserted, "7")
        self.assertIn("7", hit.gold_corrupted)


class CorruptionDatasetTests(unittest.TestCase):
    def test_generate_writes_labeled_rows_and_blocks_eval_donors(self):
        root = Path(tempfile.mkdtemp(prefix="gold-corruption-"))
        (root / "plan.yaml").write_text(
            f"""
name: gold-corruption-test
source:
  iso: eng
  file: "{FIXTURES / 'source.txt'}"
  verse_reference_file: "{FIXTURES / 'vref.txt'}"
languages:
  - code: spa
    name: Spanish
    target_file: "{FIXTURES / 'target.txt'}"
sampling:
  sample_size: 4
  seed: 7
  minimum_source_words: 3
  restrict_to_nt: false
corruption:
  error_kinds: [wrong_verse, omit, neighbor_graft, name_number, char_edit]
  aligner_sentence_cap: 30
""",
            encoding="utf-8",
        )
        summary = generate_corruptions(root)
        self.assertGreater(summary["row_count"], 0)
        self.assertIn("omit", summary["error_kinds"])
        rows = [
            json.loads(line)
            for line in (root / "data" / "corruptions" / "spa.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        self.assertTrue(rows)
        eval_indices = {row["index"] for row in rows}
        for row in rows:
            self.assertIn(row["error_kind"], {
                "wrong_verse",
                "omit",
                "neighbor_graft",
                "name_number",
                "char_edit",
            })
            self.assertNotEqual(row["gold"], row["gold_corrupted"])
            self.assertTrue(row["source"])
            if row["donor_index"] is not None:
                self.assertNotIn(row["donor_index"], eval_indices)
        with self.assertRaises(FileExistsError):
            generate_corruptions(root)
        again = generate_corruptions(root, force=True)
        self.assertEqual(again["row_count"], summary["row_count"])

    def test_sampling_seed_is_stable(self):
        self.assertEqual(stable_seed("spa", 3, "omit"), stable_seed("spa", 3, "omit"))

    def test_exclude_verse_files_are_relative_to_the_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            blocked = root / "blocked.json"
            blocked.write_text(
                json.dumps({"verses": [{"verse_id": "MAT 1:1"}, {"verse_id": "REV 1:1"}]}),
                encoding="utf-8",
            )
            ids = _excluded_verse_ids(
                {"sampling": {"exclude_verse_files": [str(blocked.name)]}},
                root,
            )
            self.assertEqual(ids, {"MAT 1:1", "REV 1:1"})
