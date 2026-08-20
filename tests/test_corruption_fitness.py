import unittest

from ebiblebench.corruption_fitness import (
    Item,
    ProjectMemory,
    accuracy,
    evaluate,
    evaluate_by_language,
    fitness,
    from_flag,
    load_flag,
)


def _item(text: str, should_flag: bool, break_type: str) -> Item:
    return Item(
        source="The child sat down.",
        text=text,
        should_flag=should_flag,
        break_type=break_type,
        examples=(),
        corpus=(),
    )


ITEMS = [
    _item("child-sit.", False, "human"),
    _item("child-sit.", False, "human"),
    _item("woman-stand.", True, "wrong_verse"),
    _item("child sit sit.", True, "omit"),
    _item("child-beard.", True, "letter_typo"),
]


class FitnessTests(unittest.TestCase):
    def test_oracle_is_perfect(self):
        self.assertEqual(fitness(lambda item: item.should_flag, ITEMS), 1.0)

    def test_always_flag_is_the_broken_share(self):
        self.assertAlmostEqual(fitness(lambda item: True, ITEMS), 0.75)

    def test_never_flag_is_the_human_share(self):
        self.assertAlmostEqual(fitness(lambda item: False, ITEMS), 0.25)

    def test_each_category_votes_equally(self):
        many_typos = [_item("x", True, "letter_typo") for _ in range(20)]
        items = [
            _item("child-sit.", False, "human"),
            _item("wrong-gold.", True, "wrong_verse"),
            *many_typos,
        ]
        detector = lambda item: item.break_type == "letter_typo"
        self.assertAlmostEqual(fitness(detector, items), 2.0 / 3.0)

    def test_crash_counts_as_did_not_flag(self):
        def exploding(item):
            raise RuntimeError("ß")

        self.assertEqual(accuracy(exploding, [_item("gold", False, "human")]), 1.0)
        self.assertEqual(accuracy(exploding, [_item("broken", True, "omit")]), 0.0)

    def test_flag_wrapper_uses_the_candidate_text(self):
        seen = []

        def flag(source, candidate, examples, corpus):
            seen.append(candidate)
            return candidate == "broken"

        detector = from_flag(flag)
        human = _item("gold", False, "human")
        broken = _item("broken", True, "omit")
        self.assertFalse(detector(human))
        self.assertTrue(detector(broken))
        self.assertEqual(seen, ["gold", "broken"])

    def test_flag_wrapper_reuses_the_same_corpus_object(self):
        seen = []

        def flag(source, candidate, examples, corpus):
            seen.append(id(corpus))
            return False

        human = _item("gold", False, "human")
        from_flag(flag)(human)
        from_flag(flag)(human)
        self.assertEqual(seen[0], seen[1])
        self.assertEqual(seen[0], id(human.corpus))

    def test_evaluate_by_language_keeps_the_joint_score(self):
        deu = [Item(**{**item.__dict__, "language": "deu"}) for item in ITEMS]
        spa = [
            Item(
                source="The child sat down.",
                text="fine",
                should_flag=False,
                break_type="human",
                examples=(),
                corpus=(),
                language="spa",
            ),
            Item(
                source="The child sat down.",
                text="broken",
                should_flag=True,
                break_type="omit",
                examples=(),
                corpus=(),
                language="spa",
            ),
        ]
        calls = []

        def detector(item):
            calls.append(item.language)
            return item.should_flag

        result = evaluate_by_language(detector, deu + spa)
        self.assertEqual(result["fitness"], 1.0)
        self.assertEqual(result["by_language"]["deu"]["fitness"], 1.0)
        self.assertEqual(result["by_language"]["spa"]["fitness"], 1.0)
        self.assertEqual(len(calls), 6)

    def test_project_memory_is_still_a_row_sequence(self):
        memory = ProjectMemory(
            [
                {"source": "The man walked.", "gold": "man-walk."},
                {"source": "The bird flew.", "gold": "bird-fly."},
            ]
        )
        self.assertEqual(memory[0]["gold"], "man-walk.")
        self.assertEqual(memory.by_gold["man-walk."], ("The man walked.",))
        self.assertEqual(memory.by_fold["manwalk"], ("The man walked.",))

    def test_evaluate_includes_pile_counts(self):
        result = evaluate(lambda item: item.should_flag, ITEMS)
        self.assertEqual(result["detail"]["piles"]["human"]["n"], 2)
        self.assertEqual(result["detail"]["piles"]["human"]["flagged"], 0)

    def test_load_flag_from_folder(self, tmp_path=None):
        from pathlib import Path
        import tempfile
        with tempfile.TemporaryDirectory() as raw:
            folder = Path(raw)
            (folder / "flag.py").write_text(
                "def flag(source, candidate, examples, corpus):\n"
                "    return candidate == 'broken'\n",
                encoding="utf-8",
            )
            flag = load_flag(folder)
            self.assertTrue(flag("s", "broken", [], []))
            self.assertFalse(flag("s", "gold", [], []))
