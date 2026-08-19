import unittest

from ebiblebench.corruption_fitness import Item, accuracy, fitness, from_flag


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

    def test_always_flag_is_chance(self):
        self.assertAlmostEqual(fitness(lambda item: True, ITEMS), 0.5)

    def test_never_flag_is_chance(self):
        self.assertAlmostEqual(fitness(lambda item: False, ITEMS), 0.5)

    def test_break_types_vote_equally_inside_the_broken_half(self):
        many_typos = [_item("x", True, "letter_typo") for _ in range(20)]
        items = [
            _item("child-sit.", False, "human"),
            _item("wrong-gold.", True, "wrong_verse"),
            *many_typos,
        ]
        detector = lambda item: item.break_type == "letter_typo"
        self.assertAlmostEqual(fitness(detector, items), (1.0 + 0.5) / 2)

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
