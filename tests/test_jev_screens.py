import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "luna-jev-screens"))

from common import load_units, score_flags
from questions import SCREENS, assert_no_gold, build_questions, build_state, predict


class JevScreensTest(unittest.TestCase):
    def test_counts_and_no_gold_on_wrecks(self):
        expected = {"wrong_language": 64, "example_gate": 120, "paraphrase": 80, "entity": 64}
        for screen, count in expected.items():
            units = load_units(screen)
            self.assertEqual(len(units), count)
            wreck = next(
                unit
                for unit in units.values()
                if unit["break_type"] != SCREENS[screen]["kinds"][0]
            )
            assert_no_gold(build_state(wreck), wreck)
            self.assertNotIn("gold_for_scoring_only", build_state(wreck))

    def test_threshold_and_questions(self):
        self.assertTrue(predict("wrong_language", 0.5))
        self.assertFalse(predict("entity", 0.49))
        for screen in SCREENS:
            questions = build_questions(screen)
            self.assertEqual(set(questions), {SCREENS[screen]["noul"]})

    def test_oracle_is_perfect(self):
        for screen, spec in SCREENS.items():
            units = load_units(screen)
            oracle = {unit_id: bool(unit[spec["label"]]) for unit_id, unit in units.items()}
            scored = score_flags(screen, oracle)
            self.assertEqual(scored["fitness"], 1.0)
            self.assertTrue(scored["promising"])


if __name__ == "__main__":
    unittest.main()
