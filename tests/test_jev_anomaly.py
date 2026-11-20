import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "luna-jev-anomaly"))
sys.path.insert(0, str(ROOT / "benchmark-data" / "gold-corruption-jev-anomaly-v1"))

from detector import assert_no_gold, build_questions, build_state, flag_from_intact
from score import load_units, score_flags


class JevAnomalyHelpersTest(unittest.TestCase):
    def test_wreck_state_omits_held_out_gold(self):
        wreck = next(
            unit
            for unit in load_units().values()
            if unit["should_flag"] and unit["break_type"] == "omit"
        )
        state = build_state(wreck)
        assert_no_gold(state, wreck)
        self.assertEqual(state["source"], wreck["source"])
        self.assertEqual(state["candidate"], wreck["candidate"])
        self.assertNotIn(wreck["gold_for_scoring_only"], state["candidate"])
        self.assertNotIn("gold_for_scoring_only", state)

    def test_intact_threshold_flags_below_half(self):
        self.assertTrue(flag_from_intact(0.49))
        self.assertFalse(flag_from_intact(0.50))
        self.assertFalse(flag_from_intact(0.81))

    def test_questions_are_four_nouls(self):
        questions = build_questions()
        self.assertEqual(set(questions), {"intact", "missing_content", "typo", "wrong_language"})
        self.assertTrue(all(row["type"] == "noul" for row in questions.values()))

    def test_oracle_flags_are_perfect(self):
        units = load_units()
        oracle = {unit_id: unit["should_flag"] for unit_id, unit in units.items()}
        scored = score_flags(oracle)
        self.assertEqual(scored["units"], 128)
        self.assertEqual(scored["fitness"], 1.0)
        self.assertTrue(scored["promising"])


if __name__ == "__main__":
    unittest.main()
