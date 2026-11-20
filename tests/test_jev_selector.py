import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "luna-panel-jev-selector"))
sys.path.insert(0, str(ROOT / "benchmark-data" / "luna-sparse-panel-bon-v1"))

from selector import assert_no_gold, build_questions, build_state, selected_from_nouls
from score_selection import load_units


class JevSelectorHelpersTest(unittest.TestCase):
    def test_state_keeps_examples_and_omits_held_out_gold(self):
        unit = next(iter(load_units().values()))
        state = build_state(unit)
        assert_no_gold(state, unit)
        self.assertIn("Example 1:", state["approved_examples"])
        self.assertEqual(state["source"], unit["source_text"])
        self.assertIn("candidate_8", state)
        self.assertNotIn("reference_text", state)

    def test_noul_argmax_prefers_the_highest_then_lowest_index(self):
        self.assertEqual(
            selected_from_nouls({f"adequate_{n}": 0.2 for n in range(1, 9)} | {"adequate_4": 0.9}),
            4,
        )
        self.assertEqual(
            selected_from_nouls({f"adequate_{n}": 0.5 for n in range(1, 9)}),
            1,
        )

    def test_question_map_covers_eight_nouls_and_one_choice(self):
        questions = build_questions()
        self.assertEqual(questions["best"]["type"], "choice")
        self.assertEqual(len([key for key in questions if key.startswith("adequate_")]), 8)


if __name__ == "__main__":
    unittest.main()
