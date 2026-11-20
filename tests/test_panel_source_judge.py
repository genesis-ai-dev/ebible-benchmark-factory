import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "luna-panel-source-judge"))
sys.path.insert(0, str(ROOT / "benchmark-data" / "luna-sparse-panel-bon-v1"))

from benchmark import LABELS, judge_messages, permutation_for
from score_selection import score_choices


class PanelSourceJudgeHelpersTest(unittest.TestCase):
    def test_cyclic_schedule_is_balanced_over_forty_units(self):
        counts = Counter()
        for index in range(40):
            for label, candidate in zip(LABELS, permutation_for(index)):
                counts[(label, candidate)] += 1
        self.assertEqual(set(counts.values()), {5})
        self.assertEqual(len(counts), 64)

    def test_judge_prompt_keeps_examples_and_omits_gold(self):
        source = "The man sat down."
        gold = "SECRET_HELD_OUT_TARGET"
        parent = [
            {"role": "system", "content": "translate"},
            {
                "role": "user",
                "content": (
                    "Relevant approved translation examples:\n\n"
                    "Example 1:\nSource: Hello.\nTranslation: approved-target\n\n"
                    f"Translate this next source verse:\n{source}"
                ),
            },
        ]
        labeled = [(label, f"draft-{label}") for label in LABELS]
        messages = judge_messages(parent, source, "Gata'", labeled)
        prompt = messages[0].content + messages[1].content
        self.assertIn("approved-target", prompt)
        self.assertIn("Use the approved examples", prompt)
        self.assertIn("draft-A", prompt)
        self.assertIn("draft-H", prompt)
        self.assertIn(source, prompt)
        self.assertNotIn(gold, prompt)
        self.assertNotIn("Translate this next source verse:", prompt)
        self.assertIn("<choice>A</choice>", prompt)

    def test_frozen_pool_oracle_recovers_known_ceiling(self):
        units = Path(
            ROOT / "benchmark-data" / "luna-sparse-panel-bon-v1" / "data" / "units.jsonl"
        )
        choices = {}
        for line in units.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            best = max(row["candidates"], key=lambda item: item["chrf"])
            choices[row["unit_id"]] = best["number"]
        summary = score_choices(choices)
        self.assertAlmostEqual(summary["oracle_minus_expected_single_draw"], 4.44, places=2)
        self.assertAlmostEqual(
            summary["judge_minus_expected_single_draw"],
            summary["oracle_minus_expected_single_draw"],
        )
        self.assertEqual(summary["positive_languages"], 8)
        self.assertTrue(summary["promising"])


if __name__ == "__main__":
    unittest.main()
