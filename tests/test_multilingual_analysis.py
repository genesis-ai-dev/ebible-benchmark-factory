import importlib.util
from pathlib import Path
import unittest


ANALYZE_PATH = (
    Path(__file__).parent.parent
    / "benchmarks"
    / "low-resource-panel"
    / "analyze.py"
)
SPEC = importlib.util.spec_from_file_location("low_resource_analysis", ANALYZE_PATH)
assert SPEC is not None and SPEC.loader is not None
ANALYSIS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ANALYSIS)


class MultilingualAnalysisTests(unittest.TestCase):
    def test_hierarchical_effect_weights_languages_equally(self):
        rows = []
        differences = {"aaa": (1.0, 3.0), "bbb": (2.0, 2.0)}
        for language, values in differences.items():
            for number, difference in enumerate(values):
                unit = f"{language}-{number}"
                rows.extend(
                    [
                        {
                            "arm": "zero",
                            "unit_id": unit,
                            "metrics": {"chrf": 10.0},
                            "metadata": {"language_code": language},
                        },
                        {
                            "arm": "ten",
                            "unit_id": unit,
                            "metrics": {"chrf": 10.0 + difference},
                            "metadata": {"language_code": language},
                        },
                    ]
                )

        effect = ANALYSIS.hierarchical_effect(
            rows,
            "ten",
            "zero",
            samples=2_000,
            seed=11,
            practical_margin=2.0,
        )
        self.assertEqual(effect["languages"], 2)
        self.assertEqual(effect["paired_verses"], 4)
        self.assertAlmostEqual(effect["mean_difference"], 2.0)

    def test_expected_script_detection(self):
        self.assertTrue(ANALYSIS.uses_expected_script("ܫܠܡܐ", "Syriac"))
        self.assertTrue(ANALYSIS.uses_expected_script("ଏଟା", "Odia"))
        self.assertFalse(ANALYSIS.uses_expected_script("translation", "Odia"))
        self.assertIsNone(ANALYSIS.uses_expected_script("translation", "Latin"))

    def test_context_rows_pair_counts_on_the_source_block(self):
        rows = []
        for count in (0, 3, 10):
            rows.append(
                {
                    "arm": "fable",
                    "unit_id": f"condition-k{count:02d}",
                    "metadata": {
                        "language_code": "aii",
                        "retrieved_example_count": count,
                        "anchor_for_context_curve": True,
                        "source_block_id": "aii-source-one",
                    },
                }
            )
        matched = ANALYSIS.context_rows(rows, "fable")
        self.assertEqual({row["arm"] for row in matched}, {"k00", "k03", "k10"})
        self.assertEqual({row["unit_id"] for row in matched}, {"aii-source-one"})

    def test_macro_cell_returns_language_weighted_execution_summary(self):
        rows = []
        for language, chrf, error in (("aii", 10.0, ""), ("lif", 30.0, "length")):
            rows.append(
                {
                    "arm": "fable",
                    "metrics": {"chrf": chrf},
                    "translated_text": "ܫܠܡܐ" if language == "aii" else "अनुवाद",
                    "completion": {
                        "prompt_tokens": 100,
                        "completion_tokens": 20,
                        "cost": 0.01,
                        "error": error,
                    },
                    "metadata": {
                        "language_code": language,
                        "retrieved_example_count": 10,
                        "anchor_for_context_curve": True,
                        "target_script": (
                            "Syriac" if language == "aii" else "Devanagari"
                        ),
                    },
                }
            )

        summary = ANALYSIS.macro_cell(rows, "fable", 10, anchor_only=True)
        self.assertEqual(summary["languages"], 2)
        self.assertEqual(summary["verses"], 2)
        self.assertEqual(summary["failures"], 1)
        self.assertAlmostEqual(summary["macro_mean_chrf"], 20.0)
        self.assertAlmostEqual(summary["reported_cost_usd"], 0.02)
        self.assertEqual(summary["non_latin_script_compliance"]["aii"], 1.0)


if __name__ == "__main__":
    unittest.main()
