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


if __name__ == "__main__":
    unittest.main()
