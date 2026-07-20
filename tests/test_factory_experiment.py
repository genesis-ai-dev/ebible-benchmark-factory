import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ebiblebench.experiment import load_experiment, validate_trials
from ebiblebench.factory import scaffold_benchmark


FIXTURES = Path(__file__).parent / "fixtures"


class FactoryExperimentTests(unittest.TestCase):
    def test_scaffold_builds_and_validates_trials(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = scaffold_benchmark(
                "A New Idea",
                temporary,
                question="Does the new instruction help?",
            )
            plan = root / "plan.yaml"
            text = plan.read_text(encoding="utf-8")
            text = text.replace("sample_size: 100", "sample_size: 4")
            text = text.replace("approved_pool_size: 619", "approved_pool_size: 8")
            text = text.replace("eng-engULB.txt", "source.txt")
            text = text.replace("swh-swhulb.txt", "target.txt")
            plan.write_text(text, encoding="utf-8")
            with patch.dict(os.environ, {"EBIBLE_CORPUS_DIR": str(FIXTURES)}):
                _, context, trials = load_experiment(root)
            report = validate_trials(context, trials)
            self.assertEqual(report["trial_count"], 8)
            self.assertEqual(report["unit_count"], 4)
            self.assertFalse(report["errors"])
            self.assertEqual(set(report["arms"]), {"baseline", "treatment"})

    def test_existing_destination_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            scaffold_benchmark("duplicate", temporary)
            with self.assertRaises(FileExistsError):
                scaffold_benchmark("duplicate", temporary)


if __name__ == "__main__":
    unittest.main()
