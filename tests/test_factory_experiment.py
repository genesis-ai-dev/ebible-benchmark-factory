import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ebiblebench.experiment import load_experiment, validate_trials
from ebiblebench.factory import scaffold_benchmark
from ebiblebench.models import Message, TrialSpec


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
            self.assertIn("model: anthropic/claude-sonnet-4.6", text)
            self.assertIn("reasoning_effort: none", text)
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

    def test_target_panel_files_are_validated_and_hashed(self):
        with tempfile.TemporaryDirectory() as temporary:
            benchmark = scaffold_benchmark("target-panel", temporary)
            plan_path = benchmark / "plan.yaml"
            text = plan_path.read_text(encoding="utf-8")
            text = text.replace("sample_size: 100", "sample_size: 2")
            text = text.replace("approved_pool_size: 619", "approved_pool_size: 5")
            text = text.replace("eng-engULB.txt", "source.txt")
            text = text.replace("swh-swhulb.txt", "target.txt")
            text = text.replace(
                '  verse_reference_file: "${EBIBLE_CORPUS_DIR}/vref.txt"',
                '  verse_reference_file: "${EBIBLE_CORPUS_DIR}/vref.txt"\n'
                "  target_files:\n"
                '    - "${EBIBLE_CORPUS_DIR}/target.txt"\n'
                '    - "${EBIBLE_CORPUS_DIR}/source.txt"',
            )
            plan_path.write_text(text, encoding="utf-8")

            with patch.dict(os.environ, {"EBIBLE_CORPUS_DIR": str(FIXTURES)}):
                _, context, _ = load_experiment(benchmark)

            self.assertEqual(len(context.target_panel_files), 2)
            identities = context.manifest_fragment()["corpus"][
                "target_panel_files"
            ]
            self.assertEqual(len(identities), 2)
            self.assertTrue(all(len(row["sha256"]) == 64 for row in identities))

    def test_fixed_approved_pool_and_evaluation_exclusions(self):
        with tempfile.TemporaryDirectory() as temporary:
            benchmark = scaffold_benchmark("fixed-pool", temporary)
            (benchmark / "approved.json").write_text(
                "[0, 1, 2, 3, 4]", encoding="utf-8"
            )
            (benchmark / "excluded.json").write_text(
                "[5, 6, 7, 8, 9]", encoding="utf-8"
            )
            plan_path = benchmark / "plan.yaml"
            text = plan_path.read_text(encoding="utf-8")
            text = text.replace("sample_size: 100", "sample_size: 3")
            text = text.replace("approved_pool_size: 619", "approved_pool_size: 5")
            text = text.replace("eng-engULB.txt", "source.txt")
            text = text.replace("swh-swhulb.txt", "target.txt")
            text = text.replace(
                "seed: 7",
                "seed: 7\n  approved_indices_file: approved.json\n  excluded_indices_file: excluded.json",
            )
            plan_path.write_text(text, encoding="utf-8")

            with patch.dict(os.environ, {"EBIBLE_CORPUS_DIR": str(FIXTURES)}):
                _, context, _ = load_experiment(benchmark)

            self.assertEqual(context.approved_pool, frozenset(range(5)))
            self.assertTrue(
                set(range(10)).isdisjoint(unit.target_index for unit in context.units)
            )
            self.assertEqual(
                set(context.selection_files), {"approved_indices", "excluded_indices"}
            )

    def test_fixed_evaluation_selection(self):
        with tempfile.TemporaryDirectory() as temporary:
            benchmark = scaffold_benchmark("fixed-evaluation", temporary)
            (benchmark / "approved.json").write_text(
                "[0, 1, 2, 3, 4]", encoding="utf-8"
            )
            (benchmark / "evaluation.json").write_text(
                "[10, 11, 12]", encoding="utf-8"
            )
            plan_path = benchmark / "plan.yaml"
            text = plan_path.read_text(encoding="utf-8")
            text = text.replace("sample_size: 100", "sample_size: 3")
            text = text.replace("approved_pool_size: 619", "approved_pool_size: 5")
            text = text.replace("eng-engULB.txt", "source.txt")
            text = text.replace("swh-swhulb.txt", "target.txt")
            text = text.replace(
                "seed: 7",
                "seed: 7\n  approved_indices_file: approved.json\n"
                "  evaluation_indices_file: evaluation.json",
            )
            plan_path.write_text(text, encoding="utf-8")

            with patch.dict(os.environ, {"EBIBLE_CORPUS_DIR": str(FIXTURES)}):
                _, context, _ = load_experiment(benchmark)

            self.assertEqual(
                tuple(unit.target_index for unit in context.units),
                (10, 11, 12),
            )
            self.assertEqual(
                set(context.selection_files),
                {"approved_indices", "evaluation_indices"},
            )

    def test_custom_builder_can_expand_each_context_unit_by_language(self):
        with tempfile.TemporaryDirectory() as temporary:
            benchmark = scaffold_benchmark("language-panel", temporary)
            plan_path = benchmark / "plan.yaml"
            text = plan_path.read_text(encoding="utf-8")
            text = text.replace("sample_size: 100", "sample_size: 2")
            text = text.replace("approved_pool_size: 619", "approved_pool_size: 5")
            text = text.replace("eng-engULB.txt", "source.txt")
            text = text.replace("swh-swhulb.txt", "target.txt")
            plan_path.write_text(text, encoding="utf-8")

            with patch.dict(os.environ, {"EBIBLE_CORPUS_DIR": str(FIXTURES)}):
                _, context, _ = load_experiment(benchmark)

            rows = []
            for language in ("aaa", "bbb"):
                for unit in context.units:
                    record = context.corpus.record(unit.target_index)
                    unit_id = f"{language}|{unit.unit_id}"
                    for arm in ("zero", "ten"):
                        rows.append(
                            TrialSpec(
                                trial_id=f"{arm}|{unit_id}",
                                unit_id=unit_id,
                                arm=arm,
                                model="test/model",
                                messages=(
                                    Message("user", f"Translate: {record.source}"),
                                ),
                                source_text=record.source,
                                reference_text=record.target,
                                metadata={"target_index": unit.target_index},
                            )
                        )

            report = validate_trials(context, rows)
            self.assertEqual(report["unit_count"], 4)
            self.assertEqual(report["trial_count"], 8)
            self.assertFalse(report["errors"])

    def test_frozen_extension_can_validate_one_new_arm(self):
        context = SimpleNamespace(
            approved_pool=frozenset(),
            plan=SimpleNamespace(
                data={"extension_parent": {"run_id": "immutable-parent"}}
            ),
        )
        trial = TrialSpec(
            trial_id="new-model|unit-1",
            unit_id="unit-1",
            arm="new-model",
            model="provider/new-model",
            messages=(Message("user", "Translate this source text."),),
            source_text="this source text",
            reference_text="target reference",
            metadata={"target_index": 4, "example_indices": []},
        )

        report = validate_trials(context, [trial])

        self.assertEqual(report["arms"], ["new-model"])
        self.assertFalse(report["errors"])

    def test_candidate_scoring_can_allow_source_variation_with_shared_reference(self):
        context = SimpleNamespace(
            approved_pool=frozenset(),
            plan=SimpleNamespace(
                data={"validation": {"allow_source_variation_by_arm": True}}
            ),
        )
        rows = [
            TrialSpec(
                trial_id=f"{arm}|unit-1",
                unit_id="unit-1",
                arm=arm,
                model="test/model",
                messages=(Message("user", f"Score candidate: {candidate}"),),
                source_text=candidate,
                reference_text="shared target reference",
                metadata={"target_index": 4, "example_indices": []},
            )
            for arm, candidate in (("one", "candidate one"), ("two", "candidate two"))
        ]

        report = validate_trials(context, rows)

        self.assertFalse(report["errors"])


if __name__ == "__main__":
    unittest.main()
