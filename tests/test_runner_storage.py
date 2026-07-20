from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ebiblebench.models import Completion, Message, TrialSpec
from ebiblebench.providers import FunctionProvider, OpenRouterProvider
from ebiblebench.runner import BenchmarkRunner
from ebiblebench.storage import RunStore


class RunnerStorageTests(unittest.TestCase):
    @staticmethod
    def _trial() -> TrialSpec:
        return TrialSpec(
            trial_id="baseline|0",
            unit_id="0",
            arm="baseline",
            model="fake/model",
            messages=(Message("user", "Translate:\nsource"),),
            source_text="source",
            reference_text="translation",
            max_tokens=10,
            metadata={"target_index": 0, "example_indices": []},
        )

    def test_untagged_translation_is_repaired_without_retry(self):
        class Provider:
            calls = 0

            def complete(self, messages, *, model, temperature, max_tokens):
                self.calls += 1
                return Completion(
                    text="translation",
                    requested_model=model,
                    actual_model=model,
                    finish_reason="stop",
                )

        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore.create(
                temporary,
                "format-test",
                "c" * 64,
                {
                    "plan": {
                        "name": "format-test",
                        "primary_metric": "chrf",
                        "execution": {"model": "fake/model"},
                    }
                },
            )
            provider = Provider()
            result = BenchmarkRunner(provider, store, retries=4)._execute(self._trial())
            self.assertEqual(provider.calls, 1)
            self.assertEqual(result.translated_text, "translation")
            self.assertTrue(result.format_repair_used)
            self.assertFalse(result.format_contract_complete)

    def test_reasoning_is_off_by_default_and_effort_is_explicit(self):
        self.assertEqual(
            OpenRouterProvider.reasoning_config("none"),
            {"enabled": False},
        )
        self.assertEqual(
            OpenRouterProvider.reasoning_config("low"),
            {"effort": "low"},
        )
        with self.assertRaises(ValueError):
            OpenRouterProvider.reasoning_config("automatic")

    def test_exhausted_truncation_is_scored_as_empty(self):
        class Provider:
            def complete(self, messages, *, model, temperature, max_tokens):
                return Completion(
                    text="translation translation",
                    requested_model=model,
                    actual_model=model,
                    completion_tokens=max_tokens,
                    cost=0.01,
                    finish_reason="length",
                )

        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore.create(
                temporary,
                "truncation-test",
                "d" * 64,
                {
                    "plan": {
                        "name": "truncation-test",
                        "primary_metric": "chrf",
                        "execution": {"model": "fake/model"},
                    }
                },
            )
            with patch("ebiblebench.runner.time.sleep"):
                result = BenchmarkRunner(Provider(), store, retries=2)._execute(
                    self._trial()
                )
            self.assertEqual(result.translated_text, "")
            self.assertIn("Truncated", result.completion.error)
            self.assertEqual(result.completion.attempts, 2)
            self.assertAlmostEqual(result.completion.cost, 0.02)

    def test_runner_scores_pairs_and_finishes_run(self):
        references = {"source one": "target one", "source two": "target two"}

        def translate(messages, model):
            source = messages[-1].content.rsplit("\n", 1)[-1]
            if "treatment" in messages[0].content:
                return f"<translation>{references[source]}</translation>"
            return "<translation>wrong output</translation>"

        trials = []
        for number, source in enumerate(references):
            for arm in ("baseline", "treatment"):
                trials.append(
                    TrialSpec(
                        trial_id=f"{arm}|{number}",
                        unit_id=str(number),
                        arm=arm,
                        model="fake/model",
                        messages=(
                            Message("system", f"translate {arm}"),
                            Message("user", f"Translate:\n{source}"),
                        ),
                        source_text=source,
                        reference_text=references[source],
                        metadata={"target_index": number, "example_indices": []},
                    )
                )
        manifest = {
            "plan": {
                "name": "runner-test",
                "primary_metric": "chrf",
                "execution": {"model": "fake/model"},
            },
            "plan_signature": "a" * 64,
            "trial_signature": "b" * 64,
        }
        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore.create(temporary, "runner-test", "b" * 64, manifest)
            runner = BenchmarkRunner(
                FunctionProvider(translate),
                store,
                workers=2,
                bootstrap_samples=500,
            )
            rows = runner.run(trials, seed=4)
            summary = runner.summarize(
                rows, baseline_arm="baseline", primary_metric="chrf", seed=4
            )
            effect = summary["paired_effects_vs_baseline"]["treatment"]["chrf"]
            self.assertGreater(effect["mean_difference"], 0)
            report = runner.report(summary, "Does it help?", "Choose an arm")
            store.finish(summary, report)
            self.assertTrue((store.run_dir / "manifest.json").exists())
            self.assertTrue((store.run_dir / "summary.json").exists())
            self.assertTrue((store.run_dir / "report.md").exists())
            self.assertEqual(len(store.trials()), 4)
            self.assertEqual(store.registry.list()[0]["status"], "complete")


if __name__ == "__main__":
    unittest.main()
