from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import MagicMock, patch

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

            def complete(
                self,
                messages,
                *,
                model,
                temperature,
                max_tokens,
                reasoning_effort=None,
            ):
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

    def test_openrouter_omits_unsupported_temperature(self):
        response = SimpleNamespace(
            id="response",
            model="exact/model",
            provider="provider",
            model_extra={},
            usage=SimpleNamespace(
                prompt_tokens=1,
                completion_tokens=1,
                completion_tokens_details=None,
                cost=0.01,
            ),
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="translation"),
                    finish_reason="stop",
                )
            ],
        )
        create = MagicMock(return_value=response)
        provider = object.__new__(OpenRouterProvider)
        provider.client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        provider.provider_sort = "throughput"
        provider.provider_routing = {"only": ["azure"]}
        provider.reasoning_effort = "none"

        provider.complete(
            (Message("user", "Translate source"),),
            model="exact/model",
            temperature=None,
            max_tokens=10,
            reasoning_effort="none",
        )

        request = create.call_args.kwargs
        self.assertNotIn("temperature", request)
        self.assertEqual(request["extra_body"]["reasoning"], {"enabled": False})
        self.assertEqual(
            request["extra_body"]["provider"],
            {"sort": "throughput", "only": ["azure"]},
        )

    def test_runner_passes_trial_reasoning_override(self):
        class Provider:
            seen_effort = None

            def complete(
                self,
                messages,
                *,
                model,
                temperature,
                max_tokens,
                reasoning_effort=None,
            ):
                self.seen_effort = reasoning_effort
                return Completion(
                    text="translation",
                    requested_model=model,
                    actual_model=model,
                    finish_reason="stop",
                )

        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore.create(
                temporary,
                "reasoning-test",
                "f" * 64,
                {
                    "plan": {
                        "name": "reasoning-test",
                        "primary_metric": "chrf",
                        "execution": {"model": "fake/model"},
                    }
                },
            )
            provider = Provider()
            trial = replace(self._trial(), reasoning_effort="low")
            BenchmarkRunner(provider, store, retries=1)._execute(trial)
            self.assertEqual(provider.seen_effort, "low")

    def test_truncation_is_scored_as_empty_without_costly_retry(self):
        class Provider:
            calls = 0

            def complete(
                self,
                messages,
                *,
                model,
                temperature,
                max_tokens,
                reasoning_effort=None,
            ):
                self.calls += 1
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
            provider = Provider()
            result = BenchmarkRunner(provider, store, retries=4)._execute(self._trial())
            self.assertEqual(result.translated_text, "")
            self.assertIn("Truncated", result.completion.error)
            self.assertEqual(provider.calls, 1)
            self.assertEqual(result.completion.attempts, 1)
            self.assertAlmostEqual(result.completion.cost, 0.01)

    def test_permanent_client_error_is_not_retried(self):
        class PermissionDenied(Exception):
            status_code = 403

        class Provider:
            calls = 0

            def complete(
                self,
                messages,
                *,
                model,
                temperature,
                max_tokens,
                reasoning_effort=None,
            ):
                self.calls += 1
                raise PermissionDenied("weekly key limit exceeded")

        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore.create(
                temporary,
                "client-error-test",
                "e" * 64,
                {
                    "plan": {
                        "name": "client-error-test",
                        "primary_metric": "chrf",
                        "execution": {"model": "fake/model"},
                    }
                },
            )
            provider = Provider()
            with patch("ebiblebench.runner.time.sleep") as sleep:
                result = BenchmarkRunner(provider, store, retries=4)._execute(
                    self._trial()
                )
            self.assertEqual(provider.calls, 1)
            sleep.assert_not_called()
            self.assertEqual(result.completion.attempts, 1)
            self.assertIn("PermissionDenied", result.completion.error)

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

    def test_single_pair_smoke_summary_marks_inference_unavailable(self):
        trials = [
            replace(
                self._trial(),
                trial_id=f"{arm}|0",
                arm=arm,
            )
            for arm in ("baseline", "treatment")
        ]

        with tempfile.TemporaryDirectory() as temporary:
            store = RunStore.create(
                temporary,
                "single-pair-smoke",
                "1" * 64,
                {
                    "plan": {
                        "name": "single-pair-smoke",
                        "primary_metric": "chrf",
                        "execution": {"model": "fake/model"},
                    }
                },
            )
            runner = BenchmarkRunner(
                FunctionProvider(
                    lambda messages, model: "<translation>translation</translation>"
                ),
                store,
                bootstrap_samples=100,
            )
            rows = runner.run(trials, seed=1)
            summary = runner.summarize(
                rows, baseline_arm="baseline", primary_metric="chrf", seed=1
            )
            effect = summary["paired_effects_vs_baseline"]["treatment"]["chrf"]

            self.assertEqual(effect["status"], "inference_unavailable")
            self.assertEqual(effect["n"], 1)
            self.assertNotIn("holm_adjusted_p", effect)
            report = runner.report(summary, "Smoke?", "Check the plumbing")
            self.assertIn("inference unavailable", report)


if __name__ == "__main__":
    unittest.main()
