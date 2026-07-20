from pathlib import Path
import tempfile
import unittest

from ebiblebench.models import Message, TrialSpec
from ebiblebench.providers import FunctionProvider
from ebiblebench.runner import BenchmarkRunner
from ebiblebench.storage import RunStore


class RunnerStorageTests(unittest.TestCase):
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
