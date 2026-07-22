#!/usr/bin/env python3
"""Run the no-tools conservative Terra post-edit arm."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from ebiblebench.models import Message, TrialResult, TrialSpec
from ebiblebench.providers import OpenRouterProvider
from ebiblebench.runner import BenchmarkRunner
from ebiblebench.storage import RunStore

from design import (
    FORCED_REVIEW_ARM,
    HERE,
    PROJECT_ROOT,
    REVIEW_ARM,
    baseline_path,
    forced_prompt_signature,
    forced_review_trials,
    load_design,
    prompt_signature,
    review_trials,
)


class MandatoryRevisionRunner(BenchmarkRunner):
    """Apply a score-blind corrective retry when a draft is copied unchanged."""

    def _execute(self, trial: TrialSpec) -> TrialResult:
        first = super()._execute(trial)
        draft = str(trial.metadata["baseline_draft"])
        if first.completion.error or first.translated_text != draft:
            return first

        correction = Message(
            "user",
            "Treatment-contract violation: your previous translation was byte-for-byte "
            "identical to the supplied draft. The draft is guaranteed imperfect, so you "
            "must repair at least one concrete defect. Preserve everything else and make "
            "the smallest source- and example-supported improvement. Return only the "
            "revised translation inside <translation>...</translation>.",
        )
        retry_trial = replace(
            trial,
            messages=[*trial.messages, Message("assistant", first.raw_output), correction],
            metadata={
                **trial.metadata,
                "mandatory_revision_retry_used": True,
                "initial_response_sha256": hashlib.sha256(
                    first.raw_output.encode("utf-8")
                ).hexdigest(),
            },
        )
        second = super()._execute(retry_trial)
        second.completion.prompt_tokens += first.completion.prompt_tokens
        second.completion.completion_tokens += first.completion.completion_tokens
        second.completion.reasoning_tokens += first.completion.reasoning_tokens
        second.completion.attempts += first.completion.attempts
        if first.completion.cost is not None or second.completion.cost is not None:
            second.completion.cost = float(first.completion.cost or 0) + float(
                second.completion.cost or 0
            )
        if not second.completion.error and second.translated_text == draft:
            second.completion.error = (
                "Mandatory revision remained byte-identical after one corrective retry"
            )
            second.translated_text = ""
            second.metrics = self.scorer.sentence("", trial.reference_text)
        return second


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-language")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--forced-revision", action="store_true")
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Pass --yes after reviewing the preregistration")
    if args.env_file:
        load_dotenv(args.env_file.expanduser().resolve(), override=False)
    arm = FORCED_REVIEW_ARM if args.forced_revision else REVIEW_ARM
    trials = forced_review_trials() if args.forced_revision else review_trials()
    languages = {trial.metadata["language_code"] for trial in trials}
    if args.smoke_language:
        if args.smoke_language not in languages:
            raise ValueError(f"Unknown language: {args.smoke_language}")
        trials = [
            trial
            for trial in trials
            if trial.metadata["language_code"] == args.smoke_language
        ]
    design = load_design()
    manifest = {
        "status": "running",
        "plan": {
            **design,
            "primary_metric": "chrf",
            "execution": {
                "model": design["models"]["raw_review"],
                "reasoning_effort": "none",
            },
        },
        "arm": arm,
        "smoke_language": args.smoke_language,
        "model": design["models"]["raw_review"],
        "reasoning_effort": "none",
        "plan_sha256": hashlib.sha256((HERE / "plan.yaml").read_bytes()).hexdigest(),
        "baseline_trials": str(baseline_path()),
        "baseline_trials_sha256": design["baseline"]["trials_sha256"],
        "prompt_signature": (
            forced_prompt_signature() if args.forced_revision else prompt_signature()
        ),
        "forced_revision_extension_sha256": (
            hashlib.sha256((HERE / "forced_revision_extension.yaml").read_bytes()).hexdigest()
            if args.forced_revision
            else None
        ),
        "forced_revision_enforcement_sha256": (
            hashlib.sha256(
                (HERE / "forced_revision_enforcement.yaml").read_bytes()
            ).hexdigest()
            if args.forced_revision
            else None
        ),
        "mandatory_revision_retry_policy": (
            "One score-blind corrective continuation only when the first parsed output "
            "is byte-identical to the frozen draft; never retry based on quality."
            if args.forced_revision
            else None
        ),
        "trial_count": len(trials),
        "workers": args.workers,
    }
    signature = hashlib.sha256(
        json.dumps(
            [(trial.trial_id, trial.prompt_hash) for trial in trials],
            sort_keys=True,
        ).encode()
    ).hexdigest()
    root = (
        PROJECT_ROOT
        / "benchmark_results"
        / "terra-conservative-postedit"
        / ("forced-no-tools-review" if args.forced_revision else "no-tools-review")
    )
    prefix = "smoke-" if args.smoke_language else ""
    treatment = "terra-forced-review" if args.forced_revision else "terra-conservative-review"
    store = RunStore.create(root, prefix + treatment, signature, manifest)
    runner_class = MandatoryRevisionRunner if args.forced_revision else BenchmarkRunner
    runner = runner_class(
        OpenRouterProvider(provider_sort="throughput", reasoning_effort="none"),
        store,
        workers=args.workers,
        retries=4,
    )
    rows = runner.run(trials, seed=20260724)
    summary = {
        "calls": len(rows),
        "failures": sum(bool(row["completion"]["error"]) for row in rows),
        "reported_cost_usd": sum(
            float(row["completion"].get("cost") or 0) for row in rows
        ),
        "drafts_changed": sum(
            row["translated_text"] != row["metadata"]["baseline_draft"]
            for row in rows
        ),
        "mandatory_revision_violations": sum(
            args.forced_revision
            and (
                row["translated_text"] == row["metadata"]["baseline_draft"]
                or row["completion"]["error"].startswith("Mandatory revision")
            )
            for row in rows
        ),
        "mandatory_revision_retries": sum(
            bool(row["metadata"].get("mandatory_revision_retry_used")) for row in rows
        ),
    }
    store.finish(
        summary,
        f"# {'Mandatory' if args.forced_revision else 'Conservative'} no-tools Terra review\n\n"
        f"Completed {summary['calls']} calls with {summary['failures']} failures.\n",
    )
    print(store.run_dir)


if __name__ == "__main__":
    main()
