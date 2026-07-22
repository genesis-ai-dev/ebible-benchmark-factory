#!/usr/bin/env python3
"""Run raw Luna with the full-corpus top ten on the frozen fresh panel."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from ebiblebench.providers import OpenRouterProvider
from ebiblebench.runner import BenchmarkRunner
from ebiblebench.storage import RunStore

from study import HERE, PROJECT_ROOT, build_raw_trials, load_plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-language")
    parser.add_argument("--env-file", type=Path)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--model")
    parser.add_argument("--arm-key")
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--yes", action="store_true")
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Refusing paid raw-model calls without explicit --yes")
    if args.env_file:
        load_dotenv(args.env_file.expanduser().resolve(), override=False)
    plan = load_plan()
    model = args.model or plan["execution"]["raw_model"]
    short_name = model.rsplit("/", 1)[-1].removeprefix("gpt-5.6-")
    arm = args.arm_key or (
        "prompted_luna" if short_name == "luna" else f"prompted_{short_name}"
    )
    languages = {row["code"] for row in plan["language_panel"]}
    if args.smoke_language and args.smoke_language not in languages:
        raise ValueError(f"Unknown smoke language: {args.smoke_language}")
    trials = build_raw_trials(plan)
    trials = [
        replace(
            trial,
            trial_id=f"{arm}|{trial.unit_id}",
            arm=arm,
            model=model,
        )
        for trial in trials
    ]
    if args.smoke_language:
        trials = [
            trial
            for trial in trials
            if trial.metadata["language_code"] == args.smoke_language
        ]
    signature = hashlib.sha256(
        json.dumps(
            [trial.to_dict() for trial in trials],
            ensure_ascii=False,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()
    workers = args.workers or int(plan["execution"]["raw_workers"])
    run_plan = {
        **plan,
        "primary_metric": plan["inference"]["primary_metric"],
        "execution": {
            **plan["execution"],
            "model": model,
        },
    }
    manifest = {
        "plan": run_plan,
        "plan_sha256": hashlib.sha256((HERE / "plan.yaml").read_bytes()).hexdigest(),
        "arm": arm,
        "smoke_language": args.smoke_language,
        "trial_signature": signature,
        "terra_staged_extension_sha256": (
            hashlib.sha256((HERE / "terra_staged_extension.yaml").read_bytes()).hexdigest()
            if short_name == "terra"
            else None
        ),
        "execution": {
            "model": model,
            "reasoning_effort": "none",
            "workers": workers,
            "trial_count": len(trials),
            "provider_sort": "throughput",
        },
    }
    result_root = (
        args.results_root.expanduser().resolve()
        if args.results_root
        else PROJECT_ROOT
        / "benchmark_results"
        / "luna-prompt-vs-agent-confirmation"
        / ("raw" if short_name == "luna" else f"{short_name}-raw")
    )
    store = RunStore.create(
        result_root,
        plan["name"] + f"-{short_name}-raw",
        signature,
        manifest,
    )
    provider = OpenRouterProvider(provider_sort="throughput", reasoning_effort="none")
    runner = BenchmarkRunner(provider, store, workers=workers, retries=4)
    rows = runner.run(trials, seed=int(plan["frozen_panel"]["selection_seed"]))
    summary = {
        "status": "complete",
        "calls": len(rows),
        "failures": sum(bool(row["completion"]["error"]) for row in rows),
        "reported_cost_usd": sum(row["completion"]["cost"] or 0 for row in rows),
    }
    store.finish(
        summary,
        f"# Prompted {short_name.title()} execution\n\n"
        f"Completed {summary['calls']} calls with {summary['failures']} failures.\n",
    )
    print(store.run_dir)


if __name__ == "__main__":
    main()
