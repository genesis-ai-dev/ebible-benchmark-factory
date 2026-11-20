"""Command-line interface for creating, validating, running, and finding benchmarks."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import tempfile
from pathlib import Path

from . import __version__
from .corpus import CorpusPair
from .factory import scaffold_benchmark
from .language_panel import select_and_write
from .language_resources import (
    GLOTTOLOG_LANGUAGES_URL,
    ISO639_3_URL,
    WIKIMEDIA_SITEMATRIX_URL,
)
from .storage import ResultRegistry
from .corruption_fitness import score_artifact
from .corruptions import generate_corruptions
from .traces import enrich_traces, generate_traces, sample_gold


def _print_validation(report: dict) -> None:
    print(
        f"Validated {report['trial_count']} trials across "
        f"{report['unit_count']} units and {len(report['arms'])} arms"
    )
    print("Arms: " + ", ".join(report["arms"]))
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    for error in report["errors"]:
        print(f"ERROR: {error}")


def command_new(args) -> int:
    path = scaffold_benchmark(args.name, args.destination, question=args.question)
    print(path)
    return 0


def command_validate(args) -> int:
    from .experiment import load_experiment, validate_trials

    _, context, trials = load_experiment(args.benchmark)
    report = validate_trials(context, trials)
    _print_validation(report)
    return 2 if report["errors"] else 0


def _trial_signature(
    trials,
    plan_signature: str,
    smoke: int | None,
    runtime_config: dict,
) -> str:
    payload = {
        "plan_signature": plan_signature,
        "smoke": smoke,
        "runtime_config": runtime_config,
        "trials": [trial.to_dict() for trial in trials],
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def command_run(args) -> int:
    from .experiment import load_experiment, validate_trials
    from .providers import OpenRouterProvider
    from .runner import BenchmarkRunner
    from .storage import RunStore

    if not args.yes:
        print("Refusing paid model calls without --yes. Run validate first and obtain cost approval.")
        return 2
    plan, context, trials = load_experiment(args.benchmark)
    validation = validate_trials(context, trials)
    _print_validation(validation)
    if validation["errors"]:
        return 2
    if args.smoke:
        units = sorted({trial.unit_id for trial in trials})[: args.smoke]
        trials = [trial for trial in trials if trial.unit_id in units]
        print(f"Smoke run: {len(units)} paired units, {len(trials)} calls")
    execution = plan.data["execution"]
    reasoning_effort = args.reasoning_effort or (
        "medium"
        if args.reasoning
        else str(execution.get("reasoning_effort", "none"))
    )
    runtime_config = {
        "provider_sort": args.provider_sort,
        "reasoning_effort": reasoning_effort,
    }
    provider_routing = execution.get("provider_routing")
    if provider_routing:
        runtime_config["provider_routing"] = provider_routing
    signature = _trial_signature(
        trials, plan.signature, args.smoke, runtime_config
    )
    if args.resume:
        store = RunStore.open(args.resume)
        if store.manifest.get("trial_signature") != signature:
            raise ValueError("Resume run does not match the current plan and prompts")
    else:
        manifest = {
            **context.manifest_fragment(),
            "trial_signature": signature,
            "benchmark_module": str(Path(args.benchmark).expanduser().resolve()),
            "factory_version": __version__,
            "python_version": platform.python_version(),
            "validation": validation,
            "smoke_units": args.smoke,
            "runtime_config": runtime_config,
        }
        store = RunStore.create(args.results_root, str(plan.data["name"]), signature, manifest)
    provider = OpenRouterProvider(
        provider_sort=args.provider_sort,
        provider_routing=provider_routing,
        reasoning_effort=reasoning_effort,
    )
    runner = BenchmarkRunner(
        provider,
        store,
        workers=args.workers or int(execution.get("workers", 8)),
        retries=int(execution.get("retries", 4)),
        bootstrap_samples=int(plan.data.get("inference", {}).get("bootstrap_samples", 20_000)),
        practical_margin=float(
            plan.data.get("practical_effect", plan.data.get("practical_effect_chrf", 2.0))
        ),
    )
    rows = runner.run(trials, seed=int(plan.data["sampling"]["seed"]))
    summary = runner.summarize(
        rows,
        baseline_arm=str(plan.data["baseline_arm"]),
        primary_metric=str(plan.data["primary_metric"]),
        seed=int(plan.data["sampling"]["seed"]),
    )
    report = runner.report(summary, str(plan.data["question"]), str(plan.data["decision"]))
    store.finish(summary, report)
    print(f"Run complete: {store.run_dir}")
    return 0


def command_runs(args) -> int:
    rows = ResultRegistry(Path(args.results_root).expanduser().resolve()).list(args.limit)
    if not rows:
        print("No registered runs")
        return 0
    for row in rows:
        print(
            f"{row['created_at']}  {row['status']:<8}  {row['benchmark_name']:<28} "
            f"{row['model'] or '':<28} {row['path']}"
        )
    return 0


def _download(url: str, destination: Path) -> Path:
    import urllib.request

    destination.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response:
        destination.write_bytes(response.read())
    return destination


def command_select_panel(args) -> int:
    if not args.corpus_dir:
        raise ValueError("Set EBIBLE_CORPUS_DIR or pass --corpus-dir")
    cache = Path(tempfile.mkdtemp(prefix="ebible-panel-"))
    glottolog = args.glottolog or _download(
        GLOTTOLOG_LANGUAGES_URL, cache / "glottolog-languages.csv"
    )
    sitematrix = args.sitematrix or _download(
        WIKIMEDIA_SITEMATRIX_URL, cache / "sitematrix.json"
    )
    iso639 = args.iso639 or _download(ISO639_3_URL, cache / "iso-639-3.tab")
    selected = select_and_write(
        args.corpus_dir,
        args.output,
        glottolog_path=glottolog,
        sitematrix_path=sitematrix,
        iso639_path=iso639,
    )
    print(json.dumps(selected["counts"], indent=2))
    print(f"Panel written to {args.output}")
    return 0


def command_traces_sample(args) -> int:
    result = sample_gold(args.dataset, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


def command_traces_generate(args) -> int:
    result = generate_traces(args.dataset, yes=args.yes, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0


def command_traces_enrich(args) -> int:
    result = enrich_traces(args.dataset)
    print(json.dumps(result, indent=2))
    return 0


def command_corruptions_generate(args) -> int:
    result = generate_corruptions(args.dataset, force=args.force)
    print(json.dumps(result, indent=2))
    return 0


def command_corruptions_score(args) -> int:
    result = score_artifact(args.artifact, args.dataset)
    print(json.dumps(result, indent=2))
    return 0


def command_inspect_corpus(args) -> int:
    corpus = CorpusPair.load(args.source, args.target, args.vrefs)
    print(
        json.dumps(
            {
                "source": str(corpus.source_path),
                "target": str(corpus.target_path),
                "line_count": corpus.line_count,
                "valid_pair_count": corpus.valid_pair_count,
                **corpus.hashes(),
            },
            indent=2,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ebiblebench", description="eBible benchmark factory")
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)

    new = commands.add_parser("new", help="scaffold a benchmark")
    new.add_argument("name")
    new.add_argument("--destination", type=Path, default=Path("benchmarks"))
    new.add_argument("--question")
    new.set_defaults(function=command_new)

    validate = commands.add_parser("validate", help="build and audit all planned trials")
    validate.add_argument("benchmark", type=Path)
    validate.set_defaults(function=command_validate)

    run = commands.add_parser("run", help="execute a validated benchmark")
    run.add_argument("benchmark", type=Path)
    run.add_argument("--results-root", type=Path, default=Path("runs"))
    run.add_argument("--resume", type=Path)
    run.add_argument("--smoke", type=int)
    run.add_argument("--workers", type=int)
    run.add_argument("--provider-sort", default="throughput")
    reasoning = run.add_mutually_exclusive_group()
    reasoning.add_argument(
        "--reasoning",
        action="store_true",
        help="enable medium reasoning (legacy shorthand)",
    )
    reasoning.add_argument(
        "--reasoning-effort",
        choices=("none", "minimal", "low", "medium", "high", "xhigh", "max"),
        help="override execution.reasoning_effort; default is none",
    )
    run.add_argument("--yes", action="store_true", help="confirm paid model calls")
    run.set_defaults(function=command_run)

    runs = commands.add_parser("runs", help="list stored runs")
    runs.add_argument("--results-root", type=Path, default=Path("runs"))
    runs.add_argument("--limit", type=int, default=50)
    runs.set_defaults(function=command_runs)

    inspect = commands.add_parser("inspect-corpus", help="validate an aligned corpus pair")
    inspect.add_argument("source", type=Path)
    inspect.add_argument("target", type=Path)
    inspect.add_argument("--vrefs", type=Path)
    inspect.set_defaults(function=command_inspect_corpus)

    panel = commands.add_parser(
        "select-panel",
        help="freeze an NT-complete, family-diverse language panel",
    )
    panel.add_argument(
        "--corpus-dir",
        type=Path,
        default=os.environ.get("EBIBLE_CORPUS_DIR"),
    )
    panel.add_argument("--output", type=Path, default=Path("panels/english-nt-complete-v1"))
    panel.add_argument("--glottolog", type=Path)
    panel.add_argument("--sitematrix", type=Path)
    panel.add_argument("--iso639", type=Path)
    panel.set_defaults(function=command_select_panel)

    traces_sample = commands.add_parser(
        "traces-sample",
        help="freeze shared verses and gold extracts for a traces dataset",
    )
    traces_sample.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=Path("benchmark-data/low-resource-traces-v1"),
    )
    traces_sample.add_argument(
        "--force",
        action="store_true",
        help="overwrite frozen verses.json",
    )
    traces_sample.set_defaults(function=command_traces_sample)

    traces_generate = commands.add_parser(
        "traces-generate",
        help="generate 10-shot drafts under redacted gold memory",
    )
    traces_generate.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=Path("benchmark-data/low-resource-traces-v1"),
    )
    traces_generate.add_argument("--dry-run", action="store_true")
    traces_generate.add_argument("--yes", action="store_true", help="confirm paid model calls")
    traces_generate.set_defaults(function=command_traces_generate)

    traces_enrich = commands.add_parser(
        "traces-enrich",
        help="add redacted cells and example texts to existing traces",
    )
    traces_enrich.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=Path("benchmark-data/low-resource-traces-v1"),
    )
    traces_enrich.set_defaults(function=command_traces_enrich)

    corruptions = commands.add_parser(
        "corruptions-generate",
        help="write labeled gold-target corruptions (no model calls)",
    )
    corruptions.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=Path("benchmark-data/gold-corruption-v1"),
    )
    corruptions.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing corruption jsonl files",
    )
    corruptions.set_defaults(function=command_corruptions_generate)

    score = commands.add_parser(
        "corruptions-score",
        help="score a flag() artifact on labeled gold corruptions",
    )
    score.add_argument("artifact", type=Path)
    score.add_argument(
        "dataset",
        type=Path,
        nargs="?",
        default=Path("benchmark-data/gold-corruption-v1"),
    )
    score.set_defaults(function=command_corruptions_score)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        raise SystemExit(args.function(args))
    except (ValueError, FileNotFoundError, FileExistsError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
