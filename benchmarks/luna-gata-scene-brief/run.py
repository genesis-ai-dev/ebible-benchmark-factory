#!/usr/bin/env python3
"""Execute the scene-brief screen without repeating shared span calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

from ebiblebench import __version__
from ebiblebench.experiment import load_experiment, validate_trials
from ebiblebench.metrics import TranslationScorer
from ebiblebench.models import Completion, TrialResult, TrialSpec
from ebiblebench.providers import OpenRouterProvider
from ebiblebench.sampling import stable_seed
from ebiblebench.storage import RunStore

sys.path.insert(0, str(Path(__file__).parent))
from scene import (
    MODEL_ID,
    construe_messages,
    parse_construal,
    parse_span_reply,
    render_ambiguity_register,
    render_scene_brief,
    scene_draft_messages,
    strip_translation_tags,
)


def _print_validation(report: dict) -> None:
    print(
        f"Validated {report['trial_count']} trials across "
        f"{report['unit_count']} units and {len(report['arms'])} arms"
    )
    if report["errors"]:
        for error in report["errors"]:
            print(f"ERROR: {error}")
        raise SystemExit(2)


def _signature(trials, plan_signature: str, smoke: bool) -> str:
    payload = {
        "plan_signature": plan_signature,
        "smoke": smoke,
        "trials": [trial.to_dict() for trial in trials],
        "runner": "luna-gata-scene-brief/run.py",
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def _complete(provider, trial: TrialSpec, retries: int) -> Completion:
    completion = Completion(text="", requested_model=trial.model)
    billed = 0.0
    observed = False
    for attempt in range(1, retries + 1):
        try:
            completion = provider.complete(
                trial.messages,
                model=trial.model,
                temperature=trial.temperature,
                max_tokens=trial.max_tokens,
                reasoning_effort=trial.reasoning_effort,
            )
            completion.attempts = attempt
            if completion.cost is not None:
                billed += completion.cost
                observed = True
            if not completion.text.strip():
                raise ValueError("Provider returned empty output")
            break
        except Exception as exc:
            completion = Completion(
                text="",
                requested_model=trial.model,
                error=f"{type(exc).__name__}: {exc}",
                attempts=attempt,
            )
            if attempt < retries:
                time.sleep(min(8.0, 1.5 * 2 ** (attempt - 1)))
    completion.cost = billed if observed else None
    return completion


def _result(
    trial: TrialSpec,
    completion: Completion,
    translated: str,
    scorer: TranslationScorer,
    *,
    format_complete: bool,
    extra_meta: dict | None = None,
) -> dict:
    if extra_meta:
        trial = TrialSpec(
            trial_id=trial.trial_id,
            unit_id=trial.unit_id,
            arm=trial.arm,
            model=trial.model,
            messages=trial.messages,
            source_text=trial.source_text,
            reference_text=trial.reference_text,
            line_number=trial.line_number,
            output_tag=trial.output_tag,
            require_output_tag=trial.require_output_tag,
            temperature=trial.temperature,
            max_tokens=trial.max_tokens,
            reasoning_effort=trial.reasoning_effort,
            metadata={**dict(trial.metadata), **extra_meta},
        )
    if not translated and not completion.error:
        completion.error = "Empty parsed translation"
    return TrialResult(
        trial=trial,
        raw_output=completion.text,
        translated_text=translated,
        metrics=scorer.sentence(translated, trial.reference_text),
        completion=completion,
        format_contract_complete=format_complete,
        format_repair_used=False,
        completed_at=datetime.now(timezone.utc).isoformat(),
    ).to_dict()


def _group_spans(trials: list[TrialSpec]) -> dict[str, dict[str, list[TrialSpec]]]:
    grouped: dict[str, dict[str, list[TrialSpec]]] = defaultdict(lambda: defaultdict(list))
    for trial in trials:
        grouped[str(trial.metadata["span_id"])][trial.arm].append(trial)
    for span_id, arms in grouped.items():
        for arm, rows in arms.items():
            rows.sort(key=lambda trial: int(trial.metadata["verse_slot"]))
            if arm != "cell_fewshot" and len({row.prompt_hash for row in rows}) != 1:
                raise ValueError(f"{span_id} {arm} prompts drifted across verses")
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=Path(__file__).parent)
    parser.add_argument("--results-root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--workers", type=int)
    args = parser.parse_args()
    if not args.yes:
        print("Refusing paid model calls without --yes.")
        raise SystemExit(2)

    plan, context, trials = load_experiment(args.benchmark)
    validation = validate_trials(context, trials)
    _print_validation(validation)
    grouped = _group_spans(trials)
    span_ids = sorted(grouped)
    if args.smoke:
        span_ids = span_ids[:1]
        keep = {trial.unit_id for trial in trials if trial.metadata["span_id"] == span_ids[0]}
        trials = [trial for trial in trials if trial.unit_id in keep]
        grouped = _group_spans(trials)
        print(f"Smoke: one span, {len(trials)} verse rows, 6 model calls")

    execution = plan.data["execution"]
    signature = _signature(trials, plan.signature, args.smoke)
    if args.resume:
        store = RunStore.open(args.resume)
        if store.manifest.get("trial_signature") != signature:
            raise ValueError("Resume run does not match the current plan and prompts")
    else:
        store = RunStore.create(
            args.results_root,
            str(plan.data["name"]),
            signature,
            {
                **context.manifest_fragment(),
                "trial_signature": signature,
                "benchmark_module": str(Path(args.benchmark).expanduser().resolve()),
                "factory_version": __version__,
                "python_version": platform.python_version(),
                "validation": validation,
                "smoke_units": 3 if args.smoke else None,
                "runtime_config": {"runner": "scene-brief-coalesced", "reasoning_effort": "none"},
            },
        )

    provider = OpenRouterProvider(reasoning_effort="none")
    scorer = TranslationScorer()
    retries = int(execution["retries"])
    workers = args.workers or int(execution["workers"])
    done = store.completed_trial_ids()
    construe_path = store.run_dir / "construe.jsonl"
    construe_lock = threading.Lock()

    jobs = []
    for span_id in span_ids:
        arms = grouped[span_id]
        if any(trial.trial_id not in done for trial in arms["cell_fewshot"]):
            for trial in arms["cell_fewshot"]:
                if trial.trial_id not in done:
                    jobs.append(("cell", span_id, trial))
        if any(trial.trial_id not in done for trial in arms["span_fewshot"]):
            jobs.append(("span", span_id, arms["span_fewshot"]))
        if any(trial.trial_id not in done for trial in arms["scene_brief"]):
            jobs.append(("scene", span_id, arms["scene_brief"]))
    random.Random(stable_seed(plan.data["sampling"]["seed"], store.run_id, "order")).shuffle(jobs)

    expected_calls = (
        sum(1 for kind, _, _ in jobs if kind == "cell")
        + sum(1 for kind, _, _ in jobs if kind == "span")
        + 2 * sum(1 for kind, _, _ in jobs if kind == "scene")
    )
    print(f"Planned model calls: {expected_calls}")

    def run_cell(trial: TrialSpec) -> list[dict]:
        completion = _complete(provider, trial, retries)
        translated = "" if completion.error else strip_translation_tags(completion.text)
        return [
            _result(
                trial,
                completion,
                translated,
                scorer,
                format_complete=bool(translated) and "<translation>" in completion.text.lower(),
            )
        ]

    def run_span(kind: str, rows: list[TrialSpec]) -> list[dict]:
        template = rows[0]
        completion = _complete(provider, template, retries)
        parsed = (
            [""] * len(rows)
            if completion.error
            else parse_span_reply(completion.text, len(rows))
        )
        complete = all(parsed)
        results = []
        for trial in rows:
            slot_completion = completion
            if int(trial.metadata["verse_slot"]) != 0:
                slot_completion = Completion(
                    text=completion.text,
                    requested_model=completion.requested_model,
                    actual_model=completion.actual_model,
                    provider=completion.provider,
                    prompt_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=completion.reasoning_tokens,
                    cost=0.0 if completion.cost is not None else None,
                    finish_reason=completion.finish_reason,
                    error=completion.error,
                    attempts=completion.attempts,
                    response_id=completion.response_id,
                )
            results.append(
                _result(
                    trial,
                    slot_completion,
                    parsed[int(trial.metadata["verse_slot"])],
                    scorer,
                    format_complete=complete,
                    extra_meta={"shared_span_call": True, "call_kind": kind},
                )
            )
        return results

    def run_scene(rows: list[TrialSpec]) -> list[dict]:
        ordered = sorted(rows, key=lambda trial: int(trial.metadata["verse_slot"]))
        items = [
            (trial.metadata["span_references"][int(trial.metadata["verse_slot"])], trial.source_text)
            for trial in ordered
        ]
        construe_spec = TrialSpec(
            trial_id=f"construe|{rows[0].metadata['span_id']}",
            unit_id=rows[0].unit_id,
            arm="construe",
            model=MODEL_ID,
            messages=construe_messages(items=items),
            source_text=rows[0].source_text,
            reference_text=rows[0].reference_text,
            line_number=rows[0].line_number,
            output_tag=None,
            require_output_tag=False,
            temperature=None,
            max_tokens=int(execution["construe_max_tokens"]),
            reasoning_effort="none",
            metadata={"span_id": rows[0].metadata["span_id"], "call_kind": "construe"},
        )
        construe = _complete(provider, construe_spec, retries)
        parsed = None if construe.error else parse_construal(construe.text)
        record = {
            "span_id": rows[0].metadata["span_id"],
            "raw_output": construe.text,
            "construal": parsed,
            "completion": {
                "error": construe.error,
                "cost": construe.cost,
                "prompt_tokens": construe.prompt_tokens,
                "completion_tokens": construe.completion_tokens,
                "actual_model": construe.actual_model,
                "provider": construe.provider,
            },
        }
        with construe_lock:
            with construe_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        if parsed is None:
            empty = Completion(
                text=construe.text,
                requested_model=MODEL_ID,
                error=construe.error or "Unparseable construal",
                cost=construe.cost,
                prompt_tokens=construe.prompt_tokens,
                completion_tokens=construe.completion_tokens,
                actual_model=construe.actual_model,
                provider=construe.provider,
                attempts=construe.attempts,
            )
            return [
                _result(
                    trial,
                    empty,
                    "",
                    scorer,
                    format_complete=False,
                    extra_meta={"construe_failed": True, "call_kind": "scene_draft"},
                )
                for trial in rows
            ]
        brief = render_scene_brief(parsed)
        register = render_ambiguity_register(parsed)
        examples = []
        # Rebuild examples from the template user block by asking the live draft
        # prompt constructor; the template already has the same examples.
        draft_messages = scene_draft_messages(
            items=items,
            examples=_examples_from_template(rows[0]),
            scene_brief=brief,
            ambiguity_register=register,
        )
        draft_spec = TrialSpec(
            trial_id=f"scene_draft|{rows[0].metadata['span_id']}",
            unit_id=rows[0].unit_id,
            arm="scene_brief",
            model=MODEL_ID,
            messages=draft_messages,
            source_text=rows[0].source_text,
            reference_text=rows[0].reference_text,
            line_number=rows[0].line_number,
            output_tag=None,
            require_output_tag=False,
            temperature=None,
            max_tokens=int(execution["span_max_tokens"]),
            reasoning_effort="none",
            metadata=rows[0].metadata,
        )
        draft = _complete(provider, draft_spec, retries)
        if draft.cost is not None or construe.cost is not None:
            draft.cost = (draft.cost or 0.0) + (construe.cost or 0.0)
        parsed_draft = (
            [""] * len(rows)
            if draft.error
            else parse_span_reply(draft.text, len(rows))
        )
        live_rows = []
        for trial in rows:
            live = TrialSpec(
                trial_id=trial.trial_id,
                unit_id=trial.unit_id,
                arm=trial.arm,
                model=trial.model,
                messages=draft_messages,
                source_text=trial.source_text,
                reference_text=trial.reference_text,
                line_number=trial.line_number,
                output_tag=None,
                require_output_tag=False,
                temperature=None,
                max_tokens=trial.max_tokens,
                reasoning_effort="none",
                metadata=trial.metadata,
            )
            live_rows.append(live)
        results = []
        for trial in live_rows:
            slot_completion = draft
            if int(trial.metadata["verse_slot"]) != 0:
                slot_completion = Completion(
                    text=draft.text,
                    requested_model=draft.requested_model,
                    actual_model=draft.actual_model,
                    provider=draft.provider,
                    prompt_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=draft.reasoning_tokens,
                    cost=0.0 if draft.cost is not None else None,
                    finish_reason=draft.finish_reason,
                    error=draft.error,
                    attempts=draft.attempts,
                    response_id=draft.response_id,
                )
            results.append(
                _result(
                    trial,
                    slot_completion,
                    parsed_draft[int(trial.metadata["verse_slot"])],
                    scorer,
                    format_complete=all(parsed_draft),
                    extra_meta={
                        "call_kind": "scene_draft",
                        "scene_brief": brief,
                        "ambiguity_register": parsed["openQuestions"],
                        "construal_closed": parsed["closed"],
                        "shared_span_call": True,
                    },
                )
            )
        return results

    finished = len(done)

    def execute(job):
        kind, span_id, payload = job
        if kind == "cell":
            return run_cell(payload)
        if kind == "span":
            return run_span("span_shared", payload)
        return run_scene(payload)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(execute, job): job for job in jobs}
        for future in as_completed(futures):
            rows = future.result()
            for row in rows:
                if row["trial_id"] in done:
                    continue
                store.append_trial(row)
                finished += 1
                status = "ok" if not row["completion"]["error"] else "failed"
                print(f"[{finished}/{len(trials)}] {row['trial_id']} {status}")

    print(f"Run complete: {store.run_dir}")


def _examples_from_template(trial: TrialSpec):
    from ebiblebench.retrieval import SearchResult

    user = trial.messages[1].content
    examples = []
    for line in user.splitlines():
        if not line.startswith("✓ "):
            continue
        source, target = line[2:].split(" → ", 1)
        examples.append(
            SearchResult(
                index=-1,
                line_number=0,
                source=json.loads(source),
                target=json.loads(target),
                score=0.0,
                coverage=0.0,
            )
        )
    if len(examples) != 10:
        raise ValueError("Could not recover the frozen ten examples from the template")
    return examples


if __name__ == "__main__":
    main()
