"""Fresh paired Gata' test of repeated matched differential lexicon signals."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.differential_lexicon import DifferentialLexicon
from ebiblebench.models import Message, TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"
FINAL_SOURCE_MARKER = "Translate this next source verse:\n"
LEXICON_HEADING = "Repeated differential corpus signal:"


def _load_checked(plan: dict, name: str):
    item = plan["frozen_inputs"][name]
    path = (Path(__file__).parent / item["file"]).resolve()
    if file_sha256(path) != item["sha256"]:
        raise ValueError(f"Frozen input changed: {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _render_lexicon(entries: list[dict]) -> str:
    lines = [
        LEXICON_HEADING,
        "The following is a statistical, fallible lexical clue induced from "
        "several approved translations and source-matched controls. It is not a "
        "mandatory substitution. Preserve the final source meaning; use the clue "
        "only if its sense fits, and choose normal Gata' morphology.",
    ]
    for entry in entries:
        kind = "stem-like string" if entry["feature_kind"] == "prefix" else "observed token"
        positive_count = entry["positive_document_frequency"]
        positive_total = len(entry["selected_positive_indices"])
        control_count = entry["control_document_frequency"]
        control_total = len(entry["matched_control_indices"])
        forms = " / ".join(entry["attested_forms"])
        lines.append(
            f"- English focus `{entry['focus']}`: associated Gata' {kind} "
            f"`{entry['feature']}` ({positive_count}/{positive_total} matched WITH "
            f"translations versus {control_count}/{control_total} WITHOUT controls; "
            f"attested surface forms: `{forms}`)."
        )
    return "\n".join(lines)


def _insert_lexicon(messages, entries: list[dict]):
    user = messages[1]
    if user.content.count(FINAL_SOURCE_MARKER) != 1:
        raise ValueError("Unexpected final-source prompt structure")
    before, final = user.content.split(FINAL_SOURCE_MARKER)
    return messages[0], Message(
        "user",
        f"{before}{_render_lexicon(entries)}\n\n{FINAL_SOURCE_MARKER}{final}",
    )


def build_trials(context):
    plan = context.plan.data
    execution = plan["execution"]
    if execution["model"] != MODEL_ID or execution.get("reasoning_effort") != "none":
        raise ValueError("Screen requires exact Luna with reasoning disabled")
    if execution.get("temperature") is not None:
        raise ValueError("Temperature must be omitted")
    manifest = _load_checked(plan, "lexicon_manifest")
    rows_by_target = {int(row["target_index"]): row for row in manifest["rows"]}
    if len(context.units) != 10 or set(rows_by_target) != {
        unit.target_index for unit in context.units
    }:
        raise ValueError("Frozen lexicon rows and evaluation units differ")
    if any(len(row["entries"]) != 1 for row in rows_by_target.values()):
        raise ValueError("Fresh screen requires exactly one gated entry per unit")

    approved_rows = [
        (index, context.corpus.source_lines[index], context.corpus.target_lines[index])
        for index in sorted(context.approved_pool)
    ]
    lexicon = DifferentialLexicon(approved_rows)
    thresholds = dict(manifest["thresholds"])
    thresholds.pop("maximum_entries_per_unit")
    retrieval = plan["retrieval"]
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(retrieval["coverage_weight"]),
        max_restarts=int(retrieval["max_restarts"]),
    )
    pool_hash = hashlib.sha256(
        json.dumps(sorted(context.approved_pool), separators=(",", ":")).encode()
    ).hexdigest()
    trials = []
    for unit in context.units:
        record = context.corpus.record(unit.target_index)
        frozen = rows_by_target[unit.target_index]
        examples = retriever.search_by_index(
            unit.target_index,
            int(retrieval["examples"]),
            allowed_indices=context.approved_pool,
        )
        example_indices = [row.index for row in examples]
        if example_indices != frozen["baseline_indices"]:
            raise ValueError(f"Frozen baseline retrieval changed: {unit.unit_id}")
        entry = frozen["entries"][0]
        recomputed = lexicon.induce_matched(
            record.source,
            entry["focus"],
            excluded_indices=example_indices,
            **thresholds,
        )
        recomputed_json = (
            json.loads(json.dumps(asdict(recomputed))) if recomputed is not None else None
        )
        if recomputed_json != entry:
            raise ValueError(f"Frozen differential entry changed: {unit.unit_id}")
        messages = translation_messages(
            corpus=context.corpus,
            target_index=unit.target_index,
            examples=examples,
            source_language="English",
            target_language="Gata' (ISO gaq, Odia script)",
        )
        common = {
            "target_index": unit.target_index,
            "verse_reference": record.verse_reference,
            "language_code": "gaq",
            "language_name": "Gata'",
            "language_family": "Austroasiatic",
            "target_script": "Odia",
            "resource_tier": "sparse",
            "retrieval_strategy": "branching",
            "approved_pool_sha256": pool_hash,
            "example_indices": example_indices,
            "retrieved_example_count": 20,
            "fresh_outcome_blind_unit": True,
        }
        baseline = TrialSpec(
            trial_id=f"gold_20|{unit.unit_id}",
            unit_id=unit.unit_id,
            arm="gold_20",
            model=MODEL_ID,
            messages=messages,
            source_text=record.source,
            reference_text=record.target,
            line_number=record.line_number,
            temperature=None,
            max_tokens=int(execution["max_tokens"]),
            reasoning_effort="none",
            metadata={**common, "aid": "none", "lexicon_entry_count": 0},
        )
        trials.extend(
            [
                baseline,
                replace(
                    baseline,
                    trial_id=f"differential_lexicon|{unit.unit_id}",
                    arm="differential_lexicon",
                    messages=_insert_lexicon(messages, [entry]),
                    metadata={
                        **common,
                        "aid": "repeated_source_matched_differential_target_signal",
                        "lexicon_entry_count": 1,
                        "lexicon_entries": [entry],
                        "selection_uses_evaluation_target": False,
                    },
                ),
            ]
        )
    if len(trials) != 20:
        raise ValueError(f"Expected twenty paired calls; got {len(trials)}")
    return trials
