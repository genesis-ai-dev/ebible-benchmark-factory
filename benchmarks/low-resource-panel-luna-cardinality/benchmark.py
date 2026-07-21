"""Paired GPT-5.6 Luna cardinality test at 10, 15, and 20 gold examples."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

from ebiblebench.corpus import CorpusPair, file_sha256
from ebiblebench.models import TrialSpec
from ebiblebench.prompts import translation_messages
from ebiblebench.retrieval import BranchingBM25


MODEL_ID = "openai/gpt-5.6-luna"
COUNTS = (10, 15, 20)


def _load_parent_rows(plan: dict) -> dict[tuple[str, int], dict]:
    parent = plan["extension_parent"]
    path = (Path(__file__).parent / parent["trials_file"]).resolve()
    if file_sha256(path) != parent["trials_sha256"]:
        raise ValueError("Stored Luna parent trials differ from the frozen hash")
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != 40 or {row["arm"] for row in rows} != {"luna56"}:
        raise ValueError("Parent run must be the exact 40-call Luna panel")
    selected = {
        (row["metadata"]["language_code"], int(row["metadata"]["target_index"])): row
        for row in rows
        if int(row["metadata"]["retrieved_example_count"]) == 10
    }
    if len(selected) != 24:
        raise ValueError("Parent Luna run must contain 24 ten-example rows")
    return selected


def _load_panel(context):
    plan = context.plan.data
    panel = list(plan["language_panel"])
    configured_targets = {
        str(Path(path).expanduser().resolve())
        for path in plan["corpus"]["target_files"]
    }
    panel_targets = {
        str(Path(language["target_file"]).expanduser().resolve())
        for language in panel
    }
    if configured_targets != panel_targets:
        raise ValueError("corpus.target_files and language_panel targets must match")

    source = context.plan.corpus_path("source_file")
    references = context.plan.corpus_path("verse_reference_file")
    assert source is not None
    loaded = []
    for language in panel:
        target = Path(language["target_file"]).expanduser().resolve()
        corpus = CorpusPair.load(source, target, references)
        required = set(context.approved_pool) | {
            unit.target_index for unit in context.units
        }
        invalid = sorted(required.difference(corpus.valid_index_set))
        if invalid:
            raise ValueError(
                f"{language['code']} is missing frozen panel indices: {invalid[:5]}"
            )
        loaded.append((language, corpus, file_sha256(target)))
    return loaded


def build_trials(context):
    plan = context.plan.data
    counts = tuple(int(count) for count in plan["retrieval"]["counts"])
    if counts != COUNTS:
        raise ValueError("This frozen benchmark compares exactly 10, 15, and 20")
    if plan["execution"]["model"] != MODEL_ID:
        raise ValueError("The exact Luna model ID changed")

    parent_rows = _load_parent_rows(plan)
    languages = _load_panel(context)
    verses_per_language = int(plan["sampling"]["verses_per_language"])
    if len(context.units) != len(languages) * verses_per_language:
        raise ValueError("The frozen multilingual assignment changed")

    maximum = int(plan["retrieval"]["max_examples"])
    if maximum != 20:
        raise ValueError("The frozen maximum must be 20 examples")
    retriever = BranchingBM25(
        context.corpus,
        coverage_weight=float(plan["retrieval"]["coverage_weight"]),
        max_restarts=int(plan["retrieval"]["max_restarts"]),
    )
    execution = plan["execution"]
    trials = []

    for language_number, (language, corpus, target_sha256) in enumerate(
        languages, start=1
    ):
        start = (language_number - 1) * verses_per_language
        assigned_units = context.units[start : start + verses_per_language]
        code = str(language["code"])

        for verse_slot, unit in enumerate(assigned_units, start=1):
            templates = retriever.search_by_index(
                unit.target_index,
                maximum,
                allowed_indices=context.approved_pool,
            )
            if len(templates) != maximum:
                raise ValueError(
                    f"Expected {maximum} examples for {code}/{unit.target_index}; "
                    f"got {len(templates)}"
                )
            example_indices = [example.index for example in templates]
            parent = parent_rows[(code, unit.target_index)]
            parent_examples = [
                int(index) for index in parent["metadata"]["example_indices"]
            ]
            if example_indices[:10] != parent_examples:
                raise ValueError(
                    f"Recomputed top-10 prefix differs from stored Luna for "
                    f"{code}/{unit.target_index}"
                )
            full_prefix_hash = hashlib.sha256(
                json.dumps(example_indices, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            localized_examples = [
                replace(example, target=corpus.target_lines[example.index].strip())
                for example in templates
            ]
            record = corpus.record(unit.target_index)
            source_block_id = (
                f"lang-{language_number:02d}-{code}-verse-{verse_slot:02d}-"
                f"line-{unit.target_index + 1:05d}"
            )
            max_tokens = int(
                execution["non_latin_max_tokens"]
                if language["script"] != "Latin"
                else execution["max_tokens"]
            )

            for count in counts:
                messages = translation_messages(
                    corpus=corpus,
                    target_index=unit.target_index,
                    examples=localized_examples[:count],
                    source_language="English",
                    target_language=(
                        f"{language['name']} (ISO {code}, "
                        f"{language['script']} script)"
                    ),
                )
                trial = TrialSpec(
                    trial_id=f"k{count:02d}|{source_block_id}",
                    unit_id=source_block_id,
                    arm=f"k{count:02d}",
                    model=MODEL_ID,
                    messages=messages,
                    source_text=record.source,
                    reference_text=record.target,
                    line_number=record.line_number,
                    temperature=None,
                    max_tokens=max_tokens,
                    reasoning_effort="none",
                    metadata={
                        "target_index": unit.target_index,
                        "verse_reference": record.verse_reference,
                        "example_indices": example_indices[:count],
                        "history_indices": [],
                        "history_mode": "none",
                        "retrieval_strategy": "branching",
                        "retrieved_example_count": count,
                        "retrieval_prefix_sha256": full_prefix_hash,
                        "example_target_quality": "approved gold corpus reference",
                        "source_block_id": source_block_id,
                        "verse_slot_within_language": verse_slot,
                        "language_code": code,
                        "language_name": language["name"],
                        "language_family": language["family"],
                        "language_macroarea": language["macroarea"],
                        "target_script": language["script"],
                        "target_file": str(corpus.target_path),
                        "target_sha256": target_sha256,
                        "model_key": "luna56",
                        "model_label": "GPT-5.6 Luna",
                        "model_reasoning_effort": "none",
                        "effective_max_tokens": max_tokens,
                        "panel_resource_proxy": "absent from FLORES-200",
                        "cardinality_parent_run_id": plan["extension_parent"][
                            "run_id"
                        ],
                        "cardinality_parent_k10_prompt_hash": parent["prompt_hash"],
                        "cardinality_parent_trials_sha256": plan[
                            "extension_parent"
                        ]["trials_sha256"],
                    },
                )
                if count == 10 and trial.prompt_hash != parent["prompt_hash"]:
                    raise ValueError(
                        f"Reconstructed k=10 prompt differs for {source_block_id}"
                    )
                trials.append(trial)

    if len(trials) != 72:
        raise ValueError(f"Expected 72 paired trials; got {len(trials)}")
    return trials
