#!/usr/bin/env python3
"""Import a frozen raw-draft bank from the legacy Silver Path artifact."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def write_json(path: Path, payload) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output_directory", type=Path)
    args = parser.parse_args()

    artifact = args.artifact.expanduser().resolve()
    output = args.output_directory.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    raw_bytes = artifact.read_bytes()
    payload = json.loads(raw_bytes)
    selections = payload["selections"]
    drafts = sorted(payload["history_drafts"], key=lambda row: row["line_number"])
    history_indices = sorted(selections["history_indices"])
    draft_indices = [row["line_number"] - 1 for row in drafts]
    if draft_indices != history_indices:
        raise ValueError("History drafts do not match the frozen history selection")
    if any(not row.get("draft_text") for row in drafts):
        raise ValueError("The legacy context bank contains an empty draft")

    bank_path = output / "frozen_context.jsonl"
    rows = []
    for row in drafts:
        rows.append(
            {
                "index": row["line_number"] - 1,
                "line_number": row["line_number"],
                "source_text": row["source_text"],
                "gold_translation": row["target_reference"],
                "raw_translation": row["draft_text"],
                "draft_chrf": row["chrf"],
                "draft_bleu": row["bleu"],
                "draft_ter": row["ter"],
                "generator_model": row.get("actual_model", ""),
                "generator_provider": row.get("provider", ""),
                "generation_example_line_numbers": row.get(
                    "example_line_numbers", []
                ),
            }
        )
    bank_path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    write_json(output / "context_indices.json", history_indices)
    prior_indices = sorted(
        set(selections["base_indices"])
        | set(selections["history_indices"])
        | set(selections["test_indices"])
    )
    write_json(output / "prior_study_indices.json", prior_indices)
    write_json(
        output / "provenance.json",
        {
            "legacy_artifact": artifact.name,
            "legacy_artifact_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "context_bank_sha256": hashlib.sha256(bank_path.read_bytes()).hexdigest(),
            "context_count": len(rows),
            "excluded_prior_indices": len(prior_indices),
            "legacy_config": payload["config"],
            "preparation_policy": (
                "Each frozen raw target was generated once by qwen/qwen3.5-9b "
                "from 15 gold examples retrieved from the legacy 619-item approved pool."
            ),
        },
    )


if __name__ == "__main__":
    main()
