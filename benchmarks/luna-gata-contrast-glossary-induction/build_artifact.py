#!/usr/bin/env python3
"""Print the deterministic attested-glossary artifact for an induction run."""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from ebiblebench.corpus import file_sha256
from ebiblebench.experiment import load_experiment
from ebiblebench.glossary import attest_contiguous_form, parse_numbered_glossary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    benchmark = Path(__file__).parent.resolve()
    _, context, _ = load_experiment(benchmark)
    trials_path = args.run.expanduser().resolve() / "trials.jsonl"
    rows = [
        json.loads(line)
        for line in trials_path.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != 10 or any(row["completion"]["error"] for row in rows):
        raise ValueError("Artifact requires one complete successful ten-call run")

    artifact_rows = []
    accepted = skipped = rejected = 0
    for row in sorted(rows, key=lambda item: int(item["metadata"]["target_index"])):
        proposals = parse_numbered_glossary(row["translated_text"], 3)
        entries = []
        for number, (proposal, evidence) in enumerate(
            zip(proposals, row["metadata"]["contrast_evidence"]), 1
        ):
            positive = context.corpus.target_lines[int(evidence["positive_index"])]
            negative = unicodedata.normalize(
                "NFC", context.corpus.target_lines[int(evidence["negative_index"])]
            )
            form = attest_contiguous_form(proposal, positive)
            if proposal is None:
                reason = "model_skip"
                skipped += 1
            elif form is None:
                reason = "not_compact_literal_positive_span"
                rejected += 1
            else:
                reason = "accepted"
                accepted += 1
            entries.append(
                {
                    "number": number,
                    "focus": evidence["focus"],
                    "positive_index": int(evidence["positive_index"]),
                    "negative_index": int(evidence["negative_index"]),
                    "proposed_form": proposal,
                    "accepted_form": form,
                    "status": reason,
                    "accepted_form_absent_from_negative": (
                        form not in negative if form is not None else None
                    ),
                }
            )
        artifact_rows.append(
            {
                "target_index": int(row["metadata"]["target_index"]),
                "unit_id": row["unit_id"],
                "verse_reference": row["metadata"]["verse_reference"],
                "source_text": row["source_text"],
                "entries": entries,
            }
        )

    payload = {
        "schema_version": 1,
        "method": "model_proposed_machine_attested_contiguous_contrast_glossary",
        "induction_run_id": args.run.name,
        "induction_trials_sha256": file_sha256(trials_path),
        "evidence_manifest_sha256": context.plan.data["frozen_inputs"][
            "evidence_manifest"
        ]["sha256"],
        "evaluation_target_used_for_induction_or_filtering": False,
        "limits": {"maximum_words": 8, "maximum_characters": 80},
        "counts": {
            "units": len(artifact_rows),
            "proposals": accepted + skipped + rejected,
            "accepted": accepted,
            "model_skips": skipped,
            "machine_rejections": rejected,
        },
        "rows": artifact_rows,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
