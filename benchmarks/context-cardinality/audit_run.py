#!/usr/bin/env python3
"""Audit pairing, nesting, and gold prompt contents in a completed run."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    args = parser.parse_args()
    run = args.run_directory.expanduser().resolve()
    manifest = load_json(run / "manifest.json")
    plan = manifest["plan"]
    counts = tuple(int(value) for value in plan["retrieval"]["counts"])
    expected_units = int(plan["sampling"]["sample_size"])
    source_lines = Path(manifest["corpus"]["source_file"]).read_text(
        encoding="utf-8"
    ).splitlines()
    target_lines = Path(manifest["corpus"]["target_file"]).read_text(
        encoding="utf-8"
    ).splitlines()
    rows = [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    approved = set(manifest["approved_pool_indices"])
    by_unit: dict[str, dict[int, dict]] = defaultdict(dict)
    checked_pairs = 0
    for row in rows:
        metadata = row["metadata"]
        count = int(metadata["retrieved_example_count"])
        if row["arm"] != f"gold_{count:02d}":
            raise ValueError(f"Arm/count mismatch: {row['trial_id']}")
        if count in by_unit[row["unit_id"]]:
            raise ValueError(f"Duplicate count for unit: {row['trial_id']}")
        by_unit[row["unit_id"]][count] = row
        if metadata["example_target_quality"] != "gold corpus reference":
            raise ValueError(f"Non-gold context label: {row['trial_id']}")
        if metadata["history_indices"]:
            raise ValueError(f"Passage history present: {row['trial_id']}")
        indices = metadata["example_indices"]
        if len(indices) != count or len(indices) != len(set(indices)):
            raise ValueError(f"Example count/uniqueness mismatch: {row['trial_id']}")
        if not set(indices).issubset(approved):
            raise ValueError(f"Example outside approved pool: {row['trial_id']}")
        if metadata["target_index"] in approved or metadata["target_index"] in indices:
            raise ValueError(f"Evaluation/retrieval leakage: {row['trial_id']}")
        user_prompt = next(
            message["content"] for message in row["messages"] if message["role"] == "user"
        )
        if row["source_text"] not in user_prompt:
            raise ValueError(f"Final source missing: {row['trial_id']}")
        for index in indices:
            expected = (
                f"Source: {source_lines[index].strip()}\n"
                f"Translation: {target_lines[index].strip()}"
            )
            if expected not in user_prompt:
                raise ValueError(
                    f"Prompt example does not match aligned gold row {index}: "
                    f"{row['trial_id']}"
                )
            checked_pairs += 1

    if len(by_unit) != expected_units:
        raise ValueError(f"Expected {expected_units} units; found {len(by_unit)}")
    for unit, unit_rows in by_unit.items():
        if tuple(sorted(unit_rows)) != counts:
            raise ValueError(f"Incomplete count curve for {unit}")
        hashes = {
            row["metadata"]["retrieval_prefix_sha256"]
            for row in unit_rows.values()
        }
        if len(hashes) != 1:
            raise ValueError(f"Retrieval prefix hash differs across arms for {unit}")
        for smaller in counts:
            for larger in counts:
                if smaller <= larger and unit_rows[smaller]["metadata"][
                    "example_indices"
                ] != unit_rows[larger]["metadata"]["example_indices"][:smaller]:
                    raise ValueError(
                        f"Retrievals are not nested for {unit}: {smaller}, {larger}"
                    )

    print(
        json.dumps(
            {
                "status": "passed",
                "run_id": manifest["run_id"],
                "trials": len(rows),
                "units": len(by_unit),
                "counts": list(counts),
                "gold_prompt_pairs_checked": checked_pairs,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
