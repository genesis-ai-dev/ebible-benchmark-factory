#!/usr/bin/env python3
"""Freeze a cost-capped subset from the original randomized evaluation order."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference_manifest", type=Path)
    parser.add_argument("--count", type=int, default=50)
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    args = parser.parse_args()
    manifest_path = args.reference_manifest.expanduser().resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    units = manifest["evaluation_units"]
    if args.count < 2 or args.count > len(units):
        raise ValueError("Count must select at least two and no more than all units")
    selected = units[: args.count]
    indices = [int(unit["target_index"]) for unit in selected]
    if len(indices) != len(set(indices)):
        raise ValueError("Reference manifest contains duplicate evaluation targets")

    output = args.output_directory.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_indices.json").write_text(
        json.dumps({"indices": indices}, indent=2) + "\n",
        encoding="utf-8",
    )
    provenance = {
        "selection_policy": (
            f"First {len(indices)} units in the original randomized "
            f"{len(units)}-unit manifest order; "
            "selection is independent of stored model outcomes."
        ),
        "reference_run_id": manifest["run_id"],
        "reference_manifest_file": manifest_path.name,
        "reference_manifest_sha256": hashlib.sha256(
            manifest_path.read_bytes()
        ).hexdigest(),
        "selected_unit_count": len(indices),
        "selected_unit_ids": [unit["unit_id"] for unit in selected],
    }
    (output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
