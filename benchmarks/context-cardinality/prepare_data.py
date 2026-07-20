#!/usr/bin/env python3
"""Freeze the approved pool and conservative prior-study exclusion set."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def identity(path: Path) -> dict[str, str]:
    return {
        "file": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("draft_contamination", type=Path)
    parser.add_argument("passage_context", type=Path)
    parser.add_argument("corrigibility_manifest", type=Path)
    parser.add_argument("--output-directory", type=Path, default=Path("data"))
    args = parser.parse_args()

    draft_path = args.draft_contamination.expanduser().resolve()
    passage_path = args.passage_context.expanduser().resolve()
    corrigibility_path = args.corrigibility_manifest.expanduser().resolve()
    draft = load(draft_path)
    passage = load(passage_path)
    corrigibility = load(corrigibility_path)

    approved = [int(index) for index in draft["selections"]["base_indices"]]
    passage_approved = [
        int(index) for index in passage["selections"]["base_indices"]
    ]
    if approved != passage_approved:
        raise ValueError("Prior studies do not share the same ordered approved pool")
    if len(approved) != 619 or len(set(approved)) != len(approved):
        raise ValueError("Expected 619 unique approved indices")

    draft_history = {int(index) for index in draft["selections"]["history_indices"]}
    draft_tests = {int(index) for index in draft["selections"]["test_indices"]}
    passage_history: set[int] = set()
    passage_targets: set[int] = set()
    for window in passage["selections"]["windows"]:
        passage_history.update(int(index) for index in window["history_indices"])
        passage_targets.add(int(window["target_index"]))
    corrigibility_targets = {
        int(unit["target_index"]) for unit in corrigibility["evaluation_units"]
    }
    excluded = (
        set(approved)
        | draft_history
        | draft_tests
        | passage_history
        | passage_targets
        | corrigibility_targets
    )

    output = args.output_directory.expanduser().resolve()
    approved_path = output / "approved_indices.json"
    excluded_path = output / "excluded_indices.json"
    write_json(approved_path, {"indices": approved})
    write_json(excluded_path, {"indices": sorted(excluded)})
    provenance = {
        "policy": (
            "Use the shared 619-item legacy gold pool for retrieval. Exclude that "
            "pool plus every history, test, passage-window, and evaluation target "
            "used by the three named prior studies."
        ),
        "inputs": {
            "draft_contamination": identity(draft_path),
            "passage_context": identity(passage_path),
            "corrigibility_manifest": identity(corrigibility_path),
        },
        "component_counts": {
            "approved_pool": len(approved),
            "draft_history": len(draft_history),
            "draft_tests": len(draft_tests),
            "passage_history": len(passage_history),
            "passage_targets": len(passage_targets),
            "corrigibility_targets": len(corrigibility_targets),
            "excluded_union": len(excluded),
        },
    }
    write_json(output / "provenance.json", provenance)


if __name__ == "__main__":
    main()
