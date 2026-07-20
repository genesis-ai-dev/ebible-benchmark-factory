#!/usr/bin/env python3
"""Audit pairing, completeness, hashes, and provider metadata for a stored run."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.run_dir / "manifest.json").read_text(encoding="utf-8"))
    rows = [
        json.loads(line)
        for line in (args.run_dir / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    by_arm = defaultdict(set)
    for row in rows:
        by_arm[row["arm"]].add(row["unit_id"])
    paired = len({frozenset(units) for units in by_arm.values()}) <= 1
    payload = {
        "run_id": manifest["run_id"],
        "status": manifest["status"],
        "trial_count": len(rows),
        "arm_counts": dict(Counter(row["arm"] for row in rows)),
        "paired_unit_sets": paired,
        "failures": sum(bool(row["completion"]["error"]) for row in rows),
        "providers": dict(Counter(row["completion"]["provider"] for row in rows)),
        "actual_models": dict(
            Counter(row["completion"]["actual_model"] for row in rows)
        ),
        "plan_signature": manifest["plan_signature"],
        "trial_signature": manifest["trial_signature"],
        "validation_errors": manifest["validation"]["errors"],
    }
    print(json.dumps(payload, indent=2))
    if not paired or payload["validation_errors"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
