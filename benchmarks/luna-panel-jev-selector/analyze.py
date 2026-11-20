#!/usr/bin/env python3
"""Score Jev noul-argmax and listwise Choice against the frozen pool."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark-data" / "luna-sparse-panel-bon-v1"))

from score_selection import score_choices


def _map(path: Path, field: str) -> dict[str, int]:
    return {
        json.loads(line)["unit_id"]: int(json.loads(line)[field])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    choices = run_dir / "choices.jsonl"
    noul = score_choices(_map(choices, "selected_candidate"))
    listed = score_choices(_map(choices, "choice_candidate"))
    payload = {
        "run_id": run_dir.name,
        "gold_used_for_selection": False,
        "primary": "noul_argmax",
        "noul_argmax": noul,
        "listwise_choice": listed,
    }
    (run_dir / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
