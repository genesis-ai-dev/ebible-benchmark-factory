#!/usr/bin/env python3
"""Score one Jev screen run directory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import score_flags
from questions import SCREENS


def _flags(path: Path) -> dict[str, bool]:
    flags = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row.get("error"):
            continue
        flags[row["unit_id"]] = bool(row["pred"])
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    screen = manifest["screen"]
    scored = score_flags(screen, _flags(run_dir / "traces.jsonl"))
    payload = {
        "run_id": run_dir.name,
        "screen": screen,
        "gold_used_for_selection": False,
        "primary": SCREENS[screen]["noul"],
        **scored,
    }
    (run_dir / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (run_dir / "report.md").write_text(
        "\n".join(
            [
                f"# Jev {screen} screen",
                "",
                f"Fitness **{scored['fitness']:.3f}** `{[round(x, 3) for x in scored['fitness_ci']]}`.",
                f"Clean {scored['clean_accuracy']:.3f}. Positive {scored['positive_accuracy']:.3f}.",
                "See `benchmarks/luna-jev-screens/result.md`.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
