#!/usr/bin/env python3
"""Compare Jev intact-noul flags to frozen L0003 on the same units."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark-data" / "gold-corruption-jev-anomaly-v1"))

from score import l0003_flags, score_flags


def _jev_flags(path: Path) -> dict[str, bool]:
    flags = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line:
            continue
        row = json.loads(line)
        if row.get("error"):
            continue
        flags[row["unit_id"]] = bool(row["flag"])
    return flags


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    run_dir = args.run_dir.expanduser().resolve()
    jev = score_flags(_jev_flags(run_dir / "traces.jsonl"))
    baseline = score_flags(l0003_flags())
    delta = jev["fitness"] - baseline["fitness"]
    payload = {
        "run_id": run_dir.name,
        "gold_used_for_selection": False,
        "primary": "intact_noul_lt_0.5",
        "jev": jev,
        "l0003": baseline,
        "jev_minus_l0003": delta,
        "promising": bool(
            jev["promising"]
            and jev["fitness_ci"][0] > baseline["fitness"]
        ),
    }
    (run_dir / "analysis.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    report = [
        "# Can Jev flag wrecked gold without seeing the unpublished verse?",
        "",
        f"Full estimate. Smoke is not included.",
        "",
        f"Jev fitness **{jev['fitness']:.3f}** `{[round(x, 3) for x in jev['fitness_ci']]}`.",
        f"L0003 on the same units **{baseline['fitness']:.3f}**.",
        f"Clean accuracy {jev['clean_accuracy']:.3f}. Wreck TPR {jev['wreck_tpr']:.3f}.",
        "",
        "See `benchmarks/luna-jev-anomaly/result.md`.",
        "",
    ]
    (run_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
