#!/usr/bin/env python3
"""Score the frozen 8-draw pool with one Jev call per unit."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark-data" / "luna-sparse-panel-bon-v1"))

from selector import MODEL_ID, assert_no_gold, build_questions, build_state, selected_from_nouls
from score_selection import load_units


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _load_rows(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    return {
        json.loads(line)["unit_id"]: json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--results-root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if not args.yes:
        raise SystemExit("Refusing paid TypeSafe calls without --yes")
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except ImportError:
        pass
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is not set")

    from typesafe_sdk import TypeSafeClient

    units = load_units()
    unit_ids = sorted(units)
    if args.smoke:
        unit_ids = unit_ids[: args.smoke]
        print(f"Smoke run: {len(unit_ids)} units")
    questions = build_questions()
    if args.resume:
        run_dir = args.resume.expanduser().resolve()
    else:
        suffix = "smoke" if args.smoke else "jev"
        run_dir = (
            args.results_root.expanduser().resolve()
            / f"{_utc_stamp()}-luna-panel-jev-selector-{suffix}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
    traces = run_dir / "traces.jsonl"
    done = _load_rows(traces)

    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": "luna-panel-jev-selector",
                "model": MODEL_ID,
                "smoke_units": args.smoke or None,
                "planned_calls": len(unit_ids),
                "gold_used_for_selection": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    with TypeSafeClient(model=MODEL_ID) as client:
        for index, unit_id in enumerate(unit_ids, start=1):
            if unit_id in done and not done[unit_id].get("error"):
                print(f"[{index}/{len(unit_ids)}] {unit_id} resume")
                continue
            unit = units[unit_id]
            state = build_state(unit)
            assert_no_gold(state, unit)
            error = ""
            try:
                result = client.system_one(state, questions)
                nouls = {
                    f"adequate_{number}": float(result.nouls[f"adequate_{number}"].noul)
                    for number in range(1, 9)
                }
                choice = str(result.choices["best"].choice)
                selected = selected_from_nouls(nouls)
                actual_model = getattr(result, "model", MODEL_ID)
                usage = getattr(result, "usage", None)
                row = {
                    "unit_id": unit_id,
                    "language_code": unit["language_code"],
                    "selected_candidate": selected,
                    "choice_candidate": int(choice) if choice.isdigit() else 0,
                    "nouls": nouls,
                    "choice": choice,
                    "choice_confidence": float(result.choices["best"].confidence),
                    "model": actual_model,
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "error": "",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as exc:  # noqa: BLE001
                error = str(exc)
                row = {
                    "unit_id": unit_id,
                    "language_code": unit["language_code"],
                    "selected_candidate": 0,
                    "choice_candidate": 0,
                    "nouls": {},
                    "choice": "",
                    "choice_confidence": None,
                    "model": MODEL_ID,
                    "input_tokens": None,
                    "error": error,
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            with traces.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[unit_id] = row
            status = row["error"] or f"noul={row['selected_candidate']} choice={row['choice']}"
            print(f"[{index}/{len(unit_ids)}] {unit_id} {status}")
            time.sleep(0.05)

    choices = run_dir / "choices.jsonl"
    choices.write_text(
        "".join(
            json.dumps(
                {
                    "unit_id": unit_id,
                    "selected_candidate": done[unit_id]["selected_candidate"],
                    "choice_candidate": done[unit_id]["choice_candidate"],
                }
            )
            + "\n"
            for unit_id in unit_ids
        ),
        encoding="utf-8",
    )
    print(f"Run complete: {run_dir}")


if __name__ == "__main__":
    main()
