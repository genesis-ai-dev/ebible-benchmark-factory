#!/usr/bin/env python3
"""Score the frozen anomaly slice with one Jev call per unit."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmark-data" / "gold-corruption-jev-anomaly-v1"))

from detector import MODEL_ID, assert_no_gold, build_questions, build_state, flag_from_intact
from score import load_units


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
    rng = random.Random(20260917)
    rng.shuffle(unit_ids)
    if args.smoke:
        by_kind = {}
        for unit_id in unit_ids:
            kind = units[unit_id]["break_type"]
            by_kind.setdefault(kind, unit_id)
        unit_ids = [by_kind[kind] for kind in ("human", "omit", "char_edit", "wrong_language")]
        unit_ids = unit_ids[: args.smoke]
        print(f"Smoke run: {len(unit_ids)} units")
    questions = build_questions()
    if args.resume:
        run_dir = args.resume.expanduser().resolve()
    else:
        suffix = "smoke" if args.smoke else "jev"
        run_dir = (
            args.results_root.expanduser().resolve()
            / f"{_utc_stamp()}-luna-jev-anomaly-{suffix}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
    traces = run_dir / "traces.jsonl"
    done = _load_rows(traces)

    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": "luna-jev-anomaly",
                "model": MODEL_ID,
                "smoke_units": args.smoke or None,
                "planned_calls": len(unit_ids),
                "gold_used_for_selection": False,
                "intact_threshold": 0.5,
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
            try:
                result = client.system_one(state, questions)
                nouls = {
                    name: float(result.nouls[name].noul)
                    for name in ("intact", "missing_content", "typo", "wrong_language")
                }
                usage = getattr(result, "usage", None)
                row = {
                    "unit_id": unit_id,
                    "language_code": unit["language_code"],
                    "break_type": unit["break_type"],
                    "should_flag": unit["should_flag"],
                    "nouls": nouls,
                    "flag": flag_from_intact(nouls["intact"]),
                    "model": getattr(result, "model", MODEL_ID),
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "error": "",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as exc:  # noqa: BLE001
                row = {
                    "unit_id": unit_id,
                    "language_code": unit["language_code"],
                    "break_type": unit["break_type"],
                    "should_flag": unit["should_flag"],
                    "nouls": {},
                    "flag": False,
                    "model": MODEL_ID,
                    "input_tokens": None,
                    "error": str(exc),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            with traces.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[unit_id] = row
            status = row["error"] or f"flag={row['flag']} intact={row['nouls'].get('intact')}"
            print(f"[{index}/{len(unit_ids)}] {unit_id} {status}")
            time.sleep(0.05)

    print(f"Run complete: {run_dir}")


if __name__ == "__main__":
    main()
