#!/usr/bin/env python3
"""Run one or all frozen Jev screens."""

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

from common import load_units
from questions import MODEL_ID, SCREENS, assert_no_gold, build_questions, build_state, predict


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


def _pick_smoke(units: dict[str, dict], kinds: tuple[str, ...], limit: int) -> list[str]:
    chosen = {}
    for unit_id, unit in sorted(units.items()):
        chosen.setdefault(unit["break_type"], unit_id)
    order = [chosen[kind] for kind in kinds if kind in chosen]
    return order[:limit]


def run_screen(screen: str, smoke: int, yes: bool, results_root: Path, resume: Path | None) -> Path:
    if not yes:
        raise SystemExit("Refusing paid TypeSafe calls without --yes")
    try:
        from dotenv import load_dotenv

        load_dotenv(Path(__file__).resolve().parents[2] / ".env")
    except ImportError:
        pass
    if not os.environ.get("TYPESAFE_API_KEY"):
        raise SystemExit("TYPESAFE_API_KEY is not set")
    from typesafe_sdk import TypeSafeClient

    spec = SCREENS[screen]
    units = load_units(screen)
    unit_ids = sorted(units)
    random.Random(20260917).shuffle(unit_ids)
    if smoke:
        unit_ids = _pick_smoke(units, spec["kinds"], smoke)
        print(f"{screen} smoke: {len(unit_ids)} units")
    if resume:
        run_dir = resume.expanduser().resolve()
    else:
        suffix = "smoke" if smoke else "jev"
        run_dir = results_root.expanduser().resolve() / f"{_utc_stamp()}-luna-jev-{screen}-{suffix}"
        run_dir.mkdir(parents=True, exist_ok=True)
    traces = run_dir / "traces.jsonl"
    done = _load_rows(traces)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "name": f"luna-jev-{screen}",
                "screen": screen,
                "model": MODEL_ID,
                "smoke_units": smoke or None,
                "planned_calls": len(unit_ids),
                "gold_used_for_selection": False,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    questions = build_questions(screen)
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
                noul = float(result.nouls[spec["noul"]].noul)
                usage = getattr(result, "usage", None)
                row = {
                    "unit_id": unit_id,
                    "screen": screen,
                    "language_code": unit["language_code"],
                    "break_type": unit["break_type"],
                    "noul": noul,
                    "pred": predict(screen, noul),
                    "model": getattr(result, "model", MODEL_ID),
                    "input_tokens": getattr(usage, "input_tokens", None),
                    "error": "",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            except Exception as exc:  # noqa: BLE001
                row = {
                    "unit_id": unit_id,
                    "screen": screen,
                    "language_code": unit["language_code"],
                    "break_type": unit["break_type"],
                    "noul": None,
                    "pred": False,
                    "model": MODEL_ID,
                    "input_tokens": None,
                    "error": str(exc),
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                }
            with traces.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            done[unit_id] = row
            status = row["error"] or f"pred={row['pred']} noul={row['noul']}"
            print(f"[{index}/{len(unit_ids)}] {unit_id} {status}")
            time.sleep(0.05)
    print(f"Run complete: {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--screen", choices=[*SCREENS, "all"], default="all")
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--yes", action="store_true")
    parser.add_argument("--results-root", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    screens = list(SCREENS) if args.screen == "all" else [args.screen]
    if args.resume and len(screens) != 1:
        raise SystemExit("--resume needs one --screen")
    for screen in screens:
        run_screen(screen, args.smoke, args.yes, args.results_root, args.resume)


if __name__ == "__main__":
    main()
