"""Build sealed Finch cells.json from a gold-corruption extract."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

from ebiblebench.sampling import stable_seed


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def split_verses(verses: list[dict], seed: int, holdout_per_stratum: int = 4) -> tuple[list[str], list[str]]:
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for verse in verses:
        by_stratum[verse["stratum"]].append(verse["verse_id"])
    practice, holdout = [], []
    for name, ids in sorted(by_stratum.items()):
        chosen = list(ids)
        random.Random(stable_seed(seed, "split", name)).shuffle(chosen)
        holdout.extend(chosen[:holdout_per_stratum])
        practice.extend(chosen[holdout_per_stratum:])
    return practice, holdout


def train_subset(practice: list[str], verses: list[dict], seed: int) -> list[str]:
    wanted = set(practice)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for verse in verses:
        if verse["verse_id"] in wanted:
            by_stratum[verse["stratum"]].append(verse["verse_id"])
    keep = set()
    for name, ids in sorted(by_stratum.items()):
        chosen = list(ids)
        random.Random(stable_seed(seed, "train-half", name)).shuffle(chosen)
        keep.update(chosen[: max(1, len(chosen) // 2)])
    return [verse_id for verse_id in practice if verse_id in keep]


def cells_for(language: str, rows: list[dict], split_of: dict[str, str]) -> list[dict]:
    cells = []
    seen_human = set()
    for row in rows:
        verse_id = row["verse_id"]
        split = split_of[verse_id]
        if verse_id not in seen_human:
            seen_human.add(verse_id)
            cells.append(
                {
                    "split": split,
                    "language": language,
                    "verse_id": verse_id,
                    "source": row["source"],
                    "candidate": row["gold"],
                    "should_flag": False,
                    "break_type": "human",
                    "examples": [],
                }
            )
        cells.append(
            {
                "split": split,
                "language": language,
                "verse_id": verse_id,
                "source": row["source"],
                "candidate": row["gold_corrupted"],
                "should_flag": True,
                "break_type": row["error_kind"],
                "examples": [],
            }
        )
    return cells


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260820)
    args = parser.parse_args()

    root = args.dataset.expanduser().resolve()
    verses = json.loads((root / "data" / "verses.json").read_text(encoding="utf-8"))
    languages = json.loads((root / "data" / "languages.json").read_text(encoding="utf-8"))
    practice, holdout = split_verses(verses["verses"], args.seed)
    train = train_subset(practice, verses["verses"], args.seed)
    split_of = {verse_id: "practice" for verse_id in practice}
    split_of.update({verse_id: "holdout" for verse_id in holdout})

    cells = []
    for language in languages["languages"]:
        rows = load_jsonl(root / "data" / "corruptions" / f"{language['code']}.jsonl")
        cells.extend(cells_for(language["code"], rows, split_of))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "source": str(root),
                "practice_verses": practice,
                "holdout_verses": holdout,
                "train_verses": train,
                "val_verses": holdout,
                "cells": cells,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    args.manifest.write_text(
        json.dumps(
            {
                "source_file": languages["source"]["file"],
                "vref_file": str(Path(languages["source"]["file"]).with_name("vref.txt")),
                "targets": {row["code"]: row["target_file"] for row in languages["languages"]},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "cells": len(cells),
                "practice_verses": len(practice),
                "train_verses": len(train),
                "val_verses": len(holdout),
                "output": str(args.output),
            }
        )
    )


if __name__ == "__main__":
    main()
