"""Fitness for gold-corruption detectors: flag the broken copy, leave the human verse."""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .corpus import CorpusPair
from .corruptions import ERROR_KINDS

HUMAN = "human"

Detector = Callable[["Item"], bool]


@dataclass(frozen=True)
class Item:
    source: str
    text: str
    should_flag: bool
    break_type: str
    examples: tuple[dict, ...]
    corpus: tuple[dict, ...]
    language: str = ""
    verse_id: str = ""


def decide(detector: Detector, item: Item) -> bool:
    try:
        return bool(detector(item))
    except Exception:
        return False


def accuracy(detector: Detector, items: list[Item]) -> float:
    if not items:
        return 0.0
    hits = sum(decide(detector, item) == item.should_flag for item in items)
    return hits / len(items)


def fitness(detector: Detector, items: list[Item]) -> float:
    humans = [item for item in items if item.break_type == HUMAN]
    broken: dict[str, list[Item]] = {}
    for item in items:
        if item.break_type != HUMAN:
            broken.setdefault(item.break_type, []).append(item)
    if not humans or not broken:
        return accuracy(detector, items)
    right_on_humans = accuracy(detector, humans)
    right_on_breaks = sum(accuracy(detector, group) for group in broken.values()) / len(broken)
    return (right_on_humans + right_on_breaks) / 2


def from_flag(flag) -> Detector:
    def detector(item: Item) -> bool:
        return flag(item.source, item.text, list(item.examples), list(item.corpus))

    return detector


def load_flag(artifact: str | Path):
    namespace: dict[str, Any] = {}
    path = Path(artifact)
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    if "flag" not in namespace:
        raise ValueError(f"{path} does not define flag(source, candidate, examples, corpus)")
    return namespace["flag"]


def load_items(dataset: str | Path) -> list[Item]:
    root = Path(dataset).expanduser().resolve()
    languages = json.loads((root / "data" / "languages.json").read_text(encoding="utf-8"))
    verses = json.loads((root / "data" / "verses.json").read_text(encoding="utf-8"))["verses"]
    eval_indices = {verse["index"] for verse in verses}
    source_file = languages["source"]["file"]
    vref = Path(source_file).with_name("vref.txt")
    items: list[Item] = []
    for language in languages["languages"]:
        corpus_pair = CorpusPair.load(source_file, language["target_file"], vref)
        corpus = tuple(
            {"source": corpus_pair.source_lines[index], "gold": corpus_pair.target_lines[index]}
            for index in corpus_pair.valid_indices
            if index not in eval_indices
        )
        seen_human: set[int] = set()
        path = root / "data" / "corruptions" / f"{language['code']}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row["index"] not in seen_human:
                seen_human.add(row["index"])
                items.append(
                    Item(
                        source=row["source"],
                        text=row["gold"],
                        should_flag=False,
                        break_type=HUMAN,
                        examples=(),
                        corpus=corpus,
                        language=row["language"],
                        verse_id=row["verse_id"],
                    )
                )
            items.append(
                Item(
                    source=row["source"],
                    text=row["gold_corrupted"],
                    should_flag=True,
                    break_type=row["error_kind"],
                    examples=(),
                    corpus=corpus,
                    language=row["language"],
                    verse_id=row["verse_id"],
                )
            )
    return items


def evaluate(detector: Detector, items: list[Item]) -> dict[str, Any]:
    groups: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        groups[item.break_type].append(item)
    order = (HUMAN,) + ERROR_KINDS
    by_type = {
        break_type: accuracy(detector, groups[break_type])
        for break_type in order
        if break_type in groups
    }
    return {
        "fitness": fitness(detector, items),
        "accuracy_by_break_type": by_type,
        "n_by_break_type": {break_type: len(groups[break_type]) for break_type in by_type},
    }


def score_artifact(artifact: str | Path, dataset: str | Path) -> dict[str, Any]:
    items = load_items(dataset)
    result = evaluate(from_flag(load_flag(artifact)), items)
    result["artifact"] = str(Path(artifact))
    result["dataset"] = str(Path(dataset))
    return result
