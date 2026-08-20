"""Fitness for gold-corruption detectors: flag the broken copy, leave the human verse."""

from __future__ import annotations

import gc
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from .corpus import CorpusPair
from .corruptions import ERROR_KINDS

HUMAN = "human"

Detector = Callable[["Item"], bool]


def _norm(text: str) -> str:
    return " ".join((text or "").casefold().split())


def _fold(text: str) -> str:
    return "".join(ch for ch in _norm(text) if ch.isalnum())


class ProjectMemory(tuple):
    """The remaining project: one row per verse, plus exact/fold maps.

    Still a sequence of ``{"source", "gold"}`` dicts. ``by_gold`` / ``by_fold``
    are built once so a detector does not have to walk the whole Bible to
    ask “is this some other gold?”
    """

    by_gold: dict[str, tuple[str, ...]]
    by_fold: dict[str, tuple[str, ...]]

    def __new__(cls, rows: list[dict[str, str]]):
        return super().__new__(cls, rows)

    def __init__(self, rows: list[dict[str, str]]):
        golds: dict[str, list[str]] = defaultdict(list)
        folds: dict[str, list[str]] = defaultdict(list)
        for row in self:
            source = row["source"]
            golds[_norm(row["gold"])].append(source)
            folded = _fold(row["gold"])
            if folded:
                folds[folded].append(source)
        self.by_gold = {key: tuple(value) for key, value in golds.items()}
        self.by_fold = {key: tuple(value) for key, value in folds.items()}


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


def pile_metrics(detector: Detector, items: list[Item]) -> dict[str, int | float]:
    if not items:
        return {"n": 0, "flagged": 0, "correct": 0, "accuracy": 0.0}
    flagged = 0
    correct = 0
    for item in items:
        hit = decide(detector, item)
        if hit:
            flagged += 1
        if hit == item.should_flag:
            correct += 1
    return {
        "n": len(items),
        "flagged": flagged,
        "correct": correct,
        "accuracy": correct / len(items),
    }


def fitness(detector: Detector, items: list[Item]) -> float:
    groups: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        groups[item.break_type].append(item)
    if not groups:
        return 0.0
    return sum(accuracy(detector, group) for group in groups.values()) / len(groups)


def from_flag(flag) -> Detector:
    def detector(item: Item) -> bool:
        return flag(item.source, item.text, item.examples, item.corpus)

    return detector


def load_flag(artifact: str | Path):
    namespace: dict[str, Any] = {}
    path = Path(artifact)
    if path.is_dir():
        for name in ("flag.py", "candidate.py", "champion.py"):
            hit = path / name
            if hit.is_file():
                path = hit
                break
        else:
            raise ValueError(f"{artifact} has no flag.py/candidate.py/champion.py")
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    if "flag" not in namespace:
        raise ValueError(f"{path} does not define flag(source, candidate, examples, corpus)")
    return namespace["flag"]


def _items_for_language(
    language: dict,
    *,
    source_file: str,
    vref: Path,
    eval_indices: set[int],
    rows_path: Path,
) -> list[Item]:
    corpus_pair = CorpusPair.load(source_file, language["target_file"], vref)
    corpus = ProjectMemory(
        [
            {"source": corpus_pair.source_lines[index], "gold": corpus_pair.target_lines[index]}
            for index in corpus_pair.valid_indices
            if index not in eval_indices
        ]
    )
    items: list[Item] = []
    seen_human: set[int] = set()
    for line in rows_path.read_text(encoding="utf-8").splitlines():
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


def iter_language_items(dataset: str | Path) -> Iterator[tuple[str, list[Item]]]:
    root = Path(dataset).expanduser().resolve()
    languages = json.loads((root / "data" / "languages.json").read_text(encoding="utf-8"))
    verses = json.loads((root / "data" / "verses.json").read_text(encoding="utf-8"))["verses"]
    eval_indices = {verse["index"] for verse in verses}
    source_file = languages["source"]["file"]
    vref = Path(source_file).with_name("vref.txt")
    for language in languages["languages"]:
        items = _items_for_language(
            language,
            source_file=source_file,
            vref=vref,
            eval_indices=eval_indices,
            rows_path=root / "data" / "corruptions" / f"{language['code']}.jsonl",
        )
        yield language["code"], items
        del items
        gc.collect()


def load_items(dataset: str | Path) -> list[Item]:
    items: list[Item] = []
    for _language, pack in iter_language_items(dataset):
        items.extend(pack)
    return items


def evaluate(detector: Detector, items: list[Item]) -> dict[str, Any]:
    groups: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        groups[item.break_type].append(item)
    order = (HUMAN,) + ERROR_KINDS
    piles = {
        break_type: pile_metrics(detector, groups[break_type])
        for break_type in order
        if break_type in groups
    }
    by_type = {break_type: row["accuracy"] for break_type, row in piles.items()}
    return {
        "fitness": (
            sum(row["accuracy"] for row in piles.values()) / len(piles)
            if piles else 0.0
        ),
        "accuracy_by_break_type": by_type,
        "n_by_break_type": {break_type: row["n"] for break_type, row in piles.items()},
        "detail": {"piles": piles},
    }


def joint_from_language_results(by_language: dict[str, dict[str, Any]]) -> dict[str, Any]:
    merged: dict[str, dict[str, int]] = {}
    for result in by_language.values():
        for kind, pile in result["detail"]["piles"].items():
            hit = merged.setdefault(kind, {"n": 0, "flagged": 0, "correct": 0})
            hit["n"] += int(pile["n"])
            hit["flagged"] += int(pile["flagged"])
            hit["correct"] += int(pile["correct"])
    order = (HUMAN,) + ERROR_KINDS
    piles = {}
    for kind in order:
        hit = merged.get(kind)
        if not hit:
            continue
        piles[kind] = {
            **hit,
            "accuracy": hit["correct"] / hit["n"] if hit["n"] else 0.0,
        }
    by_type = {kind: row["accuracy"] for kind, row in piles.items()}
    return {
        "fitness": (
            sum(row["accuracy"] for row in piles.values()) / len(piles)
            if piles else 0.0
        ),
        "accuracy_by_break_type": by_type,
        "n_by_break_type": {kind: row["n"] for kind, row in piles.items()},
        "detail": {"piles": piles},
    }


def evaluate_by_language(detector: Detector, items: list[Item]) -> dict[str, Any]:
    grouped: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        grouped[item.language].append(item)
    by_language = {
        language: evaluate(detector, pack)
        for language, pack in grouped.items()
    }
    result = joint_from_language_results(by_language)
    result["by_language"] = by_language
    return result


def score_artifact(artifact: str | Path, dataset: str | Path) -> dict[str, Any]:
    by_language = {}
    for language, items in iter_language_items(dataset):
        by_language[language] = evaluate(from_flag(load_flag(artifact)), items)
    result = joint_from_language_results(by_language)
    result["by_language"] = by_language
    result["artifact"] = str(Path(artifact))
    result["dataset"] = str(Path(dataset))
    return result
