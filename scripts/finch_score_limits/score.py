"""Canonical fitness for gold-corruption detection.

The artifact must define:

    def flag(source, candidate, examples, corpus) -> bool

should_flag is false on the human verse and true on a broken copy.
Score is the mean of human accuracy and each break-type accuracy.

Default CLI is a smoke check. The driver evaluates sealed train
(keep) and val (observation only) in its own process. --practice and
--holdout remain aliases. --best PATH adds pile deltas versus that
artifact. A file or a folder (flag.py / candidate.py / champion.py)
is accepted.

Sealed scoring loads one language at a time and reloads the artifact
after each language so a module-level index cannot keep 37 Bibles.
FINCH_SCORE_SECONDS / FINCH_SCORE_MEM_BYTES cap the process.
"""
from __future__ import annotations

import gc
import json
import os
import resource
import signal
import sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path


def _norm(text: str) -> str:
    return " ".join((text or "").casefold().split())


def _fold(text: str) -> str:
    return "".join(ch for ch in _norm(text) if ch.isalnum())


class ProjectMemory(tuple):
    """Remaining project verses, plus exact/fold maps built once."""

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

CELLS = Path(__file__).with_name("cells.json")
MANIFEST = Path(__file__).with_name("corpus_manifest.json")
LOCKED = frozenset({"--practice", "--sealed", "--holdout", "--train", "--val"})
TRAIN_FLAGS = frozenset({"--train", "--practice", "--sealed"})
VAL_FLAGS = frozenset({"--val", "--holdout"})
HUMAN = "human"
BREAK_TYPES = (
    "wrong_verse",
    "omit",
    "neighbor_graft",
    "name_number",
    "char_edit",
)
ENTRY_NAMES = ("flag.py", "candidate.py", "champion.py")
DEFAULT_SECONDS = 240
DEFAULT_MEM_BYTES = 3 * 1024 * 1024 * 1024

SMOKE_CORPUS = (
    {"source": "The man walked.", "gold": "man-walk."},
    {"source": "The bird flew.", "gold": "bird-fly."},
    {"source": "The fish swam.", "gold": "fish-swim."},
    {"source": "The fire burned.", "gold": "fire-burn."},
)

SMOKE_EXAMPLES = [
    {"source": "The dog ran.", "gold": "dog-run."},
    {"source": "The woman stood.", "gold": "woman-stand."},
]

SMOKE = [
    {
        "break_type": HUMAN,
        "should_flag": False,
        "source": "The child sat down.",
        "candidate": "child-sit.",
        "examples": SMOKE_EXAMPLES,
        "corpus": SMOKE_CORPUS,
    },
    {
        "break_type": "wrong_verse",
        "should_flag": True,
        "source": "The child sat down.",
        "candidate": "man-walk.",
        "examples": SMOKE_EXAMPLES,
        "corpus": SMOKE_CORPUS,
    },
    {
        "break_type": "omit",
        "should_flag": True,
        "source": "The child sat down.",
        "candidate": "child.",
        "examples": SMOKE_EXAMPLES,
        "corpus": SMOKE_CORPUS,
    },
    {
        "break_type": "char_edit",
        "should_flag": True,
        "source": "The child sat down.",
        "candidate": "chxld-sit.",
        "examples": SMOKE_EXAMPLES,
        "corpus": SMOKE_CORPUS,
    },
]


def blocked_verse_ids(payload: dict) -> frozenset[str]:
    ids = set(payload.get("practice_verses") or [])
    ids.update(payload.get("holdout_verses") or [])
    for cell in payload.get("cells") or []:
        if cell.get("verse_id"):
            ids.add(cell["verse_id"])
    return frozenset(ids)


@lru_cache(maxsize=1)
def corpus_for(language: str, blocked: frozenset[str]) -> tuple[dict, ...]:
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    source = Path(man["source_file"]).read_text(encoding="utf-8").splitlines()
    target = Path(man["targets"][language]).read_text(encoding="utf-8").splitlines()
    vrefs = Path(man["vref_file"]).read_text(encoding="utf-8").splitlines()
    n = min(len(source), len(target), len(vrefs))
    rows = []
    for i in range(n):
        if vrefs[i].strip() in blocked:
            continue
        src, gold = source[i], target[i]
        if not src.strip() or not gold.strip():
            continue
        rows.append({"source": src, "gold": gold})
    return ProjectMemory(rows)


def _selected_cells(split: str) -> tuple[list[dict], frozenset[str]]:
    payload = json.loads(CELLS.read_text(encoding="utf-8"))
    if split == "val":
        source_split = "holdout"
        allowed = set(payload.get("val_verses") or payload.get("holdout_verses") or [])
    else:
        source_split = "practice"
        allowed = set(payload.get("train_verses") or payload.get("practice_verses") or [])
    blocked = blocked_verse_ids(payload)
    cells = [
        cell
        for cell in payload["cells"]
        if cell["split"] == source_split and cell.get("verse_id") in allowed
    ]
    return cells, blocked


def language_batches(split: str):
    if split == "smoke":
        yield "smoke", list(SMOKE)
        return
    if os.environ.get("FINCH_SEALED_OK") != "1":
        raise PermissionError("real evaluation cells are allocator-only")
    cells, blocked = _selected_cells(split)
    seen: list[str] = []
    for cell in cells:
        language = cell["language"]
        if language not in seen:
            seen.append(language)
    for language in seen:
        corpus = corpus_for(language, blocked)
        batch = []
        for cell in cells:
            if cell["language"] != language:
                continue
            view = dict(cell)
            view["corpus"] = corpus
            batch.append(view)
        yield language, batch
        del batch
        corpus_for.cache_clear()
        gc.collect()


def load_cells(split: str) -> list[dict]:
    out = []
    for _language, batch in language_batches(split):
        out.extend(batch)
    return out


def decide(flag, cell) -> bool:
    try:
        return bool(
            flag(cell["source"], cell["candidate"], cell["examples"], cell["corpus"])
        )
    except Exception:
        return False


def resolve_entry(path: Path) -> Path:
    if path.is_file():
        return path
    if path.is_dir():
        for name in ENTRY_NAMES:
            hit = path / name
            if hit.is_file():
                return hit
    raise FileNotFoundError(f"no flag entry in {path}")


def load_flag(artifact: str):
    path = resolve_entry(Path(artifact))
    namespace: dict = {}
    exec(compile(path.read_text(encoding="utf-8"), str(path), "exec"), namespace)
    return namespace["flag"]


def _decisions(flag, cells: list[dict]) -> tuple[list[tuple[str, bool, bool]], list[str]]:
    rows = []
    errors = []
    for index, cell in enumerate(cells):
        try:
            flagged = decide(flag, cell)
        except Exception as exc:
            flagged = False
            errors.append(f"cell {index}: {type(exc).__name__}")
        rows.append((cell["break_type"], flagged, bool(cell["should_flag"])))
    return rows, errors


def _piles(rows: list[tuple[str, bool, bool]]) -> dict[str, dict]:
    groups: dict[str, list[tuple[bool, bool]]] = defaultdict(list)
    for break_type, flagged, should in rows:
        groups[break_type].append((flagged, should))
    order = (HUMAN,) + BREAK_TYPES
    piles = {}
    for name in order:
        pair = groups.get(name)
        if not pair:
            continue
        n = len(pair)
        flagged = sum(1 for hit, _ in pair if hit)
        correct = sum(1 for hit, want in pair if hit == want)
        piles[name] = {
            "n": n,
            "flagged": flagged,
            "correct": correct,
            "accuracy": correct / n if n else 0.0,
        }
    return piles


def _delta(candidate_rows, best_rows) -> dict[str, dict]:
    grouped: dict[str, list[tuple[bool, bool, bool]]] = defaultdict(list)
    for (name, cand, should), (_, best, _) in zip(candidate_rows, best_rows):
        grouped[name].append((cand, best, should))
    out = {}
    for name, rows in grouped.items():
        if name == HUMAN:
            out[name] = {
                "newly_false_flagged": sum(
                    1 for cand, best, should in rows
                    if cand and not best and not should
                ),
                "newly_cleared": sum(
                    1 for cand, best, should in rows
                    if (not cand) and best and not should
                ),
            }
        else:
            out[name] = {
                "newly_caught": sum(
                    1 for cand, best, should in rows
                    if cand and not best and should
                ),
                "newly_missed": sum(
                    1 for cand, best, should in rows
                    if (not cand) and best and should
                ),
            }
    return out


def _result(split: str, rows, errors, best_rows=None) -> dict:
    piles = _piles(rows)
    by_type = {name: row["accuracy"] for name, row in piles.items()}
    n_by = {name: row["n"] for name, row in piles.items()}
    right_on_humans = piles.get(HUMAN, {}).get("accuracy", 0.0)
    broken = [name for name in BREAK_TYPES if name in piles]
    right_on_breaks = (
        sum(piles[name]["accuracy"] for name in broken) / len(broken)
        if broken else 0.0
    )
    categories = list(piles.values())
    score = (
        sum(row["accuracy"] for row in categories) / len(categories)
        if categories else 0.0
    )
    detail = {"piles": piles}
    if best_rows is not None and len(best_rows) == len(rows):
        detail["delta_vs_best"] = _delta(rows, best_rows)
    return {
        "task": "gold_corruption",
        "split": split,
        "score": score,
        "right_on_humans": right_on_humans,
        "right_on_breaks": right_on_breaks,
        "accuracy_by_break_type": by_type,
        "n_by_break_type": n_by,
        "detail": detail,
        "errors": errors,
    }


def evaluate(flag, split: str, best_flag=None) -> dict:
    rows, errors = [], []
    best_rows = [] if best_flag is not None else None
    for _language, batch in language_batches(split):
        part, err = _decisions(flag, batch)
        rows.extend(part)
        errors.extend(err)
        if best_flag is not None:
            bpart, _ = _decisions(best_flag, batch)
            best_rows.extend(bpart)
    return _result(split, rows, errors, best_rows)


def evaluate_artifact(artifact: str, split: str, best: str | None = None) -> dict:
    rows, errors = [], []
    best_rows = [] if best is not None else None
    for _language, batch in language_batches(split):
        flag = load_flag(artifact)
        part, err = _decisions(flag, batch)
        rows.extend(part)
        errors.extend(err)
        if best is not None:
            bpart, _ = _decisions(load_flag(best), batch)
            best_rows.extend(bpart)
        del flag
        gc.collect()
    return _result(split, rows, errors, best_rows)


def parse_args(argv: list[str]):
    artifact = argv[1]
    best = None
    flags = []
    index = 2
    while index < len(argv):
        if argv[index] == "--best":
            best = argv[index + 1]
            index += 2
            continue
        flags.append(argv[index])
        index += 1
    return artifact, best, set(flags)


def _limit_process() -> None:
    seconds = int(os.environ.get("FINCH_SCORE_SECONDS", DEFAULT_SECONDS))
    mem = int(os.environ.get("FINCH_SCORE_MEM_BYTES", DEFAULT_MEM_BYTES))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
    except (ValueError, OSError):
        pass
    if hasattr(signal, "SIGALRM"):
        def _on_alarm(_signum, _frame):
            raise TimeoutError(f"score exceeded {seconds}s")

        signal.signal(signal.SIGALRM, _on_alarm)
        signal.alarm(seconds)


def main() -> None:
    artifact, best, flags = parse_args(sys.argv)
    if flags & LOCKED and os.environ.get("FINCH_SEALED_OK") != "1":
        print(json.dumps({
            "task": "gold_corruption",
            "split": "denied",
            "score": 0.0,
            "errors": ["real splits are allocator-only; run with no flags for the smoke example"],
        }))
        return
    if flags & VAL_FLAGS:
        split = "val"
    elif flags & TRAIN_FLAGS:
        split = "train"
    else:
        split = "smoke"
    if split != "smoke":
        _limit_process()
    try:
        result = evaluate_artifact(artifact, split, best)
    except TimeoutError as exc:
        result = {
            "task": "gold_corruption",
            "split": split,
            "score": 0.0,
            "errors": [str(exc)],
        }
    except MemoryError:
        result = {
            "task": "gold_corruption",
            "split": split,
            "score": 0.0,
            "errors": ["score exceeded FINCH_SCORE_MEM_BYTES"],
        }
    except Exception as exc:
        result = {
            "task": "gold_corruption",
            "split": split,
            "score": 0.0,
            "errors": [f"load: {type(exc).__name__}"],
        }
    print(json.dumps(result))


if __name__ == "__main__":
    main()
