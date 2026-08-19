"""Gold extracts and 10-shot drafts under redacted parallel-corpus memory."""

from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from .canon import NT_BOOKS, book_code
from .corpus import CorpusPair, file_sha256, normalize_text
from .prompts import parse_tagged_output, translation_messages
from .providers import CompletionProvider, OpenRouterProvider
from .retrieval import BM25Retriever, BranchingBM25
from .sampling import stable_seed

STRATA = {
    "gospels": {"MAT", "MRK", "LUK", "JHN"},
    "acts": {"ACT"},
    "pauline": {
        "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL", "1TH",
        "2TH", "1TI", "2TI", "TIT", "PHM",
    },
    "general_epistles": {
        "HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD",
    },
    "revelation": {"REV"},
}


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    return value


def load_dataset_plan(dataset: str | Path) -> dict[str, Any]:
    _load_dotenv()
    path = Path(dataset).expanduser().resolve() / "plan.yaml"
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Dataset plan must be a YAML mapping")
    return _expand(payload)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def gold_row(*, language: str, index: int, verse_id: str, source: str, gold: str) -> dict:
    return {
        "language": language,
        "index": index,
        "verse_id": verse_id,
        "source": source,
        "gold": gold,
    }


def example_payload(corpus: CorpusPair, index: int) -> dict:
    record = corpus.record(index)
    return {
        "index": record.index,
        "verse_id": record.verse_reference,
        "source": record.source,
        "gold": record.target,
    }


def redacted_from_pool(pool: list[int], available: list[int]) -> list[int]:
    kept = set(available)
    return [index for index in pool if index not in kept]


def generation_row(
    *,
    keep_fraction: float,
    available_indices: list[int],
    redacted_indices: list[int],
    examples: list[dict],
    output: str,
    model: str,
    prompt_hash: str,
    error: str | None = None,
) -> dict:
    return {
        "keep_fraction": keep_fraction,
        "redacted_fraction": round(1.0 - keep_fraction, 4),
        "available_count": len(available_indices),
        "available_indices": available_indices,
        "redacted_count": len(redacted_indices),
        "redacted_indices": redacted_indices,
        "example_indices": [example["index"] for example in examples],
        "examples": examples,
        "output": output,
        "model": model,
        "prompt_hash": prompt_hash,
        "error": error,
    }


def enrich_generation(generation: dict, *, corpus: CorpusPair, pool: list[int]) -> dict:
    available = [int(index) for index in generation.get("available_indices", [])]
    hidden = redacted_from_pool(pool, available)
    if generation.get("examples"):
        example_ids = [int(example["index"]) for example in generation["examples"]]
    else:
        example_ids = [int(index) for index in generation.get("example_indices", [])]
    return {
        **generation,
        "available_count": len(available),
        "available_indices": available,
        "redacted_count": len(hidden),
        "redacted_indices": hidden,
        "example_indices": example_ids,
        "examples": [example_payload(corpus, index) for index in example_ids],
    }


def _stratum(reference: str) -> str | None:
    book = book_code(reference)
    for name, books in STRATA.items():
        if book in books:
            return name
    return None


def available_indices(
    pool: list[int],
    *,
    keep_fraction: float,
    seed: int,
    language: str,
    target_index: int,
    minimum: int,
) -> list[int]:
    if keep_fraction <= 0:
        raise ValueError("keep_fraction must be positive; zero-shot is not a condition")
    rng = random.Random(stable_seed(seed, language, target_index, keep_fraction))
    count = int(round(keep_fraction * len(pool)))
    if count < minimum:
        raise ValueError(
            f"Keeping {keep_fraction:.0%} of {len(pool)} cells leaves {count}; "
            f"need at least {minimum} for a full 10-shot prompt"
        )
    return sorted(rng.sample(pool, count))


def planned_calls(plan: dict) -> int:
    return (
        len(plan["languages"])
        * int(plan["sampling"]["sample_size"])
        * len(plan["generation"]["keep_fractions"])
    )


def sample_gold(dataset: str | Path, *, force: bool = False) -> dict:
    root = Path(dataset).expanduser().resolve()
    plan = load_dataset_plan(root)
    verses_path = root / "data" / "verses.json"
    if verses_path.exists() and not force:
        raise FileExistsError(f"Frozen verses already exist: {verses_path}")

    source = Path(plan["source"]["file"])
    references = Path(plan["source"]["verse_reference_file"])
    corpora = []
    language_rows = []
    for language in plan["languages"]:
        target = Path(language["target_file"])
        corpus = CorpusPair.load(source, target, references)
        corpora.append((language, corpus))
        language_rows.append(
            {
                **language,
                "target_file": str(target),
                "valid_pair_count": corpus.valid_pair_count,
                "source_sha256": file_sha256(source),
                "target_sha256": file_sha256(target),
            }
        )

    minimum_words = int(plan["sampling"]["minimum_source_words"])
    common = set.intersection(*(set(corpus.valid_indices) for _, corpus in corpora))
    common = {
        index
        for index in common
        if book_code(corpora[0][1].verse_references[index]) in NT_BOOKS
        and len(normalize_text(corpora[0][1].source_lines[index]).split())
        >= minimum_words
    }
    by_stratum: dict[str, list[int]] = defaultdict(list)
    for index in sorted(common):
        name = _stratum(corpora[0][1].verse_references[index])
        if name:
            by_stratum[name].append(index)

    seed = int(plan["sampling"]["seed"])
    selected: list[int] = []
    for name, count in plan["sampling"]["strata"].items():
        pool = by_stratum[name]
        if len(pool) < count:
            raise ValueError(f"Stratum {name} has {len(pool)} verses; need {count}")
        selected.extend(random.Random(stable_seed(seed, name)).sample(pool, count))

    source_corpus = corpora[0][1]
    verse_rows = []
    for index in selected:
        record = source_corpus.record(index)
        verse_rows.append(
            {
                "index": index,
                "verse_id": record.verse_reference,
                "stratum": _stratum(record.verse_reference),
                "source": record.source,
            }
        )
    write_json(
        root / "data" / "languages.json",
        {
            "source": {
                "iso": plan["source"]["iso"],
                "file": str(source),
                "sha256": file_sha256(source),
            },
            "languages": language_rows,
        },
    )
    write_json(verses_path, {"seed": seed, "common_nt_count": len(common), "verses": verse_rows})
    for language, corpus in corpora:
        rows = [
            gold_row(
                language=language["code"],
                index=verse["index"],
                verse_id=verse["verse_id"],
                source=corpus.record(verse["index"]).source,
                gold=corpus.record(verse["index"]).target,
            )
            for verse in verse_rows
        ]
        write_jsonl(root / "data" / "gold" / f"{language['code']}.jsonl", rows)
    return {"verse_count": len(verse_rows), "languages": [row["code"] for row in language_rows]}


def _job_key(language: str, index: int, keep_fraction: float) -> str:
    return f"{language}|{index}|{keep_fraction}"


def _prompt_hash(messages) -> str:
    payload = json.dumps(
        [{"role": message.role, "content": message.content} for message in messages],
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _complete_with_retries(
    provider: CompletionProvider,
    messages,
    *,
    model: str,
    temperature: float | None,
    max_tokens: int,
    reasoning_effort: str,
    retries: int,
):
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            completion = provider.complete(
                messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                reasoning_effort=reasoning_effort,
            )
            if completion.error:
                last_error = completion.error
            elif not (completion.text or "").strip():
                last_error = "Provider returned empty output"
            else:
                return completion
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
            status_code = getattr(exc, "status_code", None)
            if status_code is None:
                response = getattr(exc, "response", None)
                status_code = getattr(response, "status_code", None)
            permanent = (
                isinstance(status_code, int)
                and 400 <= status_code < 500
                and status_code not in {408, 409, 429}
            )
            if permanent:
                break
        if attempt < retries:
            time.sleep(min(8.0, 1.5 * 2 ** (attempt - 1)))
    return type(
        "FailedCompletion",
        (),
        {
            "text": "",
            "actual_model": model,
            "requested_model": model,
            "error": last_error or "Unknown generation failure",
        },
    )()


def _memory_pool(corpus: CorpusPair, eval_indices: set[int]) -> list[int]:
    return [index for index in corpus.valid_indices if index not in eval_indices]


def enrich_traces(dataset: str | Path) -> dict:
    root = Path(dataset).expanduser().resolve()
    plan = load_dataset_plan(root)
    verses = json.loads((root / "data" / "verses.json").read_text(encoding="utf-8"))
    eval_indices = {verse["index"] for verse in verses["verses"]}
    jobs_path = root / "data" / "traces" / "jobs.jsonl"
    jobs = read_jsonl(jobs_path)
    if not jobs:
        raise FileNotFoundError(f"No checkpointed jobs to enrich: {jobs_path}")

    source = Path(plan["source"]["file"])
    references = Path(plan["source"]["verse_reference_file"])
    gold_by_language = {}
    corpora: dict[str, CorpusPair] = {}
    pools: dict[str, list[int]] = {}
    for language in plan["languages"]:
        code = language["code"]
        gold_by_language[code] = read_jsonl(root / "data" / "gold" / f"{code}.jsonl")
        corpus = CorpusPair.load(source, Path(language["target_file"]), references)
        corpora[code] = corpus
        pools[code] = _memory_pool(corpus, eval_indices)

    enriched = [
        {
            **job,
            "generation": enrich_generation(
                job["generation"],
                corpus=corpora[job["language"]],
                pool=pools[job["language"]],
            ),
        }
        for job in jobs
    ]
    write_jsonl(jobs_path, enriched)
    written = []
    for language in plan["languages"]:
        path = root / "data" / "traces" / f"{language['code']}.jsonl"
        _materialize_language_traces(
            root, language["code"], gold_by_language[language["code"]], enriched
        )
        written.append(str(path))
    return {"jobs": len(enriched), "wrote": written}


def _materialize_language_traces(
    root: Path, language: str, gold_rows: list[dict], jobs: list[dict]
) -> None:
    by_index: dict[int, list[dict]] = defaultdict(list)
    for job in jobs:
        if job["language"] == language:
            by_index[int(job["index"])].append(job["generation"])
    traces = []
    for gold in gold_rows:
        generations = sorted(
            by_index.get(gold["index"], []),
            key=lambda row: row["keep_fraction"],
        )
        traces.append({**gold, "generations": generations})
    write_jsonl(root / "data" / "traces" / f"{language}.jsonl", traces)


def generate_traces(
    dataset: str | Path,
    *,
    yes: bool = False,
    dry_run: bool = False,
    provider: CompletionProvider | None = None,
) -> dict:
    root = Path(dataset).expanduser().resolve()
    plan = load_dataset_plan(root)
    verses_path = root / "data" / "verses.json"
    if not verses_path.exists():
        raise FileNotFoundError(f"Frozen verses are missing: {verses_path}")
    verses = json.loads(verses_path.read_text(encoding="utf-8"))
    generation = plan["generation"]
    calls = planned_calls(plan)
    if dry_run:
        return {"planned_api_calls": calls, "wrote": False}
    if not yes:
        raise ValueError(f"Refusing {calls} paid calls without --yes. Run --dry-run first.")

    jobs_path = root / "data" / "traces" / "jobs.jsonl"
    completed = {
        _job_key(row["language"], row["index"], row["keep_fraction"])
        for row in read_jsonl(jobs_path)
    }
    source = Path(plan["source"]["file"])
    references = Path(plan["source"]["verse_reference_file"])
    seed = int(plan["sampling"]["seed"])
    example_count = int(generation["retrieved_examples"])
    eval_indices = {verse["index"] for verse in verses["verses"]}
    if provider is None:
        provider = OpenRouterProvider(reasoning_effort=str(generation["reasoning_effort"]))
    lock = threading.Lock()
    pending = []
    gold_by_language = {}
    corpora: dict[str, CorpusPair] = {}
    pools: dict[str, list[int]] = {}
    for language in plan["languages"]:
        print(f"Indexing {language['code']} retrieval memory...", flush=True)
        gold_by_language[language["code"]] = read_jsonl(
            root / "data" / "gold" / f"{language['code']}.jsonl"
        )
        corpus = CorpusPair.load(source, Path(language["target_file"]), references)
        retriever = BranchingBM25(corpus, max_restarts=32)
        pool = _memory_pool(corpus, eval_indices)
        corpora[language["code"]] = corpus
        pools[language["code"]] = pool
        for verse in verses["verses"]:
            for rate in generation["keep_fractions"]:
                key = _job_key(language["code"], verse["index"], float(rate))
                if key in completed:
                    continue
                pending.append((language, verse, float(rate), corpus, retriever, pool))

    random.Random(stable_seed(seed, "trace-execution-order")).shuffle(pending)
    print(
        f"Starting {len(pending)} calls ({len(completed)} already complete, {calls} planned)",
        flush=True,
    )
    temperature = generation.get("temperature")
    if temperature in (None, "null"):
        temperature = None
    else:
        temperature = float(temperature)

    def run_job(item):
        language, verse, rate, corpus, retriever, pool = item
        try:
            return _run_generation_job(
                language,
                verse,
                rate,
                corpus,
                retriever,
                pool,
                seed=seed,
                example_count=example_count,
                generation=generation,
                provider=provider,
                temperature=temperature,
            )
        except Exception as exc:
            return {
                "language": language["code"],
                "index": verse["index"],
                "verse_id": verse["verse_id"],
                "keep_fraction": rate,
                "generation": generation_row(
                    keep_fraction=rate,
                    available_indices=[],
                    redacted_indices=[],
                    examples=[],
                    output="",
                    model=str(generation["model"]),
                    prompt_hash="",
                    error=f"{type(exc).__name__}: {exc}",
                ),
            }

    def _run_generation_job(
        language,
        verse,
        rate,
        corpus,
        retriever,
        pool,
        *,
        seed,
        example_count,
        generation,
        provider,
        temperature,
    ):
        available = available_indices(
            pool,
            keep_fraction=rate,
            seed=seed,
            language=language["code"],
            target_index=verse["index"],
            minimum=example_count,
        )
        examples = retriever.search_by_index(
            verse["index"], example_count, allowed_indices=available
        )
        if len(examples) < example_count:
            used = {verse["index"], *[example.index for example in examples]}
            examples.extend(
                BM25Retriever.search(
                    retriever,
                    corpus.source_lines[verse["index"]],
                    example_count - len(examples),
                    allowed_indices=available,
                    exclude_indices=used,
                )
            )
        if len(examples) != example_count:
            raise ValueError(
                f"{language['code']} {verse['verse_id']} keep={rate}: "
                f"retrieved {len(examples)}, expected {example_count}"
            )
        messages = translation_messages(
            corpus=corpus,
            target_index=verse["index"],
            examples=examples,
            source_language="English",
            target_language=language["name"],
        )
        completion = _complete_with_retries(
            provider,
            messages,
            model=str(generation["model"]),
            temperature=temperature,
            max_tokens=int(generation["max_tokens"]),
            reasoning_effort=str(generation["reasoning_effort"]),
            retries=int(generation.get("retries", 4)),
        )
        output = "" if completion.error else parse_tagged_output(completion.text)
        return {
            "language": language["code"],
            "index": verse["index"],
            "verse_id": verse["verse_id"],
            "keep_fraction": rate,
            "generation": generation_row(
                keep_fraction=rate,
                available_indices=available,
                redacted_indices=redacted_from_pool(pool, available),
                examples=[example_payload(corpus, example.index) for example in examples],
                output=output,
                model=completion.actual_model or completion.requested_model,
                prompt_hash=_prompt_hash(messages),
                error=completion.error,
            ),
        }

    workers = int(generation.get("workers", 8))
    jobs_path.parent.mkdir(parents=True, exist_ok=True)
    finished = len(completed)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_job, item) for item in pending]
        for future in as_completed(futures):
            row = future.result()
            with lock:
                with jobs_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                finished += 1
                status = "ok" if not row["generation"]["error"] else "failed"
                print(
                    f"[{finished}/{calls}] {row['language']} {row['verse_id']} "
                    f"keep={row['keep_fraction']} {status}",
                    flush=True,
                )

    all_jobs = [
        {
            **job,
            "generation": enrich_generation(
                job["generation"],
                corpus=corpora[job["language"]],
                pool=pools[job["language"]],
            ),
        }
        for job in read_jsonl(jobs_path)
    ]
    write_jsonl(jobs_path, all_jobs)
    written = []
    for language in plan["languages"]:
        path = root / "data" / "traces" / f"{language['code']}.jsonl"
        _materialize_language_traces(
            root, language["code"], gold_by_language[language["code"]], all_jobs
        )
        written.append(str(path))
    return {
        "planned_api_calls": calls,
        "already_complete": len(completed),
        "new_calls": len(pending),
        "wrote": written,
    }
