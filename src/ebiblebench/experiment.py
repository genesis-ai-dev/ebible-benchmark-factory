"""Load benchmark modules and construct deterministic experiment context."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable, Iterable, Sequence

from .corpus import CorpusPair, file_sha256, normalize_text
from .models import TrialSpec
from .plan import ResearchPlan
from .prompts import flatten_messages
from .retrieval import BM25Retriever, BranchingBM25, RandomRetriever, SearchResult
from .sampling import (
    PassageWindow,
    sample_approved_pool,
    sample_evaluation_indices,
    sample_passage_windows,
)


@dataclass(frozen=True)
class EvaluationUnit:
    unit_number: int
    target_index: int
    history_indices: tuple[int, ...] = ()

    @property
    def unit_id(self) -> str:
        return f"line-{self.target_index + 1:05d}"


class ExperimentContext:
    def __init__(self, plan: ResearchPlan):
        self.plan = plan
        source = plan.corpus_path("source_file")
        target = plan.corpus_path("target_file")
        references = plan.corpus_path("verse_reference_file")
        assert source is not None and target is not None
        missing = [str(path) for path in (source, target) if not path.exists()]
        if references is not None and not references.exists():
            missing.append(str(references))
        if missing:
            raise FileNotFoundError(
                "Corpus files are missing. Set EBIBLE_CORPUS_DIR or edit the plan:\n"
                + "\n".join(missing)
            )
        self.corpus = CorpusPair.load(source, target, references)
        self.target_panel_files: list[dict[str, str | int]] = []
        configured_targets = plan.data["corpus"].get("target_files", [])
        if not isinstance(configured_targets, list):
            raise ValueError("corpus.target_files must be a list when provided")
        seen_target_paths: set[Path] = set()
        for configured_target in configured_targets:
            target_path = plan.resolve_path(str(configured_target))
            if target_path in seen_target_paths:
                raise ValueError(
                    f"corpus.target_files contains a duplicate: {target_path}"
                )
            seen_target_paths.add(target_path)
            if not target_path.exists():
                raise FileNotFoundError(
                    f"Corpus target-panel file is missing: {target_path}"
                )
            line_count = len(target_path.read_text(encoding="utf-8").splitlines())
            if line_count != self.corpus.line_count:
                raise ValueError(
                    "Target-panel line count must match the source corpus: "
                    f"{target_path} has {line_count}, expected {self.corpus.line_count}"
                )
            self.target_panel_files.append(
                {
                    "path": str(target_path.resolve()),
                    "line_count": line_count,
                    "sha256": file_sha256(target_path),
                }
            )
        sampling = plan.data["sampling"]
        self.selection_files: dict[str, dict[str, str]] = {}
        approved_file = sampling.get("approved_indices_file")
        if approved_file:
            approved_path = plan.resolve_path(str(approved_file))
            self.approved_pool = frozenset(
                self._load_fixed_indices(approved_path, "approved pool")
            )
            expected_size = int(sampling["approved_pool_size"])
            if len(self.approved_pool) != expected_size:
                raise ValueError(
                    f"Fixed approved pool has {len(self.approved_pool)} indices; "
                    f"plan declares {expected_size}"
                )
            self.selection_files["approved_indices"] = self._file_identity(approved_path)
        else:
            self.approved_pool = sample_approved_pool(
                self.corpus,
                int(sampling["approved_pool_size"]),
                int(sampling["seed"]),
            )
        extra_excluded: frozenset[int] = frozenset()
        excluded_file = sampling.get("excluded_indices_file")
        if excluded_file:
            excluded_path = plan.resolve_path(str(excluded_file))
            extra_excluded = frozenset(
                self._load_fixed_indices(excluded_path, "evaluation exclusion")
            )
            self.selection_files["excluded_indices"] = self._file_identity(excluded_path)
        self.evaluation_exclusions = self.approved_pool | extra_excluded
        history_length = int(sampling.get("history_length", 0))
        sample_size = int(sampling["sample_size"])
        minimum_words = int(sampling.get("minimum_source_words", 4))
        evaluation_file = sampling.get("evaluation_indices_file")
        if evaluation_file:
            if history_length:
                raise ValueError(
                    "Fixed evaluation indices currently support isolated verses only"
                )
            evaluation_path = plan.resolve_path(str(evaluation_file))
            indices = self._load_fixed_indices(
                evaluation_path, "evaluation selection"
            )
            if len(indices) != sample_size:
                raise ValueError(
                    f"Fixed evaluation selection has {len(indices)} indices; "
                    f"plan declares {sample_size}"
                )
            overlap = sorted(set(indices).intersection(self.evaluation_exclusions))
            if overlap:
                raise ValueError(
                    "Fixed evaluation selection overlaps approved/excluded indices: "
                    f"{overlap[:5]}"
                )
            too_short = [
                index
                for index in indices
                if len(normalize_text(self.corpus.source_lines[index]).split())
                < minimum_words
            ]
            if too_short:
                raise ValueError(
                    "Fixed evaluation selection contains source rows below the "
                    f"minimum word count: {too_short[:5]}"
                )
            self.selection_files["evaluation_indices"] = self._file_identity(
                evaluation_path
            )
            self.units = tuple(
                EvaluationUnit(number, index)
                for number, index in enumerate(indices)
            )
        elif history_length:
            if references is None:
                raise ValueError(
                    "Passage-context sampling requires corpus.verse_reference_file "
                    "to prevent cross-chapter windows"
                )
            windows = sample_passage_windows(
                self.corpus,
                sample_size,
                history_length,
                int(sampling.get("window_seed", sampling["seed"] + 1)),
                excluded_indices=self.evaluation_exclusions,
                minimum_source_words=minimum_words,
                require_same_chapter=True,
            )
            self.units = tuple(
                EvaluationUnit(
                    unit_number=window.unit_number,
                    target_index=window.target_index,
                    history_indices=window.history_indices,
                )
                for window in windows
            )
        else:
            indices = sample_evaluation_indices(
                self.corpus,
                sample_size,
                int(sampling.get("evaluation_seed", sampling["seed"] + 1)),
                excluded_indices=self.evaluation_exclusions,
                minimum_source_words=minimum_words,
            )
            self.units = tuple(
                EvaluationUnit(number, index) for number, index in enumerate(indices)
            )
        self._retrievers = {
            "branching": BranchingBM25(
                self.corpus,
                coverage_weight=float(plan.data.get("retrieval", {}).get("coverage_weight", 0.5)),
            ),
            "bm25": BM25Retriever(self.corpus),
            "random": RandomRetriever(self.corpus, seed=int(sampling["seed"])),
        }

    def retriever(self, name: str = "branching"):
        try:
            return self._retrievers[name]
        except KeyError as exc:
            raise ValueError(f"Unknown retriever {name!r}; choose {sorted(self._retrievers)}") from exc

    def retrieve(
        self, unit: EvaluationUnit, count: int, strategy: str = "branching"
    ) -> list[SearchResult]:
        if count == 0:
            return []
        return self.retriever(strategy).search_by_index(
            unit.target_index,
            count,
            allowed_indices=self.approved_pool,
        )

    def manifest_fragment(self) -> dict:
        corpus_fragment = {
            "source_file": str(self.corpus.source_path),
            "target_file": str(self.corpus.target_path),
            "line_count": self.corpus.line_count,
            "valid_pair_count": self.corpus.valid_pair_count,
            **self.corpus.hashes(),
        }
        if self.target_panel_files:
            corpus_fragment["target_panel_files"] = self.target_panel_files
        return {
            "plan": self.plan.to_dict(),
            "plan_signature": self.plan.signature,
            "corpus": corpus_fragment,
            "approved_pool_indices": sorted(self.approved_pool),
            "evaluation_excluded_indices": sorted(self.evaluation_exclusions),
            "selection_files": self.selection_files,
            "evaluation_units": [
                {
                    "unit_id": unit.unit_id,
                    "target_index": unit.target_index,
                    "history_indices": list(unit.history_indices),
                }
                for unit in self.units
            ],
        }

    def _load_fixed_indices(self, path: Path, label: str) -> tuple[int, ...]:
        if not path.exists():
            raise FileNotFoundError(f"Fixed {label} file is missing: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            payload = payload.get("indices")
        if not isinstance(payload, list) or not all(
            isinstance(index, int) and not isinstance(index, bool) for index in payload
        ):
            raise ValueError(f"Fixed {label} file must contain a JSON integer list")
        if len(payload) != len(set(payload)):
            raise ValueError(f"Fixed {label} file contains duplicate indices")
        invalid = sorted(set(payload).difference(self.corpus.valid_index_set))
        if invalid:
            raise ValueError(f"Fixed {label} contains invalid corpus indices: {invalid[:5]}")
        return tuple(payload)

    @staticmethod
    def _file_identity(path: Path) -> dict[str, str]:
        return {
            "path": str(path),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }


def _load_module(path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"ebiblebench_generated_{path.parent.name.replace('-', '_')}", path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load benchmark module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_experiment(
    benchmark_path: str | Path,
) -> tuple[ResearchPlan, ExperimentContext, list[TrialSpec]]:
    path = Path(benchmark_path).expanduser().resolve()
    if path.is_dir():
        module_path = path / "benchmark.py"
        plan_path = path / "plan.yaml"
    else:
        module_path = path
        plan_path = path.parent / "plan.yaml"
    plan = ResearchPlan.load(plan_path)
    context = ExperimentContext(plan)
    module = _load_module(module_path)
    builder: Callable[[ExperimentContext], Sequence[TrialSpec]] | None = getattr(
        module, "build_trials", None
    )
    if builder is None:
        raise AttributeError(f"{module_path} must define build_trials(context)")
    trials = list(builder(context))
    return plan, context, trials


def validate_trials(
    context: ExperimentContext, trials: Iterable[TrialSpec]
) -> dict[str, list[str] | int | dict]:
    rows = list(trials)
    errors: list[str] = []
    warnings: list[str] = []
    ids = [trial.trial_id for trial in rows]
    if len(ids) != len(set(ids)):
        errors.append("trial_id values are not unique")
    arms = sorted({trial.arm for trial in rows})
    is_frozen_extension = bool(context.plan.data.get("extension_parent"))
    validation_options = context.plan.data.get("validation", {})
    allow_source_variation = bool(
        validation_options.get("allow_source_variation_by_arm", False)
    )
    if len(arms) < 2 and not is_frozen_extension:
        errors.append("A comparative benchmark needs at least two arms")
    units_by_arm = {
        arm: {trial.unit_id for trial in rows if trial.arm == arm} for arm in arms
    }
    if units_by_arm and len({frozenset(units) for units in units_by_arm.values()}) != 1:
        errors.append("Arms do not contain identical paired unit IDs")
    targets_by_unit: dict[str, tuple[str, str]] = {}
    direct_reference_mentions = 0
    for trial in rows:
        prompt = flatten_messages(trial.messages)
        if trial.source_text not in prompt:
            errors.append(f"{trial.trial_id}: final source text is missing")
        previous = targets_by_unit.setdefault(
            trial.unit_id, (trial.source_text, trial.reference_text)
        )
        if previous[1] != trial.reference_text or (
            previous[0] != trial.source_text and not allow_source_variation
        ):
            errors.append(f"{trial.unit_id}: source/reference differs across arms")
        target_index = trial.metadata.get("target_index")
        example_indices = set(trial.metadata.get("example_indices", []))
        if target_index in example_indices:
            errors.append(f"{trial.trial_id}: evaluation line appears in retrieved examples")
        if not example_indices.issubset(context.approved_pool):
            errors.append(f"{trial.trial_id}: retrieved example outside approved pool")
        if len(trial.reference_text) >= 12 and trial.reference_text in prompt:
            direct_reference_mentions += 1
    if direct_reference_mentions:
        warnings.append(
            f"{direct_reference_mentions} prompts contain text exactly equal to their reference; "
            "inspect whether these are legitimate duplicate verses or leakage"
        )
    paired_units = next(iter(units_by_arm.values()), set())
    expected = len(paired_units) * len(arms)
    if len(rows) != expected:
        errors.append(f"Expected {expected} paired trials, found {len(rows)}")
    return {
        "trial_count": len(rows),
        "unit_count": len({trial.unit_id for trial in rows}),
        "arms": arms,
        "errors": errors,
        "warnings": warnings,
    }
