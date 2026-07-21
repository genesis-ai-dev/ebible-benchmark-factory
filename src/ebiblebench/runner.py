"""Randomized, checkpointed execution and paired analysis."""

from __future__ import annotations

import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Iterable, Sequence

import numpy as np

from .metrics import TranslationScorer
from .models import Completion, TrialResult, TrialSpec
from .prompts import has_tagged_output, parse_tagged_output
from .providers import CompletionProvider
from .sampling import stable_seed
from .statistics import holm_adjust, paired_effect
from .storage import RunStore


class BenchmarkRunner:
    def __init__(
        self,
        provider: CompletionProvider,
        store: RunStore,
        *,
        workers: int = 8,
        retries: int = 4,
        bootstrap_samples: int = 20_000,
        practical_margin: float = 2.0,
    ):
        self.provider = provider
        self.store = store
        self.workers = workers
        self.retries = retries
        self.bootstrap_samples = bootstrap_samples
        self.practical_margin = practical_margin
        self.scorer = TranslationScorer()

    def _execute(self, trial: TrialSpec) -> TrialResult:
        completion = Completion(text="", requested_model=trial.model)
        format_complete = False
        format_repair_used = False
        billed_cost = 0.0
        cost_observed = False
        for attempt in range(1, self.retries + 1):
            try:
                completion = self.provider.complete(
                    trial.messages,
                    model=trial.model,
                    temperature=trial.temperature,
                    max_tokens=trial.max_tokens,
                    reasoning_effort=trial.reasoning_effort,
                )
                completion.attempts = attempt
                if completion.cost is not None:
                    billed_cost += completion.cost
                    cost_observed = True
                if not completion.text.strip():
                    raise ValueError("Provider returned empty output")
                format_complete = has_tagged_output(completion.text, trial.output_tag)
                truncated = completion.finish_reason == "length" or (
                    not completion.finish_reason
                    and completion.completion_tokens >= trial.max_tokens
                )
                if truncated:
                    completion.error = "Truncated output at completion limit"
                    break
                if trial.require_output_tag and not format_complete:
                    format_repair_used = True
                break
            except Exception as exc:
                completion = Completion(
                    text="",
                    requested_model=trial.model,
                    error=f"{type(exc).__name__}: {exc}",
                    attempts=attempt,
                )
                status_code = getattr(exc, "status_code", None)
                if status_code is None:
                    response = getattr(exc, "response", None)
                    status_code = getattr(response, "status_code", None)
                permanent_client_error = (
                    isinstance(status_code, int)
                    and 400 <= status_code < 500
                    and status_code not in {408, 409, 429}
                )
                if permanent_client_error:
                    break
                if attempt < self.retries:
                    time.sleep(min(8.0, 1.5 * 2 ** (attempt - 1)))
        completion.cost = billed_cost if cost_observed else None
        translated = (
            "" if completion.error else parse_tagged_output(completion.text, trial.output_tag)
        )
        if not translated and not completion.error:
            completion.error = "Empty parsed translation"
        metrics = self.scorer.sentence(translated, trial.reference_text)
        return TrialResult(
            trial=trial,
            raw_output=completion.text,
            translated_text=translated,
            metrics=metrics,
            completion=completion,
            format_contract_complete=format_complete,
            format_repair_used=format_repair_used,
            completed_at=datetime.now(timezone.utc).isoformat(),
        )

    def run(self, trials: Sequence[TrialSpec], seed: int) -> list[dict]:
        completed = self.store.completed_trial_ids()
        pending = [trial for trial in trials if trial.trial_id not in completed]
        random.Random(stable_seed(seed, self.store.run_id, "execution-order")).shuffle(pending)
        if pending:
            finished = len(completed)
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                futures = {executor.submit(self._execute, trial): trial for trial in pending}
                for future in as_completed(futures):
                    result = future.result().to_dict()
                    self.store.append_trial(result)
                    finished += 1
                    status = "ok" if not result["completion"]["error"] else "failed"
                    print(f"[{finished}/{len(trials)}] {result['trial_id']} {status}")
        return self.store.trials()

    def summarize(
        self,
        rows: Sequence[dict],
        *,
        baseline_arm: str,
        primary_metric: str,
        seed: int,
    ) -> dict:
        by_arm: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            by_arm[row["arm"]].append(row)
        conditions = {}
        for arm, arm_rows in sorted(by_arm.items()):
            hypotheses = [row["translated_text"] for row in arm_rows]
            references = [row["reference_text"] for row in arm_rows]
            costs = [
                row["completion"]["cost"]
                for row in arm_rows
                if row["completion"].get("cost") is not None
            ]
            conditions[arm] = {
                "count": len(arm_rows),
                "failures": sum(bool(row["completion"]["error"]) for row in arm_rows),
                "format_contract_failures": sum(
                    not row.get("format_contract_complete", False) for row in arm_rows
                ),
                "format_repairs": sum(row.get("format_repair_used", False) for row in arm_rows),
                "truncated_failures": sum(
                    row["completion"].get("finish_reason") == "length"
                    and bool(row["completion"].get("error"))
                    for row in arm_rows
                ),
                "mean_sentence_chrf": float(np.mean([row["metrics"]["chrf"] for row in arm_rows])),
                "mean_sentence_bleu": float(np.mean([row["metrics"]["bleu"] for row in arm_rows])),
                "mean_sentence_ter": float(np.mean([row["metrics"]["ter"] for row in arm_rows])),
                "mean_word_edits": float(
                    np.mean([row["metrics"]["word_edits"] for row in arm_rows])
                ),
                "mean_capped_word_edits": float(
                    np.mean([row["metrics"]["capped_word_edits"] for row in arm_rows])
                ),
                "corpus_metrics": self.scorer.corpus(hypotheses, references),
                "mean_prompt_tokens": float(
                    np.mean([row["completion"]["prompt_tokens"] for row in arm_rows])
                ),
                "mean_completion_tokens": float(
                    np.mean([row["completion"]["completion_tokens"] for row in arm_rows])
                ),
                "mean_reasoning_tokens": float(
                    np.mean(
                        [
                            row["completion"].get("reasoning_tokens", 0)
                            for row in arm_rows
                        ]
                    )
                ),
                "total_reported_cost": float(sum(costs)) if costs else None,
                "provider_counts": dict(Counter(row["completion"]["provider"] for row in arm_rows)),
                "actual_model_counts": dict(
                    Counter(row["completion"]["actual_model"] for row in arm_rows)
                ),
            }
        if baseline_arm not in by_arm:
            raise ValueError(f"Baseline arm {baseline_arm!r} is not present")
        effects: dict[str, dict[str, dict]] = {}
        for arm in sorted(by_arm):
            if arm == baseline_arm:
                continue
            effects[arm] = {}
            for metric in ("chrf", "bleu", "ter", "capped_word_edits"):
                try:
                    effects[arm][metric] = paired_effect(
                        rows,
                        arm,
                        baseline_arm,
                        metric,
                        samples=self.bootstrap_samples,
                        seed=seed,
                        practical_margin=self.practical_margin,
                    )
                except ValueError as exc:
                    if str(exc) != "At least two paired differences are required":
                        raise
                    common_units = set(
                        row["unit_id"] for row in by_arm[arm]
                    ).intersection(row["unit_id"] for row in by_arm[baseline_arm])
                    effects[arm][metric] = {
                        "treatment": arm,
                        "baseline": baseline_arm,
                        "metric": metric,
                        "estimand": (
                            f"mean paired {metric} difference, treatment minus baseline"
                        ),
                        "status": "inference_unavailable",
                        "reason": str(exc),
                        "n": len(common_units),
                    }
        primary_p = {
            arm: result[primary_metric]["bootstrap_two_sided_p"]
            for arm, result in effects.items()
            if "bootstrap_two_sided_p" in result[primary_metric]
        }
        adjusted = holm_adjust(primary_p)
        for arm, value in adjusted.items():
            effects[arm][primary_metric]["holm_adjusted_p"] = value
        return {
            "baseline_arm": baseline_arm,
            "primary_metric": primary_metric,
            "conditions": conditions,
            "paired_effects_vs_baseline": effects,
            "guardrails": {
                "intent_to_treat": True,
                "paired_by_unit_id": True,
                "randomized_call_order": True,
                "provider_and_actual_model_recorded": True,
                "failed_calls_scored_as_empty": True,
            },
        }

    @staticmethod
    def report(summary: dict, question: str, decision: str) -> str:
        baseline = summary["baseline_arm"]
        primary = summary["primary_metric"]
        lines = [
            f"# {question}",
            "",
            f"**Decision this benchmark informs:** {decision}",
            "",
            f"Primary outcome: paired mean sentence {primary}; baseline arm: `{baseline}`.",
            "",
            "| Arm | N | Mean chrF++ | Mean BLEU | Mean TER | Capped edits | Failures |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for arm, values in summary["conditions"].items():
            lines.append(
                f"| {arm} | {values['count']} | {values['mean_sentence_chrf']:.2f} | "
                f"{values['mean_sentence_bleu']:.2f} | {values['mean_sentence_ter']:.2f} | "
                f"{values['mean_capped_word_edits']:.2f} | "
                f"{values['failures']} |"
            )
        lines.extend(["", "## Paired effects", ""])
        for arm, metrics in summary["paired_effects_vs_baseline"].items():
            effect = metrics[primary]
            if effect.get("status") == "inference_unavailable":
                lines.append(
                    f"- `{arm}` minus `{baseline}`: inference unavailable with "
                    f"n={effect['n']} paired unit; at least two are required."
                )
            else:
                lines.append(
                    f"- `{arm}` minus `{baseline}`: {effect['mean_difference']:+.2f} {primary}, "
                    f"95% bootstrap CI `[{effect['ci_low']:+.2f}, {effect['ci_high']:+.2f}]`, "
                    f"n={effect['n']}."
                )
        lines.extend(
            [
                "",
                "## Interpretation",
                "",
                "Interpret the effect size and interval against the decision threshold in the research plan. "
                "Do not infer equivalence merely because an interval crosses zero.",
                "",
            ]
        )
        return "\n".join(lines)
