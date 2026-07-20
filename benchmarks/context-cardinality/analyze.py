#!/usr/bin/env python3
"""Planned marginal-return and operational analyses for cardinality runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed
from ebiblebench.statistics import paired_effect


COUNTS = (0, 1, 2, 5, 10, 15, 20, 30, 50)
ARMS = tuple(f"gold_{count:02d}" for count in COUNTS)


def paired_rows(rows, treatment, baseline, predicate):
    by_arm = defaultdict(dict)
    for row in rows:
        by_arm[row["arm"]][row["unit_id"]] = row
    selected = []
    for unit in sorted(set(by_arm[treatment]) & set(by_arm[baseline])):
        treatment_row = by_arm[treatment][unit]
        baseline_row = by_arm[baseline][unit]
        if predicate(treatment_row, baseline_row):
            selected.extend((treatment_row, baseline_row))
    return selected


def effect(rows, treatment, baseline, samples, seed, predicate=lambda _a, _b: True):
    selected = paired_rows(rows, treatment, baseline, predicate)
    return paired_effect(
        selected,
        treatment,
        baseline,
        "chrf",
        samples=samples,
        seed=seed,
        practical_margin=1.0,
    )


def provider_adjusted_effect(rows, treatment, baseline, samples, seed):
    by_arm = defaultdict(dict)
    for row in rows:
        by_arm[row["arm"]][row["unit_id"]] = row
    units = sorted(set(by_arm[treatment]) & set(by_arm[baseline]))
    pairs = [(by_arm[treatment][unit], by_arm[baseline][unit]) for unit in units]
    providers = sorted(
        {
            row["completion"]["provider"]
            for pair in pairs
            for row in pair
            if row["completion"]["provider"]
        }
    )

    def estimate(selected):
        outcomes = np.asarray(
            [a["metrics"]["chrf"] - b["metrics"]["chrf"] for a, b in selected],
            dtype=float,
        )
        columns = [np.ones(len(selected))]
        for provider in providers[1:]:
            columns.append(
                np.asarray(
                    [
                        int(a["completion"]["provider"] == provider)
                        - int(b["completion"]["provider"] == provider)
                        for a, b in selected
                    ],
                    dtype=float,
                )
            )
        return np.linalg.lstsq(np.column_stack(columns), outcomes, rcond=None)[0]

    coefficients = estimate(pairs)
    rng = np.random.default_rng(
        stable_seed(seed, treatment, baseline, "provider-adjusted")
    )
    bootstraps = []
    for _ in range(samples):
        selected = [pairs[index] for index in rng.integers(0, len(pairs), len(pairs))]
        bootstraps.append(float(estimate(selected)[0]))
    low, high = np.percentile(bootstraps, [2.5, 97.5])
    return {
        "n": len(pairs),
        "adjusted_mean_difference": float(coefficients[0]),
        "ci_low": float(low),
        "ci_high": float(high),
        "reference_provider": providers[0] if providers else None,
        "provider_coefficients": {
            provider: float(coefficient)
            for provider, coefficient in zip(providers[1:], coefficients[1:])
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    run = args.run_directory.expanduser().resolve()
    rows = [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]
    samples = args.bootstrap_samples
    seed = args.seed
    primary_treatment, primary_baseline = "gold_10", "gold_00"
    complete = lambda a, b: not a["completion"]["error"] and not b["completion"]["error"]
    normal_stop = lambda a, b: complete(a, b) and a["completion"].get("finish_reason") == "stop" and b["completion"].get("finish_reason") == "stop"
    same_provider = lambda a, b: bool(a["completion"]["provider"]) and a["completion"]["provider"] == b["completion"]["provider"]
    payload = {
        "run_id": run.name,
        "analysis_status": (
            "planned cardinality contrasts plus post-hoc operational sensitivities"
        ),
        "adjacent_chrf_effects": {
            ARMS[index]: effect(rows, ARMS[index], ARMS[index - 1], samples, seed)
            for index in range(1, len(ARMS))
        },
        "chrf_effects_vs_50": {
            arm: effect(rows, arm, "gold_50", samples, seed)
            for arm in ARMS[:-1]
        },
        "primary_sensitivities": {
            "intent_to_treat": effect(
                rows, primary_treatment, primary_baseline, samples, seed
            ),
            "complete_case": effect(
                rows, primary_treatment, primary_baseline, samples, seed, complete
            ),
            "normal_stop": effect(
                rows,
                primary_treatment,
                primary_baseline,
                samples,
                seed,
                normal_stop,
            ),
            "same_provider": effect(
                rows,
                primary_treatment,
                primary_baseline,
                samples,
                seed,
                same_provider,
            ),
            "complete_same_provider": effect(
                rows,
                primary_treatment,
                primary_baseline,
                samples,
                seed,
                lambda a, b: normal_stop(a, b) and same_provider(a, b),
            ),
            "provider_adjusted": provider_adjusted_effect(
                rows, primary_treatment, primary_baseline, samples, seed
            ),
        },
        "operations": {
            "rows": len(rows),
            "failures": sum(bool(row["completion"]["error"]) for row in rows),
            "truncated_failures": sum(
                row["completion"].get("finish_reason") == "length"
                and bool(row["completion"]["error"])
                for row in rows
            ),
            "format_contract_complete": sum(
                row["format_contract_complete"] for row in rows
            ),
            "plain_text_repairs": sum(row["format_repair_used"] for row in rows),
            "providers": dict(Counter(row["completion"]["provider"] for row in rows)),
            "actual_models": dict(
                Counter(row["completion"]["actual_model"] for row in rows)
            ),
            "reported_cost": sum(row["completion"]["cost"] or 0 for row in rows),
        },
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
