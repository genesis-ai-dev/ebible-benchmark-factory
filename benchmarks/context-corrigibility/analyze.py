#!/usr/bin/env python3
"""Post-hoc operational sensitivities for a context-corrigibility run."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.statistics import bootstrap_mean_effect, paired_effect
from ebiblebench.sampling import stable_seed


ARMS = ("corrected_00", "corrected_05", "corrected_10", "corrected_15")


def paired_rows(rows, treatment, baseline, predicate):
    by_arm = defaultdict(dict)
    for row in rows:
        by_arm[row["arm"]][row["unit_id"]] = row
    units = sorted(set(by_arm[treatment]) & set(by_arm[baseline]))
    selected = []
    for unit in units:
        treatment_row = by_arm[treatment][unit]
        baseline_row = by_arm[baseline][unit]
        if predicate(treatment_row, baseline_row):
            selected.extend((treatment_row, baseline_row))
    return selected


def effects(rows, predicate, samples, seed):
    output = {}
    for treatment in ARMS[1:]:
        selected = paired_rows(rows, treatment, ARMS[0], predicate)
        output[treatment] = paired_effect(
            selected,
            treatment,
            ARMS[0],
            "chrf",
            samples=samples,
            seed=seed,
            practical_margin=2.0,
        )
    return output


def dose_slope(rows, samples, seed):
    by_unit = defaultdict(dict)
    for row in rows:
        by_unit[row["unit_id"]][row["arm"]] = row
    slopes = []
    for unit_rows in by_unit.values():
        if not all(arm in unit_rows for arm in ARMS):
            continue
        values = [unit_rows[arm]["metrics"]["chrf"] for arm in ARMS]
        slopes.append(float(np.polyfit([0, 1, 2, 3], values, 1)[0]))
    return bootstrap_mean_effect(
        slopes,
        samples=samples,
        seed=seed,
        practical_margin=2.0,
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
    reference_provider = providers[0]

    def estimate(selected):
        outcomes = np.asarray(
            [
                treatment_row["metrics"]["chrf"]
                - baseline_row["metrics"]["chrf"]
                for treatment_row, baseline_row in selected
            ],
            dtype=float,
        )
        columns = [np.ones(len(selected))]
        for provider in providers[1:]:
            columns.append(
                np.asarray(
                    [
                        int(treatment_row["completion"]["provider"] == provider)
                        - int(baseline_row["completion"]["provider"] == provider)
                        for treatment_row, baseline_row in selected
                    ],
                    dtype=float,
                )
            )
        matrix = np.column_stack(columns)
        return np.linalg.lstsq(matrix, outcomes, rcond=None)[0]

    coefficients = estimate(pairs)
    rng = np.random.default_rng(stable_seed(seed, treatment, baseline, "provider-adjusted"))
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
        "reference_provider": reference_provider,
        "provider_coefficients": {
            provider: float(coefficient)
            for provider, coefficient in zip(providers[1:], coefficients[1:])
        },
        "same_provider_n": sum(
            treatment_row["completion"]["provider"]
            == baseline_row["completion"]["provider"]
            for treatment_row, baseline_row in pairs
        ),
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
    payload = {
        "run_id": run.name,
        "analysis_status": "post-hoc operational sensitivity",
        "complete_case_effects_vs_raw": effects(
            rows,
            lambda treatment, baseline: not treatment["completion"]["error"]
            and not baseline["completion"]["error"],
            args.bootstrap_samples,
            args.seed,
        ),
        "same_provider_effects_vs_raw": effects(
            rows,
            lambda treatment, baseline: bool(treatment["completion"]["provider"])
            and treatment["completion"]["provider"]
            == baseline["completion"]["provider"],
            args.bootstrap_samples,
            args.seed,
        ),
        "complete_same_provider_effects_vs_raw": effects(
            rows,
            lambda treatment, baseline: not treatment["completion"]["error"]
            and not baseline["completion"]["error"]
            and bool(treatment["completion"]["provider"])
            and treatment["completion"]["provider"]
            == baseline["completion"]["provider"],
            args.bootstrap_samples,
            args.seed,
        ),
        "provider_adjusted_effects_vs_raw": {
            treatment: provider_adjusted_effect(
                rows,
                treatment,
                ARMS[0],
                args.bootstrap_samples,
                args.seed,
            )
            for treatment in ARMS[1:]
        },
        "post_hoc_linear_dose_slope_chrf_per_five_corrections": dose_slope(
            rows, args.bootstrap_samples, args.seed
        ),
        "operations": {
            "rows": len(rows),
            "failures": sum(bool(row["completion"]["error"]) for row in rows),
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
