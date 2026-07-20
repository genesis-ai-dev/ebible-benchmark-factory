#!/usr/bin/env python3
"""Compare Fable, Sonnet, and Qwen on the exact Fable evaluation units."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ebiblebench.sampling import stable_seed
from ebiblebench.statistics import bootstrap_mean_effect, paired_effect


COUNTS = (0, 1, 2, 5, 10, 15, 20, 30, 50)
ARMS = tuple(f"gold_{count:02d}" for count in COUNTS)


def load_rows(run: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in (run / "trials.jsonl").read_text(encoding="utf-8").splitlines()
        if line
    ]


def arm_units(rows: list[dict]) -> dict[str, dict[str, dict]]:
    output: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in rows:
        arm = row["arm"]
        unit = row["unit_id"]
        if unit in output[arm]:
            raise ValueError(f"Duplicate row for {arm}|{unit}")
        output[arm][unit] = row
    return output


def curve(rows: list[dict]) -> dict[str, dict]:
    by_arm = arm_units(rows)
    return {
        arm: {
            "n": len(by_arm[arm]),
            "mean_chrf": float(
                np.mean([row["metrics"]["chrf"] for row in by_arm[arm].values()])
            ),
            "mean_prompt_tokens": float(
                np.mean(
                    [row["completion"]["prompt_tokens"] for row in by_arm[arm].values()]
                )
            ),
        }
        for arm in ARMS
    }


def model_effects(treatment_rows, baseline_rows, label, samples, seed):
    treatment = arm_units(treatment_rows)
    baseline = arm_units(baseline_rows)
    output = {}
    for arm in ARMS:
        units = sorted(set(treatment[arm]).intersection(baseline[arm]))
        differences = [
            treatment[arm][unit]["metrics"]["chrf"]
            - baseline[arm][unit]["metrics"]["chrf"]
            for unit in units
        ]
        output[arm] = bootstrap_mean_effect(
            differences,
            samples=samples,
            seed=stable_seed(seed, arm, label),
            practical_margin=1.0,
        )
    return output


def gain_difference(treatment_rows, baseline_rows, label, samples, seed):
    treatment = arm_units(treatment_rows)
    baseline = arm_units(baseline_rows)
    units = sorted(
        set(treatment["gold_10"])
        & set(treatment["gold_00"])
        & set(baseline["gold_10"])
        & set(baseline["gold_00"])
    )
    values = [
        (
            treatment["gold_10"][unit]["metrics"]["chrf"]
            - treatment["gold_00"][unit]["metrics"]["chrf"]
        )
        - (
            baseline["gold_10"][unit]["metrics"]["chrf"]
            - baseline["gold_00"][unit]["metrics"]["chrf"]
        )
        for unit in units
    ]
    return bootstrap_mean_effect(
        values,
        samples=samples,
        seed=stable_seed(seed, "ten-minus-zero", label),
        practical_margin=1.0,
    )


def matched_rows(rows: list[dict], units: set[str]) -> list[dict]:
    return [row for row in rows if row["unit_id"] in units]


def audit_match(candidate_rows, reference_rows, candidate_name, reference_name):
    candidate = arm_units(candidate_rows)
    reference = arm_units(reference_rows)
    for arm in ARMS:
        if set(candidate[arm]) != set(reference[arm]):
            raise ValueError(
                f"{candidate_name} and {reference_name} unit sets differ for {arm}"
            )
        for unit in candidate[arm]:
            candidate_hash = candidate[arm][unit]["prompt_hash"]
            reference_hash = reference[arm][unit]["prompt_hash"]
            if candidate_hash != reference_hash:
                raise ValueError(
                    f"Prompt differs for {candidate_name}/{reference_name} {arm}|{unit}"
                )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("fable_run", type=Path)
    parser.add_argument("sonnet_run", type=Path)
    parser.add_argument("qwen_run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    fable_rows = load_rows(args.fable_run.expanduser().resolve())
    fable_units = {row["unit_id"] for row in fable_rows}
    sonnet_rows = matched_rows(
        load_rows(args.sonnet_run.expanduser().resolve()), fable_units
    )
    qwen_rows = matched_rows(load_rows(args.qwen_run.expanduser().resolve()), fable_units)
    audit_match(fable_rows, sonnet_rows, "Fable", "Sonnet")
    audit_match(fable_rows, qwen_rows, "Fable", "Qwen")

    samples = args.bootstrap_samples
    seed = args.seed
    payload = {
        "analysis_status": (
            "predeclared exploratory Fable curve; post-hoc matched model comparisons"
        ),
        "matched_units": len(fable_units),
        "run_ids": {
            "fable": args.fable_run.name,
            "sonnet": args.sonnet_run.name,
            "qwen": args.qwen_run.name,
        },
        "curves": {
            "fable": curve(fable_rows),
            "sonnet": curve(sonnet_rows),
            "qwen": curve(qwen_rows),
        },
        "fable_effects_vs_zero": {
            arm: paired_effect(
                fable_rows,
                arm,
                "gold_00",
                "chrf",
                samples=samples,
                seed=seed,
                practical_margin=1.0,
            )
            for arm in ARMS[1:]
        },
        "fable_minus_sonnet_by_count": model_effects(
            fable_rows, sonnet_rows, "fable-minus-sonnet", samples, seed
        ),
        "fable_minus_qwen_by_count": model_effects(
            fable_rows, qwen_rows, "fable-minus-qwen", samples, seed
        ),
        "ten_example_gain_differences": {
            "fable_minus_sonnet": gain_difference(
                fable_rows,
                sonnet_rows,
                "fable-minus-sonnet",
                samples,
                seed,
            ),
            "fable_minus_qwen": gain_difference(
                fable_rows, qwen_rows, "fable-minus-qwen", samples, seed
            ),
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
