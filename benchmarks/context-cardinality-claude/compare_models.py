#!/usr/bin/env python3
"""Compare Claude and Qwen cardinality curves on identical evaluation units."""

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
        output[row["arm"]][row["unit_id"]] = row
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


def matched_model_effects(claude_rows, qwen_rows, samples, seed):
    claude = arm_units(claude_rows)
    qwen = arm_units(qwen_rows)
    output = {}
    for arm in ARMS:
        units = sorted(set(claude[arm]).intersection(qwen[arm]))
        differences = [
            claude[arm][unit]["metrics"]["chrf"]
            - qwen[arm][unit]["metrics"]["chrf"]
            for unit in units
        ]
        output[arm] = bootstrap_mean_effect(
            differences,
            samples=samples,
            seed=stable_seed(seed, arm, "claude-minus-qwen"),
            practical_margin=1.0,
        )
    return output


def difference_in_differences(claude_rows, qwen_rows, samples, seed):
    claude = arm_units(claude_rows)
    qwen = arm_units(qwen_rows)
    units = sorted(
        set(claude["gold_10"])
        & set(claude["gold_00"])
        & set(qwen["gold_10"])
        & set(qwen["gold_00"])
    )
    values = [
        (
            claude["gold_10"][unit]["metrics"]["chrf"]
            - claude["gold_00"][unit]["metrics"]["chrf"]
        )
        - (
            qwen["gold_10"][unit]["metrics"]["chrf"]
            - qwen["gold_00"][unit]["metrics"]["chrf"]
        )
        for unit in units
    ]
    return bootstrap_mean_effect(
        values,
        samples=samples,
        seed=stable_seed(seed, "ten-minus-zero", "difference-in-differences"),
        practical_margin=1.0,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("claude_run", type=Path)
    parser.add_argument("qwen_run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    claude_rows = load_rows(args.claude_run.expanduser().resolve())
    qwen_all = load_rows(args.qwen_run.expanduser().resolve())
    claude_units = {row["unit_id"] for row in claude_rows}
    qwen_rows = [row for row in qwen_all if row["unit_id"] in claude_units]

    claude_by_arm = arm_units(claude_rows)
    qwen_by_arm = arm_units(qwen_rows)
    for arm in ARMS:
        if set(claude_by_arm[arm]) != set(qwen_by_arm[arm]):
            raise ValueError(f"Claude and Qwen unit sets differ for {arm}")
        for unit in claude_by_arm[arm]:
            if (
                claude_by_arm[arm][unit]["prompt_hash"]
                != qwen_by_arm[arm][unit]["prompt_hash"]
            ):
                raise ValueError(f"Prompt differs for {arm}|{unit}")

    samples = args.bootstrap_samples
    seed = args.seed
    payload = {
        "analysis_status": (
            "predeclared Claude curve; post-hoc matched comparison to stored Qwen rows"
        ),
        "claude_run_id": args.claude_run.name,
        "qwen_run_id": args.qwen_run.name,
        "matched_units": len(claude_units),
        "claude_curve": curve(claude_rows),
        "qwen_matched_curve": curve(qwen_rows),
        "claude_effects_vs_zero": {
            arm: paired_effect(
                claude_rows,
                arm,
                "gold_00",
                "chrf",
                samples=samples,
                seed=seed,
                practical_margin=1.0,
            )
            for arm in ARMS[1:]
        },
        "claude_minus_qwen_by_count": matched_model_effects(
            claude_rows, qwen_rows, samples, seed
        ),
        "ten_example_gain_difference_claude_minus_qwen": difference_in_differences(
            claude_rows, qwen_rows, samples, seed
        ),
    }
    encoded = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded, encoding="utf-8")
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
