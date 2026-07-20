"""Paired estimation and bootstrap uncertainty."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Mapping

import numpy as np

from .sampling import stable_seed


def bootstrap_mean_effect(
    differences: Iterable[float],
    *,
    samples: int = 20_000,
    seed: int = 0,
    practical_margin: float = 2.0,
) -> dict[str, float | int]:
    values = np.asarray(list(differences), dtype=float)
    if len(values) < 2:
        raise ValueError("At least two paired differences are required")
    rng = np.random.default_rng(seed)
    bootstrap = rng.choice(values, (samples, len(values))).mean(axis=1)
    low, high = np.percentile(bootstrap, [2.5, 97.5])
    standard_deviation = float(np.std(values, ddof=1))
    tail = min(int(np.sum(bootstrap <= 0)), int(np.sum(bootstrap >= 0)))
    return {
        "n": len(values),
        "mean_difference": float(np.mean(values)),
        "sd_difference": standard_deviation,
        "standard_error": standard_deviation / math.sqrt(len(values)),
        "ci_low": float(low),
        "ci_high": float(high),
        "bootstrap_two_sided_p": min(1.0, 2 * (tail + 1) / (samples + 1)),
        "probability_mean_leq_zero": float(np.mean(bootstrap <= 0)),
        "probability_within_practical_band": float(
            np.mean(np.abs(bootstrap) < practical_margin)
        ),
        "observed_mde_80pct_power": 2.80 * standard_deviation / math.sqrt(len(values)),
    }


def paired_effect(
    rows: Iterable[Mapping],
    treatment: str,
    baseline: str,
    metric: str,
    *,
    samples: int = 20_000,
    seed: int = 0,
    practical_margin: float = 2.0,
) -> dict:
    by_arm: dict[str, dict[str, Mapping]] = defaultdict(dict)
    for row in rows:
        by_arm[str(row["arm"])][str(row["unit_id"])] = row
    common = sorted(set(by_arm[treatment]).intersection(by_arm[baseline]))
    differences = [
        float(by_arm[treatment][unit]["metrics"][metric])
        - float(by_arm[baseline][unit]["metrics"][metric])
        for unit in common
    ]
    effect = bootstrap_mean_effect(
        differences,
        samples=samples,
        seed=stable_seed(seed, treatment, baseline, metric),
        practical_margin=practical_margin,
    )
    return {
        "treatment": treatment,
        "baseline": baseline,
        "metric": metric,
        "estimand": f"mean paired {metric} difference, treatment minus baseline",
        **effect,
    }


def holm_adjust(p_values: Mapping[str, float]) -> dict[str, float]:
    ordered = sorted(p_values.items(), key=lambda item: item[1])
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for rank, (name, value) in enumerate(ordered):
        running = max(running, min(1.0, value * (total - rank)))
        adjusted[name] = running
    return adjusted
