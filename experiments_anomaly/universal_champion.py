"""Standalone ebiblebench-compatible Universal Source-Only Anomaly Detector (Zero Pretrained Weights, Zero Exact Lookup).

Usage with ebiblebench:
    ebiblebench corruptions-score experiments_anomaly/universal_champion.py benchmark-data/gold-corruption-v3

Environment variable override:
    UNIVERSAL_CHAMPION_BUNDLE=/path/to/v2_cpu_champion_all37.joblib (or v1_18 for strict unseen CONFIRM-19 eval)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import joblib
import numpy as np

_HERE = (
    Path(__file__).resolve().parent
    if "__file__" in globals()
    else (Path.cwd() / "experiments_anomaly").resolve()
)
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from engine_v2 import LanguageModelPackV2

_PACK_CACHE: dict[tuple[int, int, int], LanguageModelPackV2] = {}
_BUNDLE_CACHE: dict[str, dict] = {}


def _load_bundle() -> dict:
    path = os.environ.get(
        "UNIVERSAL_CHAMPION_BUNDLE",
        str(_HERE / "models" / "v2_cpu_champion_all37.joblib"),
    )
    hit = _BUNDLE_CACHE.get(path)
    if hit is None:
        hit = joblib.load(path)
        _BUNDLE_CACHE[path] = hit
    return hit


def _get_pack(corpus) -> LanguageModelPackV2:
    rows = list(corpus or ())
    key = (len(rows), id(rows[0]) if rows else 0, id(rows[-1]) if rows else 0)
    pack = _PACK_CACHE.get(key)
    if pack is None:
        # Keep memory bounded when scoring 37 languages sequentially
        if len(_PACK_CACHE) >= 2:
            _PACK_CACHE.clear()
        pack = LanguageModelPackV2(rows, fit_cal=True)
        _PACK_CACHE[key] = pack
    return pack


def score_candidate(source: str, candidate: str, examples=(), corpus=()) -> dict[str, float]:
    """Return continuous anomaly probability and per-break-type probabilities."""
    text = candidate or ""
    if not text.strip():
        return {"anomaly_prob": 1.0, "flag": 1.0}
    bundle = _load_bundle()
    pack = _get_pack(corpus)
    feats = pack.extract(source, text)
    keys = bundle["keys"]
    x = np.array([[feats.get(k, 0.0) for k in keys]], dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=15.0, neginf=-15.0)
    p_lgb = bundle["clf_lgb"].predict_proba(x)[0]
    p_lr = bundle["clf_lr"].predict_proba(x)[0]
    probs = bundle["w_lgb"] * p_lgb + bundle["w_lr"] * p_lr
    anom = float(1.0 - probs[0])
    out = {
        "anomaly_prob": anom,
        "flag": 1.0 if anom >= bundle["threshold"] else 0.0,
    }
    for name, p in zip(bundle["break_order"], probs):
        out[f"p_{name}"] = float(p)
    return out


def flag(source, candidate, examples, corpus) -> bool:
    """Drop-in ebiblebench corruptions-score interface."""
    return bool(score_candidate(source, candidate, examples, corpus)["flag"] >= 0.5)
