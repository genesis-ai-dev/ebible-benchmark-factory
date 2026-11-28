"""Zero-training, zero-pretrained-weights Universal Reference-Free QE & Best-of-N Reranker.

Works on ANY language or script using ONLY:
  - Mode 1 (--mode 10shot): 10 parallel examples (instant, zero corpus, zero ML!)
  - Mode 2 (--mode corpus): Parallel project corpus (internal-consistency relational echo + alignment + surprisal)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from engine_v2 import LanguageModelPackV2, fewshot_10_profile_v2


def score_10shot(source: str, candidate: str, examples: list[dict[str, str]]) -> dict[str, float]:
    """Reference-free 10-shot relational quality profile (zero corpus, zero ML)."""
    return fewshot_10_profile_v2(source, candidate, examples)


def rerank_10shot(source: str, candidates: list[str], examples: list[dict[str, str]]) -> list[tuple[int, float, dict[str, float]]]:
    """Rank multiple candidate translations purely by 10-shot internal consistency (highest first)."""
    rows = []
    for idx, cand in enumerate(candidates):
        prof = fewshot_10_profile_v2(source, cand, examples)
        score = float(prof.get("fs10_param_free_score", prof.get("fs10_rsa_mean_tgt", 0.0)))
        rows.append((idx, score, prof))
    rows.sort(key=lambda t: t[1], reverse=True)
    return rows


def score_corpus_pack(pack: LanguageModelPackV2, source: str, candidate: str) -> dict[str, float]:
    """Parameter-free corpus-backed internal-consistency QE score (zero supervised training)."""
    f = pack.extract(source, candidate)
    # 5 core zero-ML algorithmic internal-consistency channels (all z-scored out-of-fold per language)
    z_channels = [
        +f.get("z_rsa_fwd_echo_gap", 0.0),
        +f.get("z_rsa_rev_echo_gap", 0.0),
        +f.get("z_align_sym_idf_sum", 0.0),
        +f.get("z_ncd_echo_gap", 0.0),
        -f.get("z_lm_c_bpc", 0.0),
    ]
    return {
        "qe_score": float(np.mean(z_channels)),
        "z_rsa_fwd_echo": float(f.get("z_rsa_fwd_echo_gap", 0.0)),
        "z_rsa_rev_echo": float(f.get("z_rsa_rev_echo_gap", 0.0)),
        "z_align_sym_idf": float(f.get("z_align_sym_idf_sum", 0.0)),
        "z_ncd_echo": float(f.get("z_ncd_echo_gap", 0.0)),
        "neg_z_lm_c_bpc": float(-f.get("z_lm_c_bpc", 0.0)),
    }


if __name__ == "__main__":
    # Quick self-test on 1 verse of low-resource-traces-v1 (Assyrian Neo-Aramaic, Syriac script!)
    sample_path = Path("benchmark-data/low-resource-traces-v1/data/traces/aii.jsonl")
    if sample_path.exists():
        row = json.loads(sample_path.read_text(encoding="utf-8").splitlines()[0])
        cands = [g["output"] for g in row["generations"]]
        ex10 = [g for g in row["generations"] if g["keep_fraction"] == 1.0][0]["examples"]
        ranked = rerank_10shot(row["source"], cands, ex10)
        print(f"Self-test on aii ({row['verse_id']}): top candidate idx={ranked[0][0]}, score={ranked[0][1]:.4f}")
