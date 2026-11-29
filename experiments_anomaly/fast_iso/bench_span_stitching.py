"""Experiment 7A (Zero-LLM-Call CPU Benchmark):
Tests Multi-Draft Span Stitching ("Clause Mix-and-Match") on the frozen 4,800-draft pool
across 4 local models (1.5B, 4B, Gemma-4-A4B, 27B) and 5 sparse languages!
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import sacrebleu

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebiblebench.corpus import CorpusPair
from fast_iso_scorer import FastIsomorphismScorer
from harness import log_experiment
from span_engine import stitch_draft_lattice

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
OUT_DIR = Path("experiments_anomaly/fast_iso/ladder")

LANGUAGES = [
    ("aii", "aii-aii.txt"),
    ("sus", "sus-susa.txt"),
    ("gun", "gun-gun.txt"),
    ("agr", "agr-agr.txt"),
    ("kue", "kue-kue.txt"),
]

MODELS = [
    ("Qwen2.5-1.5B", "gens_qwen2.5-1.5b.jsonl"),
    ("Qwen3-4B", "gens_qwen3-4b.jsonl"),
    ("Gemma-4-26B-A4B", "gens_gemma-4-26b-a4b.jsonl"),
    ("Qwen3.8-27B", "gens_qwen3.8-27b.jsonl"),
]


def chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip() or not (ref or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def main():
    units = json.loads((OUT_DIR / "panel_100.json").read_text(encoding="utf-8"))
    u_map = {u["unit_id"]: u for u in units}
    by_lg: dict[str, set[int]] = {}
    for u in units:
        by_lg.setdefault(u["lang"], set()).add(u["index"])

    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"
    # Use the sub-millisecond M=1000 sweet spot!
    scorers = {}
    for code, fname in LANGUAGES:
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        excl = by_lg[code]
        rows = [{"source": pair.source_lines[i], "gold": pair.target_lines[i]} for i in pair.valid_indices if i not in excl]
        step = len(rows) / 1000.0 if len(rows) > 1000 else 1.0
        sub = [rows[int(i * step)] for i in range(min(1000, len(rows)))]
        scorers[code] = FastIsomorphismScorer(sub, fit_cal=True)

    print("=" * 120)
    print("EXPERIMENT 7A: ZERO-LLM-CALL MULTI-DRAFT SPAN STITCHING (CPU Decision Model, M=1000 FastIso v1.1)")
    print("=" * 120)
    print(f"{'Model (Prod Greedy+K)':24s} | {'Greedy':>6s} | {'Prod I+M':>8s} | {'Stitch':>7s} | {'St+Gloss':>8s} | {'Δ Stitch':>8s} | {'Win/Tie/Loss':>12s} | {'Edits':>5s} | {'ms/v':>6s}")
    print("-" * 120)

    summary = {}
    for label, fname in MODELS:
        rows = [json.loads(l) for l in (OUT_DIR / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        by_l = {lg: {"grd": [], "base": [], "st": [], "stg": []} for lg, _ in LANGUAGES}
        wins = ties = losses = 0
        tot_edits = 0
        lat = []

        for r in rows:
            u = u_map[r["unit_id"]]
            lg = u["lang"]
            ref = u["gold"]
            pool = [r["greedy"]] + r["samples"]
            sc = scorers[lg]

            t0 = time.perf_counter()
            st_txt, info = stitch_draft_lattice(sc, u["source"], pool, w_iso=0.45, max_edits=3, min_support=2, use_glossary_swaps=False)
            lat.append((time.perf_counter() - t0) * 1000.0)
            stg_txt, _ = stitch_draft_lattice(sc, u["source"], pool, w_iso=0.45, max_edits=3, min_support=2, use_glossary_swaps=True)

            base_txt = pool[info["base_idx"]]
            c_grd = chrf_pp(r["greedy"], ref)
            c_base = chrf_pp(base_txt, ref)
            c_st = chrf_pp(st_txt, ref)
            c_stg = chrf_pp(stg_txt, ref)

            by_l[lg]["grd"].append(c_grd)
            by_l[lg]["base"].append(c_base)
            by_l[lg]["st"].append(c_st)
            by_l[lg]["stg"].append(c_stg)
            tot_edits += info["edits"]
            if c_st > c_base + 1e-4:
                wins += 1
            elif c_st < c_base - 1e-4:
                losses += 1
            else:
                ties += 1

        m_grd = float(np.mean([np.mean(v["grd"]) for v in by_l.values()]))
        m_base = float(np.mean([np.mean(v["base"]) for v in by_l.values()]))
        m_st = float(np.mean([np.mean(v["st"]) for v in by_l.values()]))
        m_stg = float(np.mean([np.mean(v["stg"]) for v in by_l.values()]))
        wtl = f"{wins}/{ties}/{losses}"
        print(
            f"{label:24s} | {m_grd:6.2f} | {m_base:8.2f} | {m_st:7.2f} | {m_stg:8.2f} | "
            f"{m_st - m_base:+7.2f}  | {wtl:>12s} | {tot_edits:5d} | {np.mean(lat):6.1f}"
        )
        summary[label] = {
            "greedy": m_grd,
            "prod_iso_mbr": m_base,
            "stitch": m_st,
            "stitch_plus_glossary": m_stg,
            "delta_stitch": m_st - m_base,
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "total_edits": tot_edits,
            "ms_per_verse": float(np.mean(lat)),
        }

    (OUT_DIR / "exp7a_span_stitching.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_experiment({"track": "track7a_cpu_span_stitching", "name": "multi_draft_lattice_stitching_m1000", "summary": summary})
    print(f"\nSaved -> {OUT_DIR / 'exp7a_span_stitching.json'}")


if __name__ == "__main__":
    main()
