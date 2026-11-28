"""Complete v1.1 evaluation of FastIsomorphismScorer on the 4-model local LLM ladder:
  1. Gold false-positive audit (clone & rep hinges)
  2. Full 4-model ladder (sampling pool AND production Greedy+samples pool, soft Iso+MBR)
  3. Per-language breakdown (aii, sus, gun, agr, kue)
  4. Project-size scaling sweep (M = 10, 50, 200, 1000, Full) + CPU latency (ms/cand)
  5. Cross-model confidence-gated selective escalation (4B -> Gemma-4 / 27B, 1.5B -> 4B / Gemma-4)
  6. Channel ablation
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebiblebench.corpus import CorpusPair
from fast_iso_scorer import FastIsomorphismScorer
from harness import log_experiment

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


def mbr_scores(cands: list[str]) -> np.ndarray:
    k = len(cands)
    out = np.zeros(k, dtype=np.float64)
    for i in range(k):
        if not (cands[i] or "").strip():
            out[i] = -1.0
            continue
        out[i] = sum(chrf_pp(cands[i], cands[j]) for j in range(k) if j != i) / max(1, k - 1)
    return out


def soft_fuse(iso: np.ndarray, mbr: np.ndarray, w_iso: float = 0.45) -> int:
    iz = (iso - np.mean(iso)) / (np.std(iso) + 1e-6)
    mz = (mbr - np.mean(mbr)) / (np.std(mbr) + 1e-6)
    return int(np.argmax(w_iso * iz + (1.0 - w_iso) * mz))


def load_corpora(units: list[dict]) -> dict[str, list[dict[str, str]]]:
    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"
    by_lang_eval: dict[str, set[int]] = {}
    for u in units:
        by_lang_eval.setdefault(u["lang"], set()).add(u["index"])
    corpora = {}
    for code, fname in LANGUAGES:
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        excl = by_lang_eval[code]
        corpora[code] = [
            {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
            for idx in pair.valid_indices if idx not in excl
        ]
    return corpora


def subsample_corpus(rows: list[dict[str, str]], m: int | None) -> list[dict[str, str]]:
    if m is None or m >= len(rows):
        return rows
    step = len(rows) / float(m)
    return [rows[int(i * step)] for i in range(m)]


def main():
    units = json.loads((OUT_DIR / "panel_100.json").read_text(encoding="utf-8"))
    u_map = {u["unit_id"]: u for u in units}
    corpora = load_corpora(units)
    model_rows = {
        label: [json.loads(l) for l in (OUT_DIR / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        for label, fname in MODELS
    }

    print("=== BUILDING FastIsomorphismScorer v1.1 (Full Disjoint Corpora) ===", flush=True)
    full_scorers = {code: FastIsomorphismScorer(corpora[code], fit_cal=True) for code, _ in LANGUAGES}
    print(f"  Mean build time: {np.mean([s.build_seconds for s in full_scorers.values()]):.2f}s", flush=True)

    # 1. Gold false-positive audit
    cp_g = rp_g = 0
    for u in units:
        b = full_scorers[u["lang"]].score_batch(u["source"], [u["gold"]])[0]
        cp_g += int(b.clone_penalty < -0.01)
        rp_g += int(b.rep_penalty < -0.01)
    print(f"\n=== GOLD FALSE-POSITIVE AUDIT (v1.1) ===\n  GOLD: clone_fire={cp_g}/100 ({cp_g:.1f}%) | rep_fire={rp_g}/100 ({rp_g:.1f}%)")

    # 2. Full 4-Model Ladder (both Samples-Only AND Production Greedy+Samples!)
    print("\n" + "=" * 134)
    print("FASTISO v1.1 — LOCAL LLM MODEL-SIZE UNLOCK LADDER (5 sparse FLORES-absent langs: aii, sus, gun, agr, kue; n=100 NT verses)")
    print("=" * 134)
    print(f"{'Model & Pool':26s} | {'Greedy':>6s} | {'1-Draw':>6s} | {'MBR':>6s} | {'FastIso':>7s} | {'SoftI+M':>7s} | {'Prod MBR':>8s} | {'Prod Iso':>8s} | {'Prod I+M':>8s} | {'Oracle':>6s} | {'ms/c':>5s}")
    print("-" * 134)

    ladder_v11: dict[str, Any] = {}
    # Store per-unit best-candidate score & chrf for cross-model escalation
    best_per_model: dict[str, dict[str, dict[str, Any]]] = {}

    for label, rows in model_rows.items():
        n_avail = len(rows[0]["samples"])
        ladder_v11[label] = {}
        best_per_model[label] = {}
        pools = [("K8", min(8, n_avail))]
        if n_avail >= 16:
            pools.append(("K16", 16))

        for ktag, K in pools:
            keys = ["greedy", "single_mean", "mbr", "fast_iso", "soft_iso_mbr", "prod_mbr", "prod_iso", "prod_iso_mbr", "oracle", "prod_oracle"]
            by_lg: dict[str, dict[str, list[float]]] = {}
            lat_ms = []
            for r in rows:
                u = u_map[r["unit_id"]]
                lg = u["lang"]
                ref = u["gold"]
                src = u["source"]
                cands = r["samples"][:K]
                prod_cands = [r["greedy"]] + cands
                sc = full_scorers[lg]

                t0 = time.perf_counter()
                bds_all = sc.score_batch(src, prod_cands)
                lat_ms.append((time.perf_counter() - t0) * 1000.0 / len(prod_cands))

                iso_p = np.array([b.total for b in bds_all], dtype=np.float64)
                iso_s = iso_p[1:]
                mbr_s = mbr_scores(cands)
                mbr_p = mbr_scores(prod_cands)

                chrfs_p = [chrf_pp(c, ref) for c in prod_cands]
                chrfs_s = chrfs_p[1:]

                idx_s_iso = int(np.argmax(iso_s))
                idx_s_mbr = int(np.argmax(mbr_s))
                idx_s_soft = soft_fuse(iso_s, mbr_s, w_iso=0.45)

                idx_p_iso = int(np.argmax(iso_p))
                idx_p_mbr = int(np.argmax(mbr_p))
                idx_p_soft = soft_fuse(iso_p, mbr_p, w_iso=0.45)

                bkt = by_lg.setdefault(lg, {k: [] for k in keys})
                bkt["greedy"].append(chrfs_p[0])
                bkt["single_mean"].append(float(np.mean(chrfs_s)))
                bkt["mbr"].append(chrfs_s[idx_s_mbr])
                bkt["fast_iso"].append(chrfs_s[idx_s_iso])
                bkt["soft_iso_mbr"].append(chrfs_s[idx_s_soft])
                bkt["prod_mbr"].append(chrfs_p[idx_p_mbr])
                bkt["prod_iso"].append(chrfs_p[idx_p_iso])
                bkt["prod_iso_mbr"].append(chrfs_p[idx_p_soft])
                bkt["oracle"].append(float(np.max(chrfs_s)))
                bkt["prod_oracle"].append(float(np.max(chrfs_p)))

                if K == n_avail:
                    best_per_model[label][u["unit_id"]] = {
                        "lang": lg,
                        "greedy_chrf": chrfs_p[0],
                        "greedy_iso": float(iso_p[0]),
                        "prod_soft_chrf": chrfs_p[idx_p_soft],
                        "prod_soft_iso": float(iso_p[idx_p_soft]),
                        "prod_iso_chrf": chrfs_p[idx_p_iso],
                        "prod_iso_score": float(iso_p[idx_p_iso]),
                    }

            macro = {k: float(np.mean([np.mean(by_lg[lg][k]) for lg in by_lg])) for k in keys}
            macro["ms_per_cand"] = float(np.mean(lat_ms))
            per_lang = {lg: {k: float(np.mean(v)) for k, v in d.items()} for lg, d in sorted(by_lg.items())}
            ladder_v11[label][ktag] = {"macro": macro, "per_lang": per_lang}
            rn = f"{label} [{ktag}]"
            print(
                f"{rn:26s} | {macro['greedy']:6.2f} | {macro['single_mean']:6.2f} | {macro['mbr']:6.2f} | "
                f"{macro['fast_iso']:7.2f} | {macro['soft_iso_mbr']:7.2f} | {macro['prod_mbr']:8.2f} | "
                f"{macro['prod_iso']:8.2f} | {macro['prod_iso_mbr']:8.2f} | {macro['oracle']:6.2f} | {macro['ms_per_cand']:5.2f}"
            )

    print("\n=== PER-LANGUAGE BREAKDOWN (v1.1 max N) ===")
    for label in model_rows:
        ktag = "K16" if "K16" in ladder_v11[label] else "K8"
        print(f"--- {label} [{ktag}] ---")
        for lg, v in ladder_v11[label][ktag]["per_lang"].items():
            print(
                f"  {lg}: grd={v['greedy']:5.2f} 1d={v['single_mean']:5.2f} mbr={v['mbr']:5.2f} "
                f"iso={v['fast_iso']:5.2f} soft={v['soft_iso_mbr']:5.2f} prodI+M={v['prod_iso_mbr']:5.2f} orc={v['oracle']:5.2f}"
            )

    # 3. Cross-Model Confidence-Gated Selective Escalation (Zero Oracle! Uses FastIso score alone!)
    print("\n=== CROSS-MODEL SELECTIVE ESCALATION (FastIso Confidence Gate vs Random Routing) ===")
    escalation_results: dict[str, Any] = {}
    pairs = [
        ("Qwen2.5-1.5B -> Qwen3-4B", "Qwen2.5-1.5B", "Qwen3-4B"),
        ("Qwen3-4B -> Gemma-4-26B-A4B", "Qwen3-4B", "Gemma-4-26B-A4B"),
        ("Qwen3-4B -> Qwen3.8-27B", "Qwen3-4B", "Qwen3.8-27B"),
        ("Qwen2.5-1.5B -> Gemma-4-26B-A4B", "Qwen2.5-1.5B", "Gemma-4-26B-A4B"),
    ]
    for pname, small_m, big_m in pairs:
        # Escalate lowest-FastIso verses within each language (fair per-language quota!)
        e_dict = {}
        line = f"  {pname:32s}"
        for frac in (0.0, 0.25, 0.50, 1.0):
            iso_routed, rand_routed = [], []
            for code, _ in LANGUAGES:
                uids = [u["unit_id"] for u in units if u["lang"] == code]
                k_esc = int(round(frac * len(uids)))
                # Rank by small model's FastIso score (lowest = least consistent with project -> escalate!)
                ranked = sorted(uids, key=lambda uid: best_per_model[small_m][uid]["prod_soft_iso"])
                esc_set = set(ranked[:k_esc])
                vals = [
                    best_per_model[big_m][uid]["prod_soft_chrf"] if uid in esc_set
                    else best_per_model[small_m][uid]["prod_soft_chrf"]
                    for uid in uids
                ]
                iso_routed.append(float(np.mean(vals)))
                # Expected random routing score at fraction frac
                s_mean = float(np.mean([best_per_model[small_m][uid]["prod_soft_chrf"] for uid in uids]))
                b_mean = float(np.mean([best_per_model[big_m][uid]["prod_soft_chrf"] for uid in uids]))
                rand_routed.append((1.0 - frac) * s_mean + frac * b_mean)
            m_iso = float(np.mean(iso_routed))
            m_rnd = float(np.mean(rand_routed))
            e_dict[f"esc_{int(frac*100)}pct"] = {"fast_iso_gate": m_iso, "random_gate": m_rnd, "lift": m_iso - m_rnd}
            line += f" | {int(frac*100):3d}%: {m_iso:5.2f} (rnd {m_rnd:5.2f}, {m_iso-m_rnd:+.2f})"
        print(line)
        escalation_results[pname] = e_dict

    # 4. Project-Size Scaling Sweep (v1.1)
    print("\n=== PROJECT-SIZE SCALING SWEEP v1.1 (M validated segments -> FastIso / Soft Iso+MBR) ===")
    scaling_v11: dict[str, Any] = {}
    for m_label, m_val in [("M=10", 10), ("M=50", 50), ("M=200", 200), ("M=1000", 1000), ("Full", None)]:
        scorers = full_scorers if m_val is None else {c: FastIsomorphismScorer(subsample_corpus(corpora[c], m_val), fit_cal=True) for c, _ in LANGUAGES}
        b_s = float(np.mean([s.build_seconds for s in scorers.values()]))
        m_res = {"mean_build_s": b_s, "models": {}}
        row_str = f"  {m_label:7s} (build {b_s:5.2f}s)"
        for label, rows in model_rows.items():
            lat, by_i, by_s = [], {}, {}
            for r in rows:
                u = u_map[r["unit_id"]]
                cands = r["samples"]
                t0 = time.perf_counter()
                bds = scorers[u["lang"]].score_batch(u["source"], cands)
                lat.append((time.perf_counter() - t0) * 1000.0 / len(cands))
                iso = np.array([b.total for b in bds], dtype=np.float64)
                mbr = mbr_scores(cands)
                by_i.setdefault(u["lang"], []).append(chrf_pp(cands[int(np.argmax(iso))], u["gold"]))
                by_s.setdefault(u["lang"], []).append(chrf_pp(cands[soft_fuse(iso, mbr)], u["gold"]))
            mi = float(np.mean([np.mean(v) for v in by_i.values()]))
            ms = float(np.mean([np.mean(v) for v in by_s.values()]))
            m_res["models"][label] = {"fast_iso": mi, "soft_iso_mbr": ms, "ms_per_cand": float(np.mean(lat))}
            row_str += f" | {label}: {mi:5.2f}/{ms:5.2f} ({np.mean(lat):.2f}ms)"
        print(row_str, flush=True)
        scaling_v11[m_label] = m_res

    # 5. Channel Ablation (v1.1)
    print("\n=== CHANNEL ABLATION (v1.1 Full Corpus, max N) ===")
    ablation_v11 = {}
    channels = [
        ("full", lambda b: b.total),
        ("only_iso_profile", lambda b: b.iso_profile),
        ("only_bidi_echo", lambda b: b.bidi_echo),
        ("only_lexical", lambda b: b.lexical_cons),
        ("only_info_mass", lambda b: b.info_mass),
        ("only_fluency", lambda b: b.fluency_floor),
        ("no_clone_rep", lambda b: b.total - b.clone_penalty - b.rep_penalty),
        ("no_lexical", lambda b: b.total - 1.0 * b.lexical_cons),
        ("no_fluency", lambda b: b.total - 0.85 * b.fluency_floor),
    ]
    for label, rows in model_rows.items():
        pre = []
        for r in rows:
            u = u_map[r["unit_id"]]
            cands = r["samples"]
            bds = full_scorers[u["lang"]].score_batch(u["source"], cands)
            chrfs = [chrf_pp(c, u["gold"]) for c in cands]
            pre.append((u["lang"], bds, chrfs))
        ab = {}
        for cname, fn in channels:
            by_lg = {}
            for lg, bds, chrfs in pre:
                vals = [fn(b) for b in bds]
                by_lg.setdefault(lg, []).append(chrfs[int(np.argmax(vals))])
            ab[cname] = float(np.mean([np.mean(v) for v in by_lg.values()]))
        ablation_v11[label] = ab
        print(f"  {label:18s}: " + " | ".join(f"{k}={v:.2f}" for k, v in ab.items()))

    out = {
        "gold_fp_audit": {"clone_fire_pct": float(cp_g), "rep_fire_pct": float(rp_g)},
        "ladder_v11": ladder_v11,
        "selective_escalation": escalation_results,
        "project_size_scaling": scaling_v11,
        "channel_ablation": ablation_v11,
    }
    out_path = OUT_DIR / "ladder_v11_complete.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    log_experiment({
        "track": "track6_fast_iso_v11_complete",
        "name": "fast_iso_v11_unicode_calibrated_ladder_and_escalation",
        "summary": {
            "gold_fp_audit": out["gold_fp_audit"],
            "ladder_macro": {m: {k: v["macro"] for k, v in d.items()} for m, d in ladder_v11.items()},
            "selective_escalation": escalation_results,
            "project_size_scaling": scaling_v11,
            "channel_ablation": ablation_v11,
        },
    })
    print(f"\nSaved -> {out_path} & logged to ledger.jsonl")


if __name__ == "__main__":
    main()
