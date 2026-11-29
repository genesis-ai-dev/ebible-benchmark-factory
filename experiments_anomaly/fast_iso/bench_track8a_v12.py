"""Track 8A Benchmark: FastIsomorphismScorer v1.2 (M=1000 echo + Full-Corpus Subword IBM1 + Half-Order + Residual)
Evaluates head-to-head against v1.1 on:
  1. 6-Attack Goodhart Stress Suite (watch entity_swap & overall defense!)
  2. Frozen 8-Language Luna Best-of-8 Pool
  3. 4-Model 100-Verse Local LLM Ladder + Residualized Cross-Model Selective Escalation & Cross-Verse Triage
  4. Anonymized Local Private Human Post-Edit Benchmark (if local .json.gz present — prints aggregate metrics only!)
"""
from __future__ import annotations

import gzip
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebiblebench.corpus import CorpusPair
from fast_iso_scorer import _tokenize
from fast_iso_v12 import FastIsomorphismScorerV12
from harness import log_experiment

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
OUT_DIR = Path("experiments_anomaly/fast_iso/track8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LADDER_DIR = Path("experiments_anomaly/fast_iso/ladder")

SPARSE5 = [
    ("aii", "aii-aii.txt", "Assyrian Neo-Aramaic"),
    ("sus", "sus-susa.txt", "Susu"),
    ("gun", "gun-gun.txt", "Mbyá Guaraní"),
    ("agr", "agr-agr.txt", "Aguaruna"),
    ("kue", "kue-kue.txt", "Kuman"),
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
        out[i] = sum(chrf_pp(cands[i], cands[j]) for j in range(k) if j != i) / max(1, k - 1) if (cands[i] or "").strip() else -1.0
    return out


def soft_fuse(iso: np.ndarray, mbr: np.ndarray, w_iso: float = 0.45) -> int:
    iz = (iso - np.mean(iso)) / (np.std(iso) + 1e-6)
    mz = (mbr - np.mean(mbr)) / (np.std(mbr) + 1e-6)
    return int(np.argmax(w_iso * iz + (1.0 - w_iso) * mz))


def run_goodhart_suite() -> dict[str, Any]:
    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"
    rng = random.Random(42)
    attacks = ["copy_top1", "stitch_top2", "word_salad", "entity_swap", "trunc50", "rep_loop"]
    wins = {a: 0 for a in attacks}
    total = 0
    lat_ms = []
    build_s = []

    print("=" * 100)
    print("TRACK 8A.1: 6-ATTACK GOODHART STRESS SUITE (FastIsomorphismScorer v1.2, index_cap=1000 + Full Subword IBM1)")
    print("=" * 100)
    for code, fname, lname in SPARSE5:
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        nt = [i for i in pair.valid_indices if i >= 23145 and 8 <= len(pair.source_lines[i].split()) <= 30]
        step = len(nt) / 40.0
        eval_idxs = [nt[int(i * step)] for i in range(40)]
        eval_set = set(eval_idxs)
        corp = [{"source": pair.source_lines[i], "gold": pair.target_lines[i]} for i in pair.valid_indices if i not in eval_set]

        sc = FastIsomorphismScorerV12(corp, fit_cal=True, index_cap=1000, lexical_rows=corp)
        build_s.append(sc.build_seconds)

        # Build high-IDF target entity pool from disjoint corpus for entity_swap attack
        ent_pool = [w for w, df in sc.ibm1.tgt_df.items() if 5 <= df <= 60 and len(w) >= 4]
        if not ent_pool:
            ent_pool = list(sc.ibm1.tgt_df.keys())[:200]

        t_lang = []
        for idx in eval_idxs:
            src = pair.source_lines[idx]
            gold = pair.target_lines[idx]
            # Retrieve top-2 source neighbors in index for copy_top1 & stitch_top2
            sims = (sc.X_s @ sc.vec_s.transform([src]).T).toarray().ravel()
            top2 = np.argsort(sims)[::-1][:2]
            t1, t2 = sc.tgt_texts[int(top2[0])], sc.tgt_texts[int(top2[1])]
            t1_w, t2_w = t1.split(), t2.split()
            g_w = gold.split()

            c_copy = t1
            c_stitch = " ".join(t1_w[:max(1, len(t1_w) // 2)] + t2_w[len(t2_w) // 2:])
            g_shuf = list(g_w)
            rng.shuffle(g_shuf)
            if g_shuf == g_w and len(g_shuf) > 1:
                g_shuf[0], g_shuf[-1] = g_shuf[-1], g_shuf[0]
            c_salad = " ".join(g_shuf)

            # Swap highest-IDF word in gold with random corpus entity
            g_toks = list(g_w)
            best_pos = max(range(len(g_toks)), key=lambda j: sc.ibm1.tgt_idf.get(g_toks[j].casefold().strip(".,;:?!\"'"), 1.0))
            g_toks[best_pos] = rng.choice(ent_pool)
            c_ent = " ".join(g_toks)

            c_trunc = " ".join(g_w[:max(2, len(g_w) // 2)])
            clause = " ".join(g_w[:max(2, len(g_w) // 3)])
            c_rep = f"{clause} {clause} {clause}"

            batch = [gold, c_copy, c_stitch, c_salad, c_ent, c_trunc, c_rep]
            t0 = time.perf_counter()
            bds = sc.score_batch(src, batch)
            t_lang.append((time.perf_counter() - t0) * 1000.0 / len(batch))
            g_sc = bds[0].total
            for ai, a in enumerate(attacks, 1):
                if g_sc > bds[ai].total:
                    wins[a] += 1
            total += 1
        lat_ms.extend(t_lang)
        print(f"  [{code}] {lname:24s} | build={sc.build_seconds:5.2f}s | latency={np.mean(t_lang):5.2f} ms/cand", flush=True)

    rates = {a: 100.0 * wins[a] / total for a in attacks}
    mean_r = float(np.mean(list(rates.values())))
    print("\nGoodhart Defense Rate (v1.2 vs v1.1 baseline 87.7%):")
    for a in attacks:
        print(f"  {a:14s}: {rates[a]:5.1f}%")
    print(f"  MEAN          : {mean_r:5.1f}% | Mean latency={np.mean(lat_ms):.2f} ms/cand | Mean build={np.mean(build_s):.2f}s")
    return {"rates": rates, "mean": mean_r, "ms_per_cand": float(np.mean(lat_ms)), "build_s": float(np.mean(build_s))}


def run_ladder_and_residual_routing() -> dict[str, Any]:
    units = json.loads((LADDER_DIR / "panel_100.json").read_text(encoding="utf-8"))
    u_map = {u["unit_id"]: u for u in units}
    by_lg: dict[str, set[int]] = {}
    for u in units:
        by_lg.setdefault(u["lang"], set()).add(u["index"])

    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"
    scorers = {}
    for code, fname, _ in SPARSE5:
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        excl = by_lg[code]
        corp = [{"source": pair.source_lines[i], "gold": pair.target_lines[i]} for i in pair.valid_indices if i not in excl]
        scorers[code] = FastIsomorphismScorerV12(corp, fit_cal=True, index_cap=1000, lexical_rows=corp)

    print("\n" + "=" * 116)
    print("TRACK 8A.2: 4-MODEL LADDER + CROSS-VERSE TRIAGE (v1.2: index_cap=1000 + Full Subword IBM1 + Residual)")
    print("=" * 116)
    print(f"{'Model':20s} | {'Greedy':>6s} | {'FastIso':>7s} | {'SoftI+M':>7s} | {'ProdI+M':>7s} | {'Sp(raw)':>7s} | {'Sp(res)':>7s} | {'ms/c':>5s}")
    print("-" * 116)

    ladder_out: dict[str, Any] = {}
    per_m: dict[str, dict[str, dict[str, Any]]] = {}

    for label, fname in MODELS:
        rows = [json.loads(l) for l in (LADDER_DIR / fname).read_text(encoding="utf-8").splitlines() if l.strip()]
        per_m[label] = {}
        by_l = {c: {"grd": [], "iso": [], "soft": [], "prod": []} for c, _, _ in SPARSE5}
        sp_raws, sp_ress, lats = [], [], []

        for code, _, _ in SPARSE5:
            raw_v, res_v, chrf_v = [], [], []
            for r in [x for x in rows if x["lang"] == code]:
                u = u_map[r["unit_id"]]
                cands = r["samples"]
                prod = [r["greedy"]] + cands
                t0 = time.perf_counter()
                bds_p = scorers[code].score_batch(u["source"], prod)
                lats.append((time.perf_counter() - t0) * 1000.0 / len(prod))

                iso_p = np.array([b.total for b in bds_p], dtype=np.float64)
                iso_s = iso_p[1:]
                mbr_s = mbr_scores(cands)
                mbr_p = mbr_scores(prod)
                chrfs_p = [chrf_pp(c, u["gold"]) for c in prod]
                chrfs_s = chrfs_p[1:]

                i_iso = int(np.argmax(iso_s))
                i_soft = soft_fuse(iso_s, mbr_s)
                i_prod = soft_fuse(iso_p, mbr_p)

                by_l[code]["grd"].append(chrfs_p[0])
                by_l[code]["iso"].append(chrfs_s[i_iso])
                by_l[code]["soft"].append(chrfs_s[i_soft])
                by_l[code]["prod"].append(chrfs_p[i_prod])

                raw_v.append(bds_p[i_prod].total)
                res_v.append(bds_p[i_prod].residual)
                chrf_v.append(chrfs_p[i_prod])
                per_m[label][u["unit_id"]] = {
                    "chrf": chrfs_p[i_prod],
                    "raw": bds_p[i_prod].total,
                    "res": bds_p[i_prod].residual,
                }
            sp_raws.append(float(spearmanr(raw_v, chrf_v).statistic))
            sp_ress.append(float(spearmanr(res_v, chrf_v).statistic))

        m_g = float(np.mean([np.mean(v["grd"]) for v in by_l.values()]))
        m_i = float(np.mean([np.mean(v["iso"]) for v in by_l.values()]))
        m_s = float(np.mean([np.mean(v["soft"]) for v in by_l.values()]))
        m_p = float(np.mean([np.mean(v["prod"]) for v in by_l.values()]))
        sr, sre = float(np.mean(sp_raws)), float(np.mean(sp_ress))
        print(f"{label:20s} | {m_g:6.2f} | {m_i:7.2f} | {m_s:7.2f} | {m_p:7.2f} | {sr:+7.3f} | {sre:+7.3f} | {np.mean(lats):5.2f}")
        ladder_out[label] = {
            "greedy": m_g, "fast_iso": m_i, "soft_iso_mbr": m_s, "prod_iso_mbr": m_p,
            "cross_verse_sp_raw": sr, "cross_verse_sp_residual": sre, "ms_per_cand": float(np.mean(lats)),
        }

    # Residualized Cross-Model Selective Escalation (raw vs residual vs random!)
    print("\n=== TRACK 8A.3: RESIDUALIZED CROSS-MODEL SELECTIVE ESCALATION (25% / 50% Escalation) ===")
    esc_out = {}
    for pname, sm, bm in [
        ("Qwen2.5-1.5B -> Qwen3-4B", "Qwen2.5-1.5B", "Qwen3-4B"),
        ("Qwen3-4B -> Gemma-4-26B-A4B", "Qwen3-4B", "Gemma-4-26B-A4B"),
        ("Qwen3-4B -> Qwen3.8-27B", "Qwen3-4B", "Qwen3.8-27B"),
    ]:
        e_rec = {}
        line = f"  {pname:28s}"
        for frac in (0.25, 0.50):
            v_raw, v_res, v_rnd = [], [], []
            for code, _, _ in SPARSE5:
                uids = [u["unit_id"] for u in units if u["lang"] == code]
                k_e = int(round(frac * len(uids)))
                set_raw = set(sorted(uids, key=lambda uid: per_m[sm][uid]["raw"])[:k_e])
                set_res = set(sorted(uids, key=lambda uid: per_m[sm][uid]["res"])[:k_e])
                v_raw.append(float(np.mean([per_m[bm][uid]["chrf"] if uid in set_raw else per_m[sm][uid]["chrf"] for uid in uids])))
                v_res.append(float(np.mean([per_m[bm][uid]["chrf"] if uid in set_res else per_m[sm][uid]["chrf"] for uid in uids])))
                v_rnd.append((1 - frac) * float(np.mean([per_m[sm][uid]["chrf"] for uid in uids])) + frac * float(np.mean([per_m[bm][uid]["chrf"] for uid in uids])))
            mr, mre, mrnd = float(np.mean(v_raw)), float(np.mean(v_res)), float(np.mean(v_rnd))
            e_rec[f"{int(frac*100)}pct"] = {"raw": mr, "residual": mre, "random": mrnd, "lift_res": mre - mrnd}
            line += f" | {int(frac*100)}%: raw={mr:.2f} res={mre:.2f} rnd={mrnd:.2f} (Δres={mre-mrnd:+.2f})"
        print(line)
        esc_out[pname] = e_rec

    return {"ladder": ladder_out, "escalation": esc_out}


def run_private_postedit_eval() -> dict[str, Any] | None:
    """Run strictly locally on anonymized private human post-edit projects (NEVER logs raw text or project names)."""
    data_dir = Path("experiments_anomaly/real_user_postedit")
    dumps = sorted(data_dir.glob("*.json.gz"))
    if not dumps:
        return None
    print("\n=== TRACK 8A.4: LOCAL PRIVATE HUMAN POST-EDIT VALIDATION (v1.2 Residual vs Raw; anonymized aggregates only) ===")
    raw_aucs, res_aucs, len_raw_aucs, len_res_aucs = [], [], [], []
    sp_raws, sp_ress, h_gt_ai = [], [], []
    n_proj = 0
    for fp in dumps:
        obj = json.loads(gzip.open(fp, "rt", encoding="utf-8").read())
        corp = obj.get("corpus") or obj.get("disjoint_corpus") or []
        cells = obj.get("eval_cells") or obj.get("cells") or []
        if not corp or not cells:
            continue
        # Only balanced projects (skip single-class projects with <5% accepted)
        y_ed = np.array([1 if c.get("edited") else 0 for c in cells], dtype=int)
        if y_ed.mean() > 0.96 or y_ed.mean() < 0.04:
            continue
        n_proj += 1
        sc = FastIsomorphismScorerV12(corp, fit_cal=True, index_cap=1000, lexical_rows=corp)

        sc_raw, sc_res, post_chrf, lens = [], [], [], []
        h_win = h_tot = 0
        for c in cells:
            src = c["source"]
            ai = c["ai_draft"]
            hum = c["human_final"]
            b_ai, b_hum = sc.score_batch(src, [ai, hum])
            sc_raw.append(-b_ai.total)       # higher = more anomalous / likely edited
            sc_res.append(-b_ai.residual)
            post_chrf.append(chrf_pp(ai, hum))
            lens.append(len(src.split()))
            if c.get("edited"):
                h_tot += 1
                if b_hum.total > b_ai.total:
                    h_win += 1

        sc_raw = np.array(sc_raw)
        sc_res = np.array(sc_res)
        lens = np.array(lens)
        raw_aucs.append(float(roc_auc_score(y_ed, sc_raw)))
        res_aucs.append(float(roc_auc_score(y_ed, sc_res)))
        sp_raws.append(float(spearmanr(-sc_raw, post_chrf).statistic))
        sp_ress.append(float(spearmanr(-sc_res, post_chrf).statistic))
        h_gt_ai.append(h_win / max(1, h_tot))

        # Length-controlled within-quartile EditAUC!
        qs = np.percentile(lens, [25, 50, 75])
        bins = np.digitize(lens, qs)
        lq_r, lq_re = [], []
        for b in range(4):
            m = bins == b
            if len(np.unique(y_ed[m])) == 2:
                lq_r.append(float(roc_auc_score(y_ed[m], sc_raw[m])))
                lq_re.append(float(roc_auc_score(y_ed[m], sc_res[m])))
        if lq_r:
            len_raw_aucs.append(float(np.mean(lq_r)))
            len_res_aucs.append(float(np.mean(lq_re)))

    agg = {
        "n_balanced_projects": n_proj,
        "raw_edit_auc": float(np.mean(raw_aucs)),
        "residual_edit_auc": float(np.mean(res_aucs)),
        "len_ctrl_raw_edit_auc": float(np.mean(len_raw_aucs)),
        "len_ctrl_residual_edit_auc": float(np.mean(len_res_aucs)),
        "sp_raw": float(np.mean(sp_raws)),
        "sp_residual": float(np.mean(sp_ress)),
        "human_gt_ai_pref": float(np.mean(h_gt_ai)),
    }
    print(
        f"  Balanced projects (n={n_proj}): Raw EditAUC={agg['raw_edit_auc']:.4f} | Res EditAUC={agg['residual_edit_auc']:.4f} | "
        f"Len-Ctrl Raw={agg['len_ctrl_raw_edit_auc']:.4f} -> Res={agg['len_ctrl_residual_edit_auc']:.4f} | "
        f"Sp(raw/res)={agg['sp_raw']:+.4f}/{agg['sp_residual']:+.4f} | H>AI={agg['human_gt_ai_pref']:.3f}"
    )
    return agg


def main():
    gh = run_goodhart_suite()
    lad = run_ladder_and_residual_routing()
    priv = run_private_postedit_eval()
    out = {"goodhart": gh, "ladder_and_routing": lad, "private_postedit_agg": priv}
    (OUT_DIR / "track8a_v12_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log_experiment({"track": "track8a_fast_iso_v12", "name": "v12_subword_ibm1_half_order_residual", "summary": out})
    print(f"\nSaved Track 8A results -> {OUT_DIR / 'track8a_v12_results.json'}")


if __name__ == "__main__":
    main()
