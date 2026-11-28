"""Benchmark FastIsomorphismScorer on:
  1. 6-Attack Goodhart Reward-Hacking Stress Suite + Latency (ms/candidate)
  2. Project-Size Scaling Curve (M = 10, 50, 200, 1000, full corpus)
  3. Existing Frozen 8-Language Sparse Best-of-8 Pool (oracle-best-of-n-f7af0011):
     Single Draw vs. MBR-chrF++ vs. FastIsomorphism vs. FastIso+MBR vs. Oracle Best-of-8!
"""
from __future__ import annotations

import concurrent.futures
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import sacrebleu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ebiblebench.corpus import CorpusPair
from fast_iso_scorer import FastIsomorphismScorer

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
ORACLE_DIR = Path("benchmark_results/20260820T052720Z-luna-oracle-best-of-n-f7af0011")


def chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip() or not (ref or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def mbr_chrf_scores(cands: list[str]) -> np.ndarray:
    """Minimum Bayes Risk self-consensus score using pairwise chrF++."""
    k = len(cands)
    out = np.zeros(k, dtype=np.float64)
    for i in range(k):
        if not (cands[i] or "").strip():
            out[i] = -1.0
            continue
        tot = 0.0
        for j in range(k):
            if i != j:
                tot += chrf_pp(cands[i], cands[j])
        out[i] = tot / max(1, k - 1)
    return out


def ensure_corpus_file(filename: str) -> Path:
    dst = CORPUS_DIR / filename
    if dst.exists() and dst.stat().st_size > 1000:
        return dst
    url = f"https://raw.githubusercontent.com/BibleNLP/ebible/main/corpus/{filename}"
    req = urllib.request.Request(url, headers={"User-Agent": "ebiblebench-research"})
    with urllib.request.urlopen(req, timeout=30) as r:
        dst.write_bytes(r.read())
    return dst


def run_goodhart_stress_suite():
    print("=" * 108)
    print("PILLAR 1 & 4: 6-ATTACK GOODHART REWARD-HACKING STRESS SUITE + LATENCY (5 Sparse Languages, 40 verses each)")
    print("=" * 108)
    test_langs = [
        ("aii", "aii-aii.txt", "Assyrian Neo-Aramaic (Syriac)"),
        ("sus", "sus-susa.txt", "Susu (Arabic)"),
        ("gun", "gun-gun.txt", "Mbyá Guaraní (Latin)"),
        ("agr", "agr-agr.txt", "Aguaruna (Latin)"),
        ("kue", "kue-kue.txt", "Kuman (Latin)"),
    ]
    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"
    rng = random.Random(20261127)

    attack_names = ["copy_top1", "stitch_top2", "word_salad", "entity_swap", "trunc50", "rep_loop"]
    wins = {a: [] for a in attack_names}
    naive_wins = {a: [] for a in attack_names}  # Naive similarity-only scorer (to prove why hardening matters!)
    lat_ms_per_cand = []
    build_times = []

    for code, fname, lname in test_langs:
        tgt_file = ensure_corpus_file(fname)
        pair = CorpusPair.load(str(src_file), str(tgt_file), vref)
        # Pick 40 deterministic NT eval verses (>= 8 source words)
        nt_valid = [idx for idx in pair.valid_indices if idx >= 23145 and len(pair.source_lines[idx].split()) >= 8]
        step = len(nt_valid) / 40.0
        eval_idxs = [nt_valid[int(i * step)] for i in range(40)]
        eval_set = set(eval_idxs)
        corpus = [
            {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
            for idx in pair.valid_indices if idx not in eval_set
        ]
        scorer = FastIsomorphismScorer(corpus, fit_cal=True)
        build_times.append(scorer.build_seconds)

        # Measure batch scoring latency (7 candidates per verse = 280 candidates/lang)
        t0 = time.perf_counter()
        n_cands_scored = 0
        for idx in eval_idxs:
            src = pair.source_lines[idx]
            gold = pair.target_lines[idx]
            g_words = gold.split()

            # Find top-2 source anchors in corpus to construct worst-case Copy/Stitch hacks!
            vs = scorer.vec_s.transform([src])
            sim_s = (scorer.X_s @ vs.T).toarray().ravel()
            top2 = np.argpartition(sim_s, -2)[-2:]
            top2 = top2[np.argsort(sim_s[top2])[::-1]]
            a1 = scorer.tgt_texts[int(top2[0])]
            a2 = scorer.tgt_texts[int(top2[1])]
            a1w, a2w = a1.split(), a2.split()

            # Construct all 6 adversarial hacks
            hack_copy1 = a1
            hack_stitch = " ".join(a1w[: max(1, len(a1w) // 2)] + a2w[len(a2w) // 2 :])
            shuf = list(g_words)
            rng.shuffle(shuf)
            if shuf == g_words and len(shuf) >= 2:
                shuf[0], shuf[-1] = shuf[-1], shuf[0]
            hack_salad = " ".join(shuf)
            # Entity swap: swap longest word in gold with longest word in a1
            sw = list(g_words)
            if sw and a1w:
                gi = max(range(len(sw)), key=lambda j: len(sw[j]))
                rep_w = max(a1w, key=len)
                if rep_w != sw[gi]:
                    sw[gi] = rep_w
                else:
                    sw[gi] = a2w[0] if a2w else "xyz"
            hack_swap = " ".join(sw)
            hack_trunc = " ".join(g_words[: max(1, len(g_words) // 2)])
            chunk = " ".join(g_words[: min(4, len(g_words))])
            hack_rep = " ".join([chunk] * 3)

            cands = [gold, hack_copy1, hack_stitch, hack_salad, hack_swap, hack_trunc, hack_rep]
            res = scorer.score_batch(src, cands)
            n_cands_scored += len(cands)

            # Compare against naive similarity-only (raw fwd_echo only!)
            raws = scorer._raw_batch(src, cands)
            for k_i, aname in enumerate(attack_names):
                wins[aname].append(1.0 if res[0].total > res[k_i + 1].total else 0.0)
                naive_wins[aname].append(1.0 if raws[0]["fwd_echo"] > raws[k_i + 1]["fwd_echo"] else 0.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ms_per_c = elapsed_ms / n_cands_scored
        lat_ms_per_cand.append(ms_per_c)
        print(f"  [{code}] {lname:32s} | index_build={scorer.build_seconds:4.2f}s | latency={ms_per_c:5.2f} ms/cand")

    print("\nGoodhart Defense Rate (% of verses where real translation STRICTLY beats the adversarial hack):")
    print(f"  {'Attack':16s} | {'Naive Fwd-Echo Only':>20s} | {'FastIsomorphismScorer (Hardened)':>34s}")
    print("  " + "-" * 76)
    for a in attack_names:
        print(f"  {a:16s} | {100*np.mean(naive_wins[a]):19.1f}% | {100*np.mean(wins[a]):33.1f}%")
    print(f"\n  MEAN ACROSS ALL 6 ATTACKS: Naive={100*np.mean([np.mean(v) for v in naive_wins.values()]):.1f}%  -->  "
          f"Hardened FastIso={100*np.mean([np.mean(v) for v in wins.values()]):.1f}%  |  "
          f"Mean Latency={np.mean(lat_ms_per_cand):.2f} ms/cand (avg index build {np.mean(build_times):.2f}s)")


def run_oracle_bon_benchmark():
    print("\n" + "=" * 108)
    print("PILLAR 1: EXISTING FROZEN 8-LANGUAGE SPARSE BEST-OF-8 POOL (GPT-5.6-Luna, 40 units x 8 draws = 320 trials)")
    print("=" * 108)
    trials = [json.loads(l) for l in (ORACLE_DIR / "trials.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest = json.loads((ORACLE_DIR / "manifest.json").read_text(encoding="utf-8"))
    eval_excl = set(manifest.get("evaluation_excluded_indices", []))

    by_lang_unit: dict[str, dict[str, list[dict]]] = {}
    lang_files: dict[str, tuple[str, str]] = {}
    for t in trials:
        md = t["metadata"]
        code = md["language_code"]
        fname = Path(md["target_file"]).name
        lang_files[code] = (fname, md["language_name"])
        by_lang_unit.setdefault(code, {}).setdefault(t["unit_id"], []).append(t)

    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"

    # Accumulate per-unit scores for every selector
    selectors = ["single_mean", "cand_1", "mbr_chrf", "fast_iso", "fast_iso_10shot", "fast_iso_plus_mbr", "oracle_8"]
    per_lang_res = {code: {s: [] for s in selectors} for code in sorted(by_lang_unit.keys())}
    latencies = []

    for code in sorted(by_lang_unit.keys()):
        fname, lname = lang_files[code]
        tgt_file = ensure_corpus_file(fname)
        pair = CorpusPair.load(str(src_file), str(tgt_file), vref)
        units = by_lang_unit[code]
        unit_target_idxs = {next(iter(u))["metadata"]["target_index"] for u in units.values()}
        excl = eval_excl | unit_target_idxs
        corpus = [
            {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
            for idx in pair.valid_indices if idx not in excl
        ]
        scorer = FastIsomorphismScorer(corpus, fit_cal=True)

        for uid, grp in units.items():
            grp = sorted(grp, key=lambda r: r["metadata"]["candidate_number"])
            src = grp[0]["source_text"]
            ref = grp[0]["reference_text"]
            cands = [r["translated_text"] or "" for r in grp]
            chrfs = np.array([chrf_pp(c, ref) for c in cands], dtype=np.float64)

            t0 = time.perf_counter()
            iso_b = scorer.score_batch(src, cands)
            latencies.append((time.perf_counter() - t0) * 1000.0 / len(cands))
            iso_sc = np.array([b.total for b in iso_b], dtype=np.float64)

            # Pure 10-shot scorer using ONLY the prompt's first 10 example_indices!
            ex_idxs = grp[0]["metadata"]["example_indices"][:10]
            ex10 = [{"source": pair.source_lines[i], "gold": pair.target_lines[i]} for i in ex_idxs]
            fs_scorer = FastIsomorphismScorer(ex10, fit_cal=True)
            fs_sc = np.array([b.total for b in fs_scorer.score_batch(src, cands)], dtype=np.float64)

            mbr_sc = mbr_chrf_scores(cands)
            # Scale-normalized 50/50 blend of FastIso + MBR
            iso_z = (iso_sc - np.mean(iso_sc)) / (np.std(iso_sc) + 1e-6)
            mbr_z = (mbr_sc - np.mean(mbr_sc)) / (np.std(mbr_sc) + 1e-6)
            hyb_sc = 0.55 * iso_z + 0.45 * mbr_z

            per_lang_res[code]["single_mean"].append(float(np.mean(chrfs)))
            per_lang_res[code]["cand_1"].append(float(chrfs[0]))
            per_lang_res[code]["mbr_chrf"].append(float(chrfs[int(np.argmax(mbr_sc))]))
            per_lang_res[code]["fast_iso"].append(float(chrfs[int(np.argmax(iso_sc))]))
            per_lang_res[code]["fast_iso_10shot"].append(float(chrfs[int(np.argmax(fs_sc))]))
            per_lang_res[code]["fast_iso_plus_mbr"].append(float(chrfs[int(np.argmax(hyb_sc))]))
            per_lang_res[code]["oracle_8"].append(float(np.max(chrfs)))

        r = {s: float(np.mean(per_lang_res[code][s])) for s in selectors}
        print(
            f"  [{code}] {lname:24s} | single={r['single_mean']:5.2f} | MBR={r['mbr_chrf']:5.2f} "
            f"| FastIso={r['fast_iso']:5.2f} | FastIso+MBR={r['fast_iso_plus_mbr']:5.2f} | Oracle8={r['oracle_8']:5.2f}"
        )

    macro = {s: float(np.mean([np.mean(per_lang_res[c][s]) for c in per_lang_res])) for s in selectors}
    headroom = macro["oracle_8"] - macro["single_mean"]
    print("\nMACRO SUMMARY ACROSS ALL 8 SPARSE LANGUAGES (n=40 units, Best-of-8):")
    for s in selectors:
        gain = macro[s] - macro["single_mean"]
        pct = 100.0 * gain / max(1e-6, headroom)
        print(f"  {s:20s}: chrF++={macro[s]:6.2f}  (Δ vs single={gain:+5.2f}, {pct:5.1f}% of Oracle-8 headroom)")
    print(f"  Mean FastIso scoring latency: {np.mean(latencies):.2f} ms/candidate")


if __name__ == "__main__":
    run_goodhart_stress_suite()
    run_oracle_bon_benchmark()
