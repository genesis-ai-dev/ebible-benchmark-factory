"""Track B: Universal reference-free QE & draft-vs-gold anomaly detection on low-resource-traces-v1.

Tests BOTH:
  1) Pure 10-shot relational profiling (ONLY the 10 retrieved examples — zero corpus, zero model!)
  2) Corpus-backed universal detector trained ONLY on the OTHER 34 languages of gold-corruption-v3
     (strictly zero-shot on aii [Syriac], sus [Arabic], gun [Latin] — all FLORES-absent!)
"""
from __future__ import annotations

import json
import math
import sys
import unicodedata
from pathlib import Path

import lightgbm as lgb
import numpy as np
import sacrebleu
import zstandard as zstd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ebiblebench.corpus import CorpusPair
from engine import LanguageModelPack, safe_pearson, safe_spearman, tokenize

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
TRACES_DIR = Path("benchmark-data/low-resource-traces-v1")
V3_CACHE = Path("experiments_anomaly/v3_features.npz")
BREAK_ORDER = ("human", "wrong_verse", "omit", "neighbor_graft", "name_number", "char_edit")
BREAK_TO_ID = {k: i for i, k in enumerate(BREAK_ORDER)}


def chrf_sentence(hyp: str, ref: str) -> float:
    if not (hyp or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def fewshot_10_profile(source: str, candidate: str, examples: list[dict]) -> dict[str, float]:
    """Pure 10-shot relational profiling — ONLY sees (source, candidate, 10 examples)."""
    s_ex = [e["source"] for e in examples]
    t_ex = [e["gold"] for e in examples]
    s_all = [source] + s_ex
    t_all = [candidate or ""] + t_ex

    # 1. Char 3-5 gram TF-IDF relational profile [d(q, e_1) .. d(q, e_10)]
    vs = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(s_all)
    vt = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(t_all)
    ps = (vs[0] @ vs[1:].T).toarray().ravel()
    pt = (vt[0] @ vt[1:].T).toarray().ravel()

    # 2. Fixed zstd NCD profile (shared compression saving across the 10 examples!)
    zc = zstd.ZstdCompressor(level=3)
    c0 = len(zc.compress(b""))
    def clen(txt):
        return max(1, len(zc.compress(unicodedata.normalize("NFKC", txt or "").encode("utf-8"))) - c0)
    cs_q = clen(source)
    ct_q = clen(candidate)
    ncd_s = []
    ncd_t = []
    for se, te in zip(s_ex, t_ex):
        cs_e, ct_e = clen(se), clen(te)
        ncd_s.append((cs_e + cs_q - clen(se + "\n" + source)) / max(1.0, min(cs_e, cs_q)))
        ncd_t.append((ct_e + ct_q - clen(te + "\n" + (candidate or ""))) / max(1.0, min(ct_e, ct_q)))
    ncd_s = np.array(ncd_s, dtype=np.float64)
    ncd_t = np.array(ncd_t, dtype=np.float64)

    # 3. Relative length & compression-mass profile (z-score of candidate ratio vs the 10 examples!)
    len_ratios = np.array([len(te) / max(1, len(se)) for se, te in zip(s_ex, t_ex)], dtype=np.float64)
    q_len_ratio = len(candidate or "") / max(1, len(source))
    len_z = abs(q_len_ratio - np.mean(len_ratios)) / (np.std(len_ratios) + 0.05)

    comp_ratios = np.array([clen(te) / max(1, clen(se)) for se, te in zip(s_ex, t_ex)], dtype=np.float64)
    q_comp_ratio = ct_q / max(1, cs_q)
    comp_z = abs(q_comp_ratio - np.mean(comp_ratios)) / (np.std(comp_ratios) + 0.05)

    # 4. Target char-3gram attestation rate against the 10 examples
    ex_g3 = set()
    for te in t_ex:
        tn = unicodedata.normalize("NFKC", te)
        for i in range(max(0, len(tn) - 2)):
            ex_g3.add(tn[i:i + 3])
    cn = unicodedata.normalize("NFKC", candidate or "")
    if len(cn) >= 3:
        g3_cov = sum(1 for i in range(len(cn) - 2) if cn[i:i + 3] in ex_g3) / (len(cn) - 2)
    else:
        g3_cov = 0.0

    # 5. Relative rank of candidate target similarity to top-3 source examples vs bottom-3
    order = np.argsort(ps)
    echo_gap = float(np.mean(pt[order[-3:]]) - np.mean(pt[order[:3]]))

    return {
        "fs10_rsa_spearman": safe_spearman(ps, pt),
        "fs10_rsa_pearson": safe_pearson(ps, pt),
        "fs10_rsa_mean_tgt": float(np.mean(pt)),
        "fs10_rsa_echo_gap": echo_gap,
        "fs10_ncd_spearman": safe_spearman(ncd_s, ncd_t),
        "fs10_ncd_pearson": safe_pearson(ncd_s, ncd_t),
        "fs10_ncd_mean_tgt": float(np.mean(ncd_t)),
        "fs10_neg_len_z": -float(len_z),
        "fs10_neg_comp_z": -float(comp_z),
        "fs10_g3_cov": float(g3_cov),
    }


def train_zero_shot_universal_model(exclude_langs: set[str]):
    """Train Pure Universal 6-class LGB strictly on the OTHER 34 languages of gold-corruption-v3."""
    d = np.load(V3_CACHE, allow_pickle=True)
    keys, X, y, bt, langs = list(d["keys"]), d["X"], d["y"], d["bt"], d["langs"]
    pure_cols = [i for i, k in enumerate(keys) if not (k.startswith("lookup_") or k.startswith("z_lookup_"))]
    pure_keys = [keys[i] for i in pure_cols]
    tr = np.array([l not in exclude_langs for l in langs])
    X_tr = np.nan_to_num(X[tr][:, pure_cols], nan=0.0, posinf=15.0, neginf=-15.0)
    y_mc = np.array([BREAK_TO_ID[k] for k in bt[tr]], dtype=np.int32)
    w = np.ones(len(y_mc))
    for k in BREAK_ORDER:
        c = int(np.sum(bt[tr] == k))
        if c > 0:
            w[bt[tr] == k] = (0.5 / c) if k == "human" else (0.1 / c)
    w *= len(y_mc) / np.sum(w)
    clf = lgb.LGBMClassifier(
        objective="multiclass", num_class=6, n_estimators=300, learning_rate=0.03,
        num_leaves=23, min_child_samples=40, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=8,
    )
    clf.fit(X_tr, y_mc, sample_weight=w)
    return clf, pure_keys


def main():
    langs_meta = json.loads((TRACES_DIR / "data" / "languages.json").read_text())
    verses = json.loads((TRACES_DIR / "data" / "verses.json").read_text())["verses"]
    eval_indices = {v["index"] for v in verses}
    src_file = CORPUS_DIR / Path(langs_meta["source"]["file"]).name
    vref = CORPUS_DIR / "vref.txt"

    target_codes = {l["code"] for l in langs_meta["languages"]}
    print(f"Training STRICTLY ZERO-SHOT universal anomaly model on 34 OTHER languages (excluding {sorted(target_codes)})...")
    clf, pure_keys = train_zero_shot_universal_model(target_codes)

    for l in langs_meta["languages"]:
        code = l["code"]
        tgt_file = CORPUS_DIR / Path(l["target_file"]).name
        pair = CorpusPair.load(str(src_file), str(tgt_file), vref)
        corpus_rows = [
            {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
            for idx in pair.valid_indices
            if idx not in eval_indices
        ]
        pack = LanguageModelPack(corpus_rows, fit_cal=True)

        rows = [json.loads(line) for line in (TRACES_DIR / "data" / "traces" / f"{code}.jsonl").read_text().splitlines() if line.strip()]
        gold_scores = []
        draft_scores = []
        draft_chrfs = []
        fs10_rows = []
        gold_fs10_rows = []
        corpus_feats_drafts = []
        corpus_feats_golds = []

        for r in rows:
            src = r["source"]
            gld = r["gold"]
            # Score human gold
            gf = pack.extract(src, gld)
            gx = np.array([[gf[k] for k in pure_keys]], dtype=np.float32)
            gx = np.nan_to_num(gx, nan=0.0, posinf=15.0, neginf=-15.0)
            g_anom = float(1.0 - clf.predict_proba(gx)[0, 0])
            gold_scores.append(g_anom)
            corpus_feats_golds.append(gf)

            # Use the keep=1.00 examples to also profile human gold in 10-shot mode
            ex_100 = [g for g in r["generations"] if g["keep_fraction"] == 1.0][0]["examples"]
            gold_fs10_rows.append(fewshot_10_profile(src, gld, ex_100))

            for g in r["generations"]:
                hyp = g.get("output") or ""
                c_score = chrf_sentence(hyp, gld)
                df = pack.extract(src, hyp)
                dx = np.array([[df[k] for k in pure_keys]], dtype=np.float32)
                dx = np.nan_to_num(dx, nan=0.0, posinf=15.0, neginf=-15.0)
                d_anom = float(1.0 - clf.predict_proba(dx)[0, 0])
                draft_scores.append(d_anom)
                draft_chrfs.append(c_score)
                corpus_feats_drafts.append(df)
                fs10_rows.append(fewshot_10_profile(src, hyp, g["examples"]))

        draft_chrfs = np.array(draft_chrfs)
        draft_scores = np.array(draft_scores)
        gold_scores = np.array(gold_scores)

        # 1. Can zero-shot universal detector tell real LLM drafts apart from human gold?
        auroc_vs_gold = roc_auc_score(
            np.concatenate([np.zeros(len(gold_scores)), np.ones(len(draft_scores))]),
            np.concatenate([gold_scores, draft_scores]),
        )
        # 2. Within real LLM drafts ONLY: does anomaly score predict true chrF++ (reference-free QE!!)?
        r_uni_sp = spearmanr(-draft_scores, draft_chrfs).statistic
        r_uni_pe = pearsonr(-draft_scores, draft_chrfs).statistic

        print(f"\n================ {code.upper()} ({l['name']}) — 40 gold verses, {len(draft_chrfs)} real LLM drafts ================")
        print(f"  Mean draft chrF++: {np.mean(draft_chrfs):.1f} (min={np.min(draft_chrfs):.1f}, max={np.max(draft_chrfs):.1f})")
        print(f"  [CORPUS-BACKED ZERO-SHOT DETECTOR] Draft-vs-Gold AUROC = {auroc_vs_gold:.4f} | "
              f"Ref-free QE corr with chrF++: Spearman={r_uni_sp:+.4f}, Pearson={r_uni_pe:+.4f}")

        # Individual corpus-backed signals vs chrF++
        for feat_name, sign in [
            ("align_sym_idf_sum", +1),
            ("rsa_fwd_echo_gap", +1),
            ("rsa_rev_echo_gap", +1),
            ("ncd_echo_gap", +1),
            ("lm_c_bpc", -1),
            ("lm_w_bi_mean", -1),
            ("z_comp_ratio", -1),
        ]:
            vals = np.array([f[feat_name] for f in corpus_feats_drafts]) * sign
            sp = spearmanr(vals, draft_chrfs).statistic
            gvals = np.array([f[feat_name] for f in corpus_feats_golds]) * sign
            auc_g = roc_auc_score(
                np.concatenate([np.zeros(len(gvals)), np.ones(len(vals))]),
                np.concatenate([-gvals, -vals]),
            )
            print(f"    corpus signal {feat_name:22s}: QE Spearman={sp:+.4f} | Draft-vs-Gold AUROC={auc_g:.4f}")

        # Pure 10-shot signals (ONLY 10 examples, ZERO corpus!)
        print("  [PURE 10-SHOT RELATIONAL PROFILING — ZERO CORPUS, ZERO TRAINING!]")
        for k in ["fs10_rsa_pearson", "fs10_rsa_spearman", "fs10_rsa_mean_tgt", "fs10_ncd_mean_tgt", "fs10_ncd_pearson", "fs10_g3_cov", "fs10_neg_comp_z", "fs10_neg_len_z"]:
            vals = np.array([r[k] for r in fs10_rows])
            gvals = np.array([r[k] for r in gold_fs10_rows])
            sp = spearmanr(vals, draft_chrfs).statistic
            pe = pearsonr(vals, draft_chrfs).statistic
            auc_g = roc_auc_score(
                np.concatenate([np.zeros(len(gvals)), np.ones(len(vals))]),
                np.concatenate([-gvals, -vals]),
            )
            print(f"    10-shot {k:20s}: QE Spearman={sp:+.4f} (Pearson={pe:+.4f}) | Draft-vs-Gold AUROC={auc_g:.4f}")

        # Simple unweighted sum of standardized 10-shot relational signals
        combo_keys = ["fs10_rsa_pearson", "fs10_rsa_mean_tgt", "fs10_ncd_mean_tgt", "fs10_g3_cov", "fs10_neg_comp_z"]
        mat = np.column_stack([[r[k] for r in fs10_rows] for k in combo_keys])
        mat_z = (mat - np.mean(mat, axis=0)) / (np.std(mat, axis=0) + 1e-6)
        combo = np.mean(mat_z, axis=1)
        print(f"    10-shot COMBINED (5 signals): QE Spearman={spearmanr(combo, draft_chrfs).statistic:+.4f} "
              f"(Pearson={pearsonr(combo, draft_chrfs).statistic:+.4f})")


if __name__ == "__main__":
    main()
