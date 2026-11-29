"""Comprehensive head-to-head benchmark on 7 REAL private projects (8,382 user-validated AI cells).

Evaluates:
  1. All 5 pretrained external baselines (COMET-QE, LaBSE, BGE-M3, Glot500, NLLB-200)
  2. Pure 10-shot Zero-Corpus Zero-ML relational profiling (`fs10_v2`)
  3. Zero-ML 7-signal Internal-Consistency Z-Fusion (0 supervised training!)
  4. From-scratch per-project `CorpusMLM` + `CorpusCLIP` (0 pretrained weights!)
  5. Zero-Shot eBible-37 `V2 CPU Champion` (LGB+LR, 0 in-domain training!)
  6. Zero-Shot eBible-37 Multi-Task `RelationalGeometryTransformer` (`RGT`, 0 in-domain training!)
  7. Zero-Shot eBible-37 4-Family QE Ensemble (`RGT+LGB+CB+Ridge`) & Anomaly Ensemble (0 in-domain training!)
  8. Zero-Shot Hybrid (`50/50 Zero-ML + eBible-37 QE Ensemble`)
  9. BONUS: Leave-One-Project-Out (LOPO) In-Domain Real-User Calibration (strictly zero-shot on held-out language/project!)

Four real-user metrics per project + macro averages:
  - Edit AUROC:          was_edited vs accepted_verbatim (on ai_draft ONLY!)
  - Heavy-Edit AUROC:    post_chrf < 80 vs accepted_verbatim (substantial rewrites vs accepted!)
  - Post-Edit QE Sp/Pe:  Spearman & Pearson of quality score with chrF++(ai_draft, human_final)
                         (both ALL eval cells AND edited-only subset!)
  - Human>AI Pref Acc:   % of edited cells where scorer prefers human_final over ai_draft
                         (all edited cells AND heavy edits chrF++ < 80!)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import torch
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "models"))

from harness import log_experiment
from rgt_model import FeaturePreprocessor, RelationalGeometryTransformer, augment_rel_tensors, predict_single_rgt

AQ_DIR = Path("experiments_anomaly/real_user_postedit")
BALANCED_TAGS = ("proj_d1", "proj_n1", "proj_n2", "proj_d2", "proj_d3", "proj_d4")
ALL_TAGS = ("proj_d1", "proj_n1", "proj_n2", "proj_d2", "proj_d3", "proj_d4", "proj_n3")
SUBTITLE_TAGS = ("proj_d1", "proj_d2", "proj_d3", "proj_d4")
BIBLE_TAGS = ("proj_n1", "proj_n2", "proj_n3")


def safe_auc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    if len(np.unique(y_true)) < 2 or np.std(scores) < 1e-12:
        return None
    return float(roc_auc_score(y_true, scores))


def safe_sp(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = spearmanr(a, b).statistic
    return 0.0 if (v is None or not np.isfinite(v)) else float(v)


def safe_pe(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = pearsonr(a, b).statistic
    return 0.0 if (v is None or not np.isfinite(v)) else float(v)


def evaluate_scorer(
    name: str,
    q_ai: np.ndarray,
    q_hum: np.ndarray,
    was_edited: np.ndarray,
    post_chrf: np.ndarray,
    tags: np.ndarray,
) -> dict:
    """q_ai and q_hum are QUALITY scores (higher = better / less anomalous)."""
    per_proj = {}
    for tag in ALL_TAGS:
        m = tags == tag
        qa = q_ai[m]
        qh = q_hum[m]
        ed = was_edited[m]
        ch = post_chrf[m]

        # 1. Edit AUROC (lower quality = edited)
        edit_auc = safe_auc(ed, -qa)
        # 2. Heavy-Edit AUROC (ch < 80 vs accepted)
        mh = (ed == 0) | ((ed == 1) & (ch < 80.0))
        heavy_auc = safe_auc((ed[mh] == 1).astype(int), -qa[mh])
        # 3. Post-Edit QE correlation (all cells & edited-only)
        sp_all = safe_sp(qa, ch)
        pe_all = safe_pe(qa, ch)
        med = ed == 1
        sp_ed = safe_sp(qa[med], ch[med])
        pe_ed = safe_pe(qa[med], ch[med])
        # 4. Human > AI pairwise preference accuracy (on edited cells & heavy edits)
        diff = qh[med] - qa[med]
        # Ties count as 0.5
        pref_all = float(np.mean((diff > 1e-12).astype(float) + 0.5 * (np.abs(diff) <= 1e-12).astype(float)))
        m_he = (ed == 1) & (ch < 80.0)
        diff_he = qh[m_he] - qa[m_he]
        pref_heavy = float(np.mean((diff_he > 1e-12).astype(float) + 0.5 * (np.abs(diff_he) <= 1e-12).astype(float)))

        per_proj[tag] = {
            "edit_auc": edit_auc,
            "heavy_auc": heavy_auc,
            "sp_all": sp_all,
            "pe_all": pe_all,
            "sp_ed": sp_ed,
            "pe_ed": pe_ed,
            "pref_all": pref_all,
            "pref_heavy": pref_heavy,
        }

    def macro(tag_list, field):
        vals = [per_proj[t][field] for t in tag_list if per_proj[t][field] is not None]
        return float(np.mean(vals)) if vals else 0.0

    summary = {
        "name": name,
        "bal6": {
            "edit_auc": macro(BALANCED_TAGS, "edit_auc"),
            "heavy_auc": macro(BALANCED_TAGS, "heavy_auc"),
            "sp_all": macro(BALANCED_TAGS, "sp_all"),
            "pe_all": macro(BALANCED_TAGS, "pe_all"),
            "sp_ed": macro(BALANCED_TAGS, "sp_ed"),
            "pref_all": macro(BALANCED_TAGS, "pref_all"),
            "pref_heavy": macro(BALANCED_TAGS, "pref_heavy"),
        },
        "all7": {
            "sp_ed": macro(ALL_TAGS, "sp_ed"),
            "pref_all": macro(ALL_TAGS, "pref_all"),
            "pref_heavy": macro(ALL_TAGS, "pref_heavy"),
        },
        "subtitles4": {
            "edit_auc": macro(SUBTITLE_TAGS, "edit_auc"),
            "heavy_auc": macro(SUBTITLE_TAGS, "heavy_auc"),
            "sp_all": macro(SUBTITLE_TAGS, "sp_all"),
            "sp_ed": macro(SUBTITLE_TAGS, "sp_ed"),
            "pref_heavy": macro(SUBTITLE_TAGS, "pref_heavy"),
        },
        "bible3": {
            "edit_auc": macro(("proj_n1", "proj_n2"), "edit_auc"),
            "heavy_auc": macro(("proj_n1", "proj_n2"), "heavy_auc"),
            "sp_ed": macro(BIBLE_TAGS, "sp_ed"),
            "pref_heavy": macro(BIBLE_TAGS, "pref_heavy"),
        },
        "per_proj": per_proj,
    }
    return summary


def run_ebible37_rgt_and_ensemble(X_483: np.ndarray, rel: np.ndarray):
    ck = torch.load("experiments_anomaly/models/rgt_v3_full.pt", map_location="cpu", weights_only=False)
    ens = joblib.load("experiments_anomaly/models/ensemble_v3_artifacts.joblib")

    # 1. RGT 3-seed bag
    n = len(X_483)
    rgt_mc = np.zeros((n, 6), dtype=np.float64)
    rgt_bin = np.zeros(n, dtype=np.float64)
    rgt_qe = np.zeros(n, dtype=np.float64)
    rel_aug = augment_rel_tensors(rel)
    for m_sd, p_sd in ck["models"]:
        prep = FeaturePreprocessor.from_state_dict(p_sd)
        model = RelationalGeometryTransformer(feat_dim=X_483.shape[1], mode="full")
        model.load_state_dict(m_sd, strict=True)
        pmc, pbin, pqe = predict_single_rgt(model, prep, rel_aug, X_483, device="cuda")
        rgt_mc += pmc
        rgt_bin += pbin
        rgt_qe += pqe
    ns = float(len(ck["models"]))
    rgt_mc /= ns
    rgt_bin /= ns
    rgt_qe /= ns
    rgt_anom = 0.5 * (1.0 - rgt_mc[:, 0]) + 0.5 * rgt_bin

    # 2. LightGBM + CatBoost + Ridge QE ensemble (from ens["qe_models"])
    X_clean = np.nan_to_num(X_483, nan=0.0, posinf=15.0, neginf=-15.0)
    qm = ens["qe_models"]
    lgb_qe = np.mean([0.5 * (m1.predict(X_clean) + m2.predict(X_clean)) for m1, m2 in qm["lgb_qe_models"]], axis=0)
    cb_qe = np.mean([m.predict(X_clean) for m in qm["cb_qe_models"]], axis=0)
    r_prep = FeaturePreprocessor.from_state_dict(qm["ridge_qe_model"]["prep"])
    ridge_qe = qm["ridge_qe_model"]["ridge"].predict(r_prep.transform(X_clean))
    bw = np.asarray(qm["blend_weights_oof"], dtype=np.float64)
    fam_map = {"rgt": rgt_qe, "lgb": lgb_qe, "cb": cb_qe, "ridge": ridge_qe}
    ens_qe = sum(w * fam_map[f] for w, f in zip(bw, qm["fams"]))

    # 3. 4-Family V3 Anomaly ensemble
    lgb_mc = np.mean([m_mc.predict_proba(X_clean) for m_mc, _ in ens["lgb_models"]], axis=0)
    lgb_bin = np.mean([m_b.predict_proba(X_clean)[:, 1] for _, m_b in ens["lgb_models"]], axis=0)
    cb_mc = np.mean([m_mc.predict_proba(X_clean) for m_mc, _ in ens["cb_models"]], axis=0)
    cb_bin = np.mean([m_b.predict_proba(X_clean)[:, 1] for _, m_b in ens["cb_models"]], axis=0)
    lm = ens["linmlp_models"]
    lm_prep = FeaturePreprocessor.from_state_dict(lm["prep"]) if isinstance(lm["prep"], dict) else lm["prep"]
    Xs = lm_prep.transform(X_clean)
    lr_mc = lm["lr_mc"].predict_proba(Xs)
    lr_bin = lm["lr_bin"].predict_proba(Xs)[:, 1]

    mc_avg = 0.25 * (rgt_mc + lgb_mc + cb_mc + lr_mc)
    bin_avg = 0.25 * (rgt_bin + lgb_bin + cb_bin + lr_bin)
    ens_anom = 0.5 * (1.0 - mc_avg[:, 0]) + 0.5 * bin_avg

    return {
        "rgt_qe": rgt_qe,
        "rgt_neg_anom": -rgt_anom,
        "ens_qe": ens_qe,
        "ens_neg_anom": -ens_anom,
        "lgb_qe": lgb_qe,
    }


def main():
    v2 = np.load(AQ_DIR / "postedit_v2_features.npz", allow_pickle=True)
    nc = np.load(AQ_DIR / "postedit_neural_corpus.npz", allow_pickle=True)
    bl = np.load(AQ_DIR / "postedit_baselines.npz", allow_pickle=True)

    assert np.array_equal(v2["tags"], nc["tags"]), "Tag alignment mismatch v2 vs nc!"
    assert np.array_equal(v2["tags"], bl["tags"]), "Tag alignment mismatch v2 vs bl!"

    tags = v2["tags"]
    was_edited = v2["was_edited"]
    post_chrf = v2["post_chrf"]
    v2_keys = list(v2["keys"])
    nc_keys = list(nc["keys"])
    fs10_keys = list(v2["fs10_keys"])

    # Align exact 483 pure feature order expected by eBible-37 RGT & Ensemble!
    ck = torch.load("experiments_anomaly/models/rgt_v3_full.pt", map_location="cpu", weights_only=False)
    pure_keys = list(ck["pure_keys"])
    v2_idx = {k: i for i, k in enumerate(v2_keys)}
    nc_idx = {k: i for i, k in enumerate(nc_keys)}

    def build_483(X_v2, X_nc):
        cols = []
        for k in pure_keys:
            if k in v2_idx:
                cols.append(X_v2[:, v2_idx[k]])
            elif k in nc_idx:
                cols.append(X_nc[:, nc_idx[k]])
            else:
                raise KeyError(f"Missing key {k}")
        return np.column_stack(cols).astype(np.float32)

    X483_ai = build_483(v2["X_ai"], nc["X_ai"])
    X483_hum = build_483(v2["X_hum"], nc["X_hum"])
    R_ai = v2["R_ai"]
    R_hum = v2["R_hum"]

    # Helper to pull a single feature from X483
    k483 = {k: i for i, k in enumerate(pure_keys)}
    def col(X, name):
        return X[:, k483[name]].astype(np.float64)

    # Zero-ML 7-signal internal-consistency Z-fusion (exact same 7 signals as Track 3!)
    def zero_ml_7(X):
        parts = [
            +col(X, "z_clip_rsa_sym_pearson"),
            +col(X, "z_clip_cos"),
            +col(X, "z_rsa_fwd_echo_gap"),
            +col(X, "z_rsa_rev_echo_gap"),
            +col(X, "z_align_sym_idf_sum"),
            +col(X, "z_ncd_echo_gap"),
            -col(X, "z_lm_c_bpc"),
        ]
        return np.mean(np.column_stack([np.clip(p, -8.0, 8.0) for p in parts]), axis=1)

    # Pure Algorithmic Zero-ML (no GPU neural corpus needed)
    def zero_ml_algo5(X):
        parts = [
            +col(X, "z_rsa_fwd_echo_gap"),
            +col(X, "z_rsa_rev_echo_gap"),
            +col(X, "z_align_sym_idf_sum"),
            +col(X, "z_ncd_echo_gap"),
            -col(X, "z_lm_c_bpc"),
        ]
        return np.mean(np.column_stack([np.clip(p, -8.0, 8.0) for p in parts]), axis=1)

    # Pure 10-shot Zero-Corpus Zero-ML
    fs_idx = {k: i for i, k in enumerate(fs10_keys)}
    fs10_ai = v2["F_ai"][:, fs_idx["fs10_param_free_score"]].astype(np.float64)
    fs10_hum = v2["F_hum"][:, fs_idx["fs10_param_free_score"]].astype(np.float64)

    # From-scratch CorpusCLIP & CorpusMLM standalone
    clip_rsa_ai = col(X483_ai, "z_clip_rsa_sym_pearson")
    clip_rsa_hum = col(X483_hum, "z_clip_rsa_sym_pearson")
    clip_cos_ai = col(X483_ai, "z_clip_cos")
    clip_cos_hum = col(X483_hum, "z_clip_cos")
    mlm_pll_ai = col(X483_ai, "z_nlm_pll_mean")
    mlm_pll_hum = col(X483_hum, "z_nlm_pll_mean")

    # Zero-shot eBible-37 V2 CPU Champion
    v2_champ = joblib.load("experiments_anomaly/models/v2_cpu_champion_all37.joblib")
    ck_v2 = v2_champ["keys"]
    Xv2_ai = np.nan_to_num(np.column_stack([v2["X_ai"][:, v2_idx[k]] for k in ck_v2]), nan=0.0, posinf=15.0, neginf=-15.0)
    Xv2_hum = np.nan_to_num(np.column_stack([v2["X_hum"][:, v2_idx[k]] for k in ck_v2]), nan=0.0, posinf=15.0, neginf=-15.0)
    v2c_ai = -(v2_champ["w_lgb"] * (1.0 - v2_champ["clf_lgb"].predict_proba(Xv2_ai)[:, 0])
               + v2_champ["w_lr"] * (1.0 - v2_champ["clf_lr"].predict_proba(Xv2_ai)[:, 0]))
    v2c_hum = -(v2_champ["w_lgb"] * (1.0 - v2_champ["clf_lgb"].predict_proba(Xv2_hum)[:, 0])
                + v2_champ["w_lr"] * (1.0 - v2_champ["clf_lr"].predict_proba(Xv2_hum)[:, 0]))

    # Zero-shot eBible-37 RGT + 4-Family Ensemble
    print("Scoring eBible-37 Multi-Task RGT + 4-Family Ensemble zero-shot on 8,382 real internal cells...", flush=True)
    eb_ai = run_ebible37_rgt_and_ensemble(X483_ai, R_ai)
    eb_hum = run_ebible37_rgt_and_ensemble(X483_hum, R_hum)

    z7_ai, z7_hum = zero_ml_7(X483_ai), zero_ml_7(X483_hum)
    za5_ai, za5_hum = zero_ml_algo5(X483_ai), zero_ml_algo5(X483_hum)

    # Zero-shot Hybrid: 50/50 per-project standardized Zero-ML 7-signal + eBible-37 4-Family QE
    def std_per_proj(a, b):
        oa, ob = np.zeros_like(a, dtype=np.float64), np.zeros_like(b, dtype=np.float64)
        for t in ALL_TAGS:
            m = tags == t
            mu, sd = float(np.mean(a[m])), float(np.std(a[m])) + 1e-6
            oa[m] = (a[m] - mu) / sd
            ob[m] = (b[m] - mu) / sd
        return oa, ob

    z7_a_s, z7_h_s = std_per_proj(z7_ai, z7_hum)
    eq_a_s, eq_h_s = std_per_proj(eb_ai["ens_qe"], eb_hum["ens_qe"])
    ea_a_s, ea_h_s = std_per_proj(eb_ai["ens_neg_anom"], eb_hum["ens_neg_anom"])
    hyb_qe_ai = 0.5 * z7_a_s + 0.5 * eq_a_s
    hyb_qe_hum = 0.5 * z7_h_s + 0.5 * eq_h_s
    hyb_all_ai = 0.4 * z7_a_s + 0.3 * eq_a_s + 0.3 * ea_a_s
    hyb_all_hum = 0.4 * z7_h_s + 0.3 * eq_h_s + 0.3 * ea_h_s

    # BONUS: Strict Leave-One-Project-Out (LOPO) Real-User Calibration (zero-shot on held-out project/language!)
    lopo_ai = np.zeros(len(tags), dtype=np.float64)
    lopo_hum = np.zeros(len(tags), dtype=np.float64)
    X_ai_c = np.nan_to_num(X483_ai, nan=0.0, posinf=15.0, neginf=-15.0)
    X_hum_c = np.nan_to_num(X483_hum, nan=0.0, posinf=15.0, neginf=-15.0)
    for hold_tag in ALL_TAGS:
        va = tags == hold_tag
        # Train ONLY on the other balanced projects (with both accepted & edited examples!)
        tr = (~va) & np.isin(tags, BALANCED_TAGS)
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500, class_weight="balanced"))
        clf_lr.fit(X_ai_c[tr], was_edited[tr])
        clf_lgb = lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=40,
            subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=15.0,
            class_weight="balanced", random_state=42, verbose=-1, n_jobs=8,
        )
        clf_lgb.fit(X_ai_c[tr], was_edited[tr])
        p_ai = 0.5 * clf_lr.predict_proba(X_ai_c[va])[:, 1] + 0.5 * clf_lgb.predict_proba(X_ai_c[va])[:, 1]
        p_hum = 0.5 * clf_lr.predict_proba(X_hum_c[va])[:, 1] + 0.5 * clf_lgb.predict_proba(X_hum_c[va])[:, 1]
        lopo_ai[va] = -p_ai
        lopo_hum[va] = -p_hum

    candidates = [
        # External Pretrained Baselines
        ("EXT: COMET-QE (wmt20)", bl["comet_ai"], bl["comet_hum"]),
        ("EXT: LaBSE (cos)", bl["labse_ai"], bl["labse_hum"]),
        ("EXT: BGE-M3 (cos)", bl["bgem3_ai"], bl["bgem3_hum"]),
        ("EXT: Glot500-base (cos)", bl["glot500_ai"], bl["glot500_hum"]),
        ("EXT: NLLB-200-600M (cos)", bl["nllb_ai"], bl["nllb_hum"]),
        # Pure Universal Zero-ML & From-Scratch
        ("OURS (0-ML, 10-shot): fs10_v2", fs10_ai, fs10_hum),
        ("OURS (0-ML, Algo-5): Internal-Consist", za5_ai, za5_hum),
        ("OURS (0-ML, Neural): CorpusCLIP cos", clip_cos_ai, clip_cos_hum),
        ("OURS (0-ML, Neural): CorpusCLIP RSA", clip_rsa_ai, clip_rsa_hum),
        ("OURS (0-ML, Neural): CorpusMLM PLL", mlm_pll_ai, mlm_pll_hum),
        ("OURS (0-ML, 7-Sig): Internal Z-Fusion", z7_ai, z7_hum),
        # Zero-Shot eBible-37 Trained (ZERO internal Training!)
        ("OURS (ZS-eBible37): V2 CPU Champion", v2c_ai, v2c_hum),
        ("OURS (ZS-eBible37): RGT QE Head", eb_ai["rgt_qe"], eb_hum["rgt_qe"]),
        ("OURS (ZS-eBible37): RGT Anomaly", eb_ai["rgt_neg_anom"], eb_hum["rgt_neg_anom"]),
        ("OURS (ZS-eBible37): 4-Fam QE Ens", eb_ai["ens_qe"], eb_hum["ens_qe"]),
        ("OURS (ZS-eBible37): 4-Fam Anom Ens", eb_ai["ens_neg_anom"], eb_hum["ens_neg_anom"]),
        ("OURS (ZS-Hybrid): 0-ML + eBible QE", hyb_qe_ai, hyb_qe_hum),
        ("OURS (ZS-Hybrid): 0-ML + QE + Anom", hyb_all_ai, hyb_all_hum),
        # Leave-One-Project-Out Real-User Calibrated (still strictly unseen language!)
        ("OURS (LOPO Real-User Calibrated)", lopo_ai, lopo_hum),
    ]

    summaries = [evaluate_scorer(nm, qa, qh, was_edited, post_chrf, tags) for nm, qa, qh in candidates]

    print("\n" + "=" * 124)
    print("PRIVATE HUMAN POST-EDITING BENCHMARK — 6 BALANCED PROJECTS (proj_d1..d4, proj_n1..n2; n=7,230) + proj_n3 (n=1,152)")
    print("=" * 124)
    print(f"{'Method':40s} | {'EditAUC':>7s} | {'HvyAUC':>7s} | {'Sp(all)':>7s} | {'Pe(all)':>7s} | {'Sp(ed)':>7s} | {'H>AI':>6s} | {'H>AI(h)':>7s}")
    print("-" * 124)
    for s in summaries:
        b = s["bal6"]
        print(
            f"{s['name']:40s} | {b['edit_auc']:7.4f} | {b['heavy_auc']:7.4f} | "
            f"{b['sp_all']:+7.4f} | {b['pe_all']:+7.4f} | {b['sp_ed']:+7.4f} | "
            f"{b['pref_all']:6.3f} | {b['pref_heavy']:7.3f}"
        )

    print("\n" + "=" * 116)
    print("DOMAIN BREAKDOWN: DIALOGUE/SUBTITLES (proj_d1..d4) vs NARRATIVE/SCRIPTURE (proj_n1..n3)")
    print("=" * 116)
    key_names = {
        "EXT: COMET-QE (wmt20)", "EXT: LaBSE (cos)", "EXT: BGE-M3 (cos)", "EXT: NLLB-200-600M (cos)",
        "OURS (0-ML, 10-shot): fs10_v2", "OURS (0-ML, 7-Sig): Internal Z-Fusion",
        "OURS (ZS-eBible37): 4-Fam QE Ens", "OURS (ZS-eBible37): 4-Fam Anom Ens",
        "OURS (ZS-Hybrid): 0-ML + QE + Anom", "OURS (LOPO Real-User Calibrated)",
    }
    for s in summaries:
        if s["name"] not in key_names:
            continue
        sub = s["subtitles4"]
        bib = s["bible3"]
        print(
            f"{s['name']:40s} | SUBTITLES: Edit={sub['edit_auc']:.3f} Hvy={sub['heavy_auc']:.3f} Sp={sub['sp_all']:+.3f} H>AI(h)={sub['pref_heavy']:.3f} | "
            f"BIBLE: Edit={bib['edit_auc']:.3f} Hvy={bib['heavy_auc']:.3f} Sp(ed)={bib['sp_ed']:+.3f} H>AI(h)={bib['pref_heavy']:.3f}"
        )

    print("\n" + "=" * 124)
    print("PER-PROJECT BREAKDOWN (Heavy-Edit AUROC / QE Spearman(all) / Human>AI Heavy Pref)")
    print("=" * 124)
    show_methods = [
        "EXT: COMET-QE (wmt20)", "EXT: LaBSE (cos)", "EXT: NLLB-200-600M (cos)",
        "OURS (0-ML, 7-Sig): Internal Z-Fusion", "OURS (ZS-Hybrid): 0-ML + QE + Anom",
        "OURS (LOPO Real-User Calibrated)",
    ]
    for s in summaries:
        if s["name"] not in show_methods:
            continue
        parts = []
        for t in ALL_TAGS:
            p = s["per_proj"][t]
            ha = f"{p['heavy_auc']:.2f}" if p["heavy_auc"] is not None else "n/a "
            parts.append(f"{t[:3]}:{ha}/{p['sp_all']:+.2f}/{p['pref_heavy']:.2f}")
        print(f"{s['name']:38s} | " + " ".join(parts))

    out_json = AQ_DIR / "real_user_postedit_summary.json"
    out_json.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    log_experiment({
        "track": "track5_real_user_postedit_user",
        "name": "private_postedit_7projects_8382cells",
        "n_eval_cells": int(len(tags)),
        "n_projects": len(ALL_TAGS),
        "bal6_summary": {s["name"]: s["bal6"] for s in summaries},
    })
    print(f"\nSaved full summary -> {out_json} & appended to ledger.jsonl")


if __name__ == "__main__":
    main()
