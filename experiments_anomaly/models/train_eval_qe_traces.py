"""Track 3 Stage 2: Universal Reference-Free QE on QE-SYNTH-37 & Zero-Shot low-resource-traces-v1.

Strictly leak-free:
  - QE-SYNTH-37 uses the EXACT SAME 5 language folds as V3-37 Stage 1!
  - Nested 3-fold inner GroupKFold inside each outer fold learns optimal 4-family QE blend weights.
  - low-resource-traces-v1 (aii, sus, gun) STRICTLY excludes aii, sus, gun from ALL training
    (both V3-34 and QE-SYNTH-34)!
  - Parameter-free Zero-ML QE and 10-Shot Zero-Corpus QE use ZERO training labels and ZERO tuning on traces.
  - Packages unified oof_predictions.npz, rgt_v3_34_no_traces.pt, updates ensemble_v3_artifacts.joblib,
    and logs all verified results to experiments_anomaly/ledger.jsonl.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import torch
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold

ROOT_EXP = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_EXP))
sys.path.insert(0, str(MODELS_DIR))

from eval_v2 import sample_weights_5050
from harness import (
    BREAK_TO_ID,
    EXP_DIR,
    evaluate_traces_scores,
    load_language_splits,
    log_experiment,
)
from rgt_model import (
    FeaturePreprocessor,
    RGTTrainConfig,
    augment_rel_tensors,
    train_and_predict_rgt_bag,
)
from train_eval_v3_ensemble import (
    apply_meta_stacker,
    compute_family_score,
    fit_meta_stacker,
    fit_predict_catboost,
    fit_predict_lgb,
    fit_predict_linmlp,
    get_canonical_folds,
    load_all_v3_and_qe,
)

TRACES_LANGS = {"aii", "sus", "gun"}


def _clean_tab(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=15.0, neginf=-15.0)


def _softmax_simplex(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def fit_predict_lgb_qe(
    X_tr: np.ndarray, y_tr: np.ndarray, X_evals: list[np.ndarray],
    seeds: tuple[int, ...] = (42, 137), n_est: int = 550, return_models: bool = False,
):
    Xtr = _clean_tab(X_tr)
    Xevs = [_clean_tab(x) for x in X_evals]
    agg = [np.zeros(len(x), dtype=np.float64) for x in Xevs]
    models = [] if return_models else None
    lr = 0.03 if n_est >= 400 else 0.045

    for sd in seeds:
        m_l2 = lgb.LGBMRegressor(
            objective="regression", n_estimators=n_est, learning_rate=lr,
            num_leaves=31, min_child_samples=35, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=10.0,
            random_state=sd, verbose=-1, n_jobs=12,
        )
        m_l2.fit(Xtr, y_tr)

        m_hub = lgb.LGBMRegressor(
            objective="huber", alpha=8.0, n_estimators=n_est, learning_rate=lr,
            num_leaves=31, min_child_samples=35, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.6, reg_alpha=2.0, reg_lambda=10.0,
            random_state=sd + 7, verbose=-1, n_jobs=12,
        )
        m_hub.fit(Xtr, y_tr)

        for k, xe in enumerate(Xevs):
            agg[k] += 0.5 * m_l2.predict(xe) + 0.5 * m_hub.predict(xe)
        if return_models and models is not None:
            models.append((m_l2, m_hub))

    n_s = float(len(seeds))
    return [np.clip(a / n_s, 0.0, 100.0) for a in agg], models


def fit_predict_cb_qe(
    X_tr: np.ndarray, y_tr: np.ndarray, X_evals: list[np.ndarray],
    seeds: tuple[int, ...] = (42, 137), iters: int = 900, return_models: bool = False,
):
    Xtr = _clean_tab(X_tr)
    Xevs = [_clean_tab(x) for x in X_evals]
    agg = [np.zeros(len(x), dtype=np.float64) for x in Xevs]
    models = [] if return_models else None
    lr = 0.045 if iters >= 700 else 0.06

    for sd in seeds:
        cb = CatBoostRegressor(
            loss_function="RMSE", iterations=iters, depth=6,
            learning_rate=lr, l2_leaf_reg=6.0,
            random_seed=sd, task_type="GPU", verbose=0,
        )
        cb.fit(Xtr, y_tr)
        for k, xe in enumerate(Xevs):
            agg[k] += cb.predict(xe)
        if return_models and models is not None:
            models.append(cb)

    n_s = float(len(seeds))
    return [np.clip(a / n_s, 0.0, 100.0) for a in agg], models


def fit_predict_ridge_qe(
    X_tr: np.ndarray, y_tr: np.ndarray, X_evals: list[np.ndarray],
    alpha: float = 400.0, return_models: bool = False,
):
    prep = FeaturePreprocessor(clip_val=10.0)
    Xtr_s = prep.fit_transform(X_tr)
    m = Ridge(alpha=alpha)
    m.fit(Xtr_s, y_tr)
    preds = [np.clip(m.predict(prep.transform(xe)), 0.0, 100.0) for xe in X_evals]
    saved = {"prep": prep.state_dict(), "ridge": m} if return_models else None
    return preds, saved


def fit_qe_blend_weights(fam_preds: list[np.ndarray], y_true: np.ndarray) -> np.ndarray:
    """Learn simplex blend weights strictly on inner OOF optimizing RMSE + correlation."""
    n_f = len(fam_preds)
    P = np.column_stack(fam_preds)
    prior = np.ones(n_f, dtype=np.float64) / n_f

    def obj(z):
        w = _softmax_simplex(z)
        pred = P @ w
        mse = np.mean(((pred - y_true) / 100.0) ** 2)
        p0 = pred - pred.mean()
        t0 = y_true - y_true.mean()
        corr = np.sum(p0 * t0) / (np.sqrt(np.sum(p0 * p0) * np.sum(t0 * t0)) + 1e-8)
        reg = 0.01 * np.sum((w - prior) ** 2)
        return float(mse + 0.15 * (1.0 - corr) + reg)

    res = minimize(obj, np.zeros(n_f), method="BFGS")
    return _softmax_simplex(res.x)


def eval_qe_metrics(pred: np.ndarray, chrf: np.ndarray, langs: np.ndarray) -> dict[str, Any]:
    splits = load_language_splits()

    def _sub(mask: np.ndarray) -> dict[str, float]:
        p, t, ls = pred[mask], chrf[mask], langs[mask]
        pooled_sp = float(spearmanr(p, t).statistic)
        pooled_pe = float(pearsonr(p, t).statistic)
        mae = float(np.mean(np.abs(p - t)))
        sps, pes = [], []
        for l in sorted(set(ls)):
            m = ls == l
            sps.append(float(spearmanr(p[m], t[m]).statistic))
            pes.append(float(pearsonr(p[m], t[m]).statistic))
        return {
            "pooled_spearman": pooled_sp,
            "pooled_pearson": pooled_pe,
            "macro_lang_spearman": float(np.mean(sps)),
            "macro_lang_pearson": float(np.mean(pes)),
            "mae": mae,
        }

    all_m = np.ones(len(chrf), dtype=bool)
    high_m = np.array([l in splits["high_10"] for l in langs])
    sparse_m = np.array([l in splits["sparse_27"] for l in langs])
    return {"all_37": _sub(all_m), "high_10": _sub(high_m), "sparse_27": _sub(sparse_m)}


def build_traces_dicts(
    draft_scores: np.ndarray,
    gold_scores: np.ndarray | None,
    draft_langs: np.ndarray,
    draft_vids: np.ndarray,
    draft_kfs: np.ndarray,
    draft_chrf: np.ndarray,
    gold_langs: np.ndarray,
):
    d_dict: dict[str, list[dict[str, Any]]] = {}
    for i in range(len(draft_scores)):
        l = str(draft_langs[i])
        d_dict.setdefault(l, []).append({
            "verse_id": str(draft_vids[i]),
            "keep_fraction": float(draft_kfs[i]),
            "score": float(draft_scores[i]),
            "chrf": float(draft_chrf[i]),
        })
    g_dict = None
    if gold_scores is not None:
        g_dict = {}
        for i in range(len(gold_scores)):
            g_dict.setdefault(str(gold_langs[i]), []).append(float(gold_scores[i]))
    return d_dict, g_dict


def per_lang_rank_norm(scores_d: np.ndarray, langs_d: np.ndarray, scores_g: np.ndarray, langs_g: np.ndarray):
    """Per-language percentile rank across combined (drafts + golds) for parameter-free rank fusion."""
    out_d = np.zeros_like(scores_d, dtype=np.float64)
    out_g = np.zeros_like(scores_g, dtype=np.float64)
    for l in sorted(set(langs_d)):
        md = langs_d == l
        mg = langs_g == l
        comb = np.concatenate([scores_d[md], scores_g[mg]])
        r = rankdata(comb) / float(len(comb))
        out_d[md] = r[: int(md.sum())]
        out_g[mg] = r[int(md.sum()) :]
    return out_d, out_g


def run_stage2():
    t0 = time.time()
    data = load_all_v3_and_qe()
    s1 = np.load(MODELS_DIR / "v3_oof_stage1.npz", allow_pickle=True)

    X_v3 = data["X_v3_pure"]
    X_qe = data["X_qe_pure"]
    rel_v3 = data["rel_v3"]
    rel_qe = data["rel_qe"]
    y_v3 = data["y_v3"]
    y_mc_v3 = data["y_mc_v3"]
    bt_v3 = data["bt_v3"]
    langs_v3 = data["langs_v3"]
    chrf_qe = data["chrf_qe"]
    langs_qe = data["langs_qe"]
    pure_keys = data["pure_keys"]
    pure_v2_cols = data["pure_v2_cols"]

    N_qe = len(chrf_qe)
    folds = get_canonical_folds(X_v3, y_v3, langs_v3, n_splits=5)

    # ------------------------------------------------------------------
    # PART 3A: QE-SYNTH-37 (Exact Same 5 Language Folds as V3-37!)
    # ------------------------------------------------------------------
    print("=" * 95, flush=True)
    print("PART 3A: QE-SYNTH-37 (5-FOLD GROUPKFOLD BY LANGUAGE — 4-FAMILY UNIVERSAL ENSEMBLE)", flush=True)
    print("=" * 95, flush=True)

    oof_qe_anc = s1["oof_anc_qe"].astype(np.float64)
    oof_qe_rgt = s1["oof_rgt_qe"].astype(np.float64)
    oof_qe_lgb = np.zeros(N_qe, dtype=np.float64)
    oof_qe_cb = np.zeros(N_qe, dtype=np.float64)
    oof_qe_ridge = np.zeros(N_qe, dtype=np.float64)
    oof_qe_ens = np.zeros(N_qe, dtype=np.float64)

    cfg_rgt_in = RGTTrainConfig(epochs=18, swa_epochs=4, mode="full")
    cfg_rgt_out = RGTTrainConfig(epochs=24, swa_epochs=6, mode="full")
    qe_fold_weights = []

    for fi, (tr_v3, va_v3, val_langs) in enumerate(folds):
        tf = time.time()
        q_va = np.flatnonzero(np.isin(langs_qe, list(val_langs)))
        q_tr = np.flatnonzero(~np.isin(langs_qe, list(val_langs)))
        assert len(set(langs_qe[q_tr]).intersection(val_langs)) == 0

        # Nested 3-fold inner GroupKFold inside q_tr for ZERO-LEAKAGE blend weights
        inner_gkf = GroupKFold(n_splits=3)
        in_rgt = np.zeros(len(q_tr), dtype=np.float64)
        in_lgb = np.zeros(len(q_tr), dtype=np.float64)
        in_cb = np.zeros(len(q_tr), dtype=np.float64)
        in_rdg = np.zeros(len(q_tr), dtype=np.float64)

        for iq_tr_rel, iq_va_rel in inner_gkf.split(X_qe[q_tr], chrf_qe[q_tr], groups=langs_qe[q_tr]):
            iq_tr, iq_va = q_tr[iq_tr_rel], q_tr[iq_va_rel]
            in_tr_langs = set(langs_qe[iq_tr])
            assert len(in_tr_langs.intersection(set(langs_qe[iq_va]))) == 0
            iv3_tr = np.flatnonzero(np.isin(langs_v3, list(in_tr_langs)))
            w_iv3 = sample_weights_5050(bt_v3[iv3_tr])

            out_r, _ = train_and_predict_rgt_bag(
                rel_v3[iv3_tr], X_v3[iv3_tr], y_mc_v3[iv3_tr], y_v3[iv3_tr], w_iv3,
                rel_qe[iq_tr], X_qe[iq_tr], chrf_qe[iq_tr], langs_qe[iq_tr],
                eval_sets=[(rel_qe[iq_va], X_qe[iq_va])], cfg=cfg_rgt_in, seeds=(42,),
            )
            in_rgt[iq_va_rel] = out_r[0][2]
            in_lgb[iq_va_rel] = fit_predict_lgb_qe(X_qe[iq_tr], chrf_qe[iq_tr], [X_qe[iq_va]], seeds=(42,), n_est=350)[0][0]
            in_cb[iq_va_rel] = fit_predict_cb_qe(X_qe[iq_tr], chrf_qe[iq_tr], [X_qe[iq_va]], seeds=(42,), iters=600)[0][0]
            in_rdg[iq_va_rel] = fit_predict_ridge_qe(X_qe[iq_tr], chrf_qe[iq_tr], [X_qe[iq_va]])[0][0]

        w_qe = fit_qe_blend_weights([in_rgt, in_lgb, in_cb, in_rdg], chrf_qe[q_tr])
        qe_fold_weights.append(w_qe.tolist())

        # Outer models (RGT already computed on exact same fold in Stage 1!)
        oof_qe_lgb[q_va] = fit_predict_lgb_qe(X_qe[q_tr], chrf_qe[q_tr], [X_qe[q_va]], seeds=(42, 137), n_est=550)[0][0]
        oof_qe_cb[q_va] = fit_predict_cb_qe(X_qe[q_tr], chrf_qe[q_tr], [X_qe[q_va]], seeds=(42, 137), iters=900)[0][0]
        oof_qe_ridge[q_va] = fit_predict_ridge_qe(X_qe[q_tr], chrf_qe[q_tr], [X_qe[q_va]])[0][0]

        oof_qe_ens[q_va] = (
            w_qe[0] * oof_qe_rgt[q_va]
            + w_qe[1] * oof_qe_lgb[q_va]
            + w_qe[2] * oof_qe_cb[q_va]
            + w_qe[3] * oof_qe_ridge[q_va]
        )
        f_sp = spearmanr(oof_qe_ens[q_va], chrf_qe[q_va]).statistic
        f_pe = pearsonr(oof_qe_ens[q_va], chrf_qe[q_va]).statistic
        print(f"QE Fold {fi} ({time.time()-tf:.1f}s) | Ens Sp={f_sp:.4f} Pe={f_pe:.4f} | w={np.round(w_qe,3)}", flush=True)

    qe_cv_results = {}
    for lbl, pred in [
        ("RGT_AnchorOnly (48x8 only)", oof_qe_anc),
        ("RGT_MultiTask (PyTorch, 483+48x8)", oof_qe_rgt),
        ("LightGBM QE (Huber+L2, 483 Pure)", oof_qe_lgb),
        ("CatBoost QE (GPU, 483 Pure)", oof_qe_cb),
        ("Calibrated Ridge QE (483 Pure)", oof_qe_ridge),
        ("4-Family Universal QE Ensemble", oof_qe_ens),
    ]:
        r = eval_qe_metrics(pred, chrf_qe, langs_qe)
        qe_cv_results[lbl] = r
        a, h, s = r["all_37"], r["high_10"], r["sparse_27"]
        print(
            f"  {lbl:36s} | ALL37 Sp={a['pooled_spearman']:.4f} Pe={a['pooled_pearson']:.4f} MAE={a['mae']:.2f} | "
            f"H10 Sp={h['pooled_spearman']:.4f} | SP27 Sp={s['pooled_spearman']:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART 3B: Zero-Shot low-resource-traces-v1 (aii, sus, gun STRICTLY EXCLUDED!)
    # ------------------------------------------------------------------
    print("\n" + "=" * 95, flush=True)
    print("PART 3B: ZERO-SHOT low-resource-traces-v1 (aii, sus, gun STRICTLY EXCLUDED FROM TRAINING!)", flush=True)
    print("=" * 95, flush=True)

    t2 = np.load(EXP_DIR / "traces_v2.npz", allow_pickle=True)
    tn = np.load(EXP_DIR / "neural_corpus" / "traces_neural_corpus.npz", allow_pickle=True)
    assert np.array_equal(t2["draft_langs"], tn["draft_langs"]) and np.array_equal(t2["gold_langs"], tn["gold_langs"])

    X_tr_d = np.concatenate([t2["X_drafts"][:, pure_v2_cols], tn["X_drafts"]], axis=1).astype(np.float32)
    X_tr_g = np.concatenate([t2["X_golds"][:, pure_v2_cols], tn["X_golds"]], axis=1).astype(np.float32)
    rel_tr_d = augment_rel_tensors(t2["rel_drafts"])
    rel_tr_g = augment_rel_tensors(t2["rel_golds"])

    draft_langs = t2["draft_langs"]
    draft_vids = t2["draft_verse_ids"]
    draft_kfs = t2["draft_keep_fracs"]
    draft_chrf = t2["draft_chrf"]
    gold_langs = t2["gold_langs"]
    fs10_keys = [str(k) for k in t2["fs10_keys"]]
    fs10_d = np.nan_to_num(t2["fs10_drafts"].astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)
    fs10_g = np.nan_to_num(t2["fs10_golds"].astype(np.float64), nan=0.0, posinf=10.0, neginf=-10.0)

    traces_results = {}
    traces_preds_save = {}

    def _eval_and_record(name: str, sc_d: np.ndarray, sc_g: np.ndarray | None):
        dd, gd = build_traces_dicts(sc_d, sc_g, draft_langs, draft_vids, draft_kfs, draft_chrf, gold_langs)
        res = evaluate_traces_scores(dd, gd)
        traces_results[name] = res
        m = res["macro"]
        auc_s = f"{m['draft_vs_gold_auroc']:.4f}" if "draft_vs_gold_auroc" in m else "  N/A "
        per_l = " | ".join(
            f"{l}: Sp={res['by_language'][l]['spearman']:+.3f} Bo4={res['by_language'][l]['rerank_gain_over_rand']:+.2f}"
            for l in sorted(res["by_language"])
        )
        print(
            f"  {name:46s} | Sp={m['spearman']:+.4f} Pe={m['pearson']:+.4f} PW={m['pairwise_acc']:.4f} "
            f"Bo4={m['rerank_gain_over_rand']:+.2f} ({m['oracle_headroom_pct']:4.1f}%) AUROC={auc_s} | {per_l}",
            flush=True,
        )
        return res

    # (a) Pure Zero-Training (Parameter-Free) Internal-Consistency QE
    key_to_idx = {k: i for i, k in enumerate(pure_keys)}
    pf_specs = [
        ("z_clip_rsa_sym_pearson", +1.0),
        ("z_clip_cos", +1.0),
        ("z_rsa_fwd_echo_gap", +1.0),
        ("z_rsa_rev_echo_gap", +1.0),
        ("z_align_sym_idf_sum", +1.0),
        ("z_ncd_echo_gap", +1.0),
        ("z_lm_c_bpc", -1.0),
    ]
    # Single-signal reference
    i_crs = key_to_idx["z_clip_rsa_sym_pearson"]
    _eval_and_record("PF(0-ML): z_clip_rsa_sym (ref)", X_tr_d[:, i_crs], X_tr_g[:, i_crs])

    # Equal-weight clipped z-score fusion of the 7 corpus-calibrated signals (works even on 1 verse!)
    pf_z_d = np.mean([np.clip(sgn * X_tr_d[:, key_to_idx[k]], -4.0, 4.0) for k, sgn in pf_specs], axis=0)
    pf_z_g = np.mean([np.clip(sgn * X_tr_g[:, key_to_idx[k]], -4.0, 4.0) for k, sgn in pf_specs], axis=0)
    _eval_and_record("PF(0-ML): 7-Signal Internal-Consist Z-Fusion", pf_z_d, pf_z_g)
    traces_preds_save["pf_z7_d"] = pf_z_d
    traces_preds_save["pf_z7_g"] = pf_z_g

    # Equal-weight per-language rank fusion of the 7 signals (still 0 labels, 0 parameters!)
    pf_r_d_list, pf_r_g_list = [], []
    for k, sgn in pf_specs:
        rd, rg = per_lang_rank_norm(sgn * X_tr_d[:, key_to_idx[k]], draft_langs, sgn * X_tr_g[:, key_to_idx[k]], gold_langs)
        pf_r_d_list.append(rd)
        pf_r_g_list.append(rg)
    pf_rank_d = np.mean(pf_r_d_list, axis=0)
    pf_rank_g = np.mean(pf_r_g_list, axis=0)
    _eval_and_record("PF(0-ML): 7-Signal Internal-Consist Rank-Fus", pf_rank_d, pf_rank_g)
    traces_preds_save["pf_rank7_d"] = pf_rank_d
    traces_preds_save["pf_rank7_g"] = pf_rank_g

    # (b) Pure 10-Shot Zero-Corpus QE (ONLY fs10_drafts / fs10_golds!)
    i_fs_pf = fs10_keys.index("fs10_param_free_score")
    _eval_and_record("FS10(0-Corpus,0-ML): fs10_param_free_score", fs10_d[:, i_fs_pf], fs10_g[:, i_fs_pf])
    fs_other_idx = [i for i, k in enumerate(fs10_keys) if k != "fs10_param_free_score"]
    fs_rd_list, fs_rg_list = [], []
    for idx in fs_other_idx:
        rd, rg = per_lang_rank_norm(fs10_d[:, idx], draft_langs, fs10_g[:, idx], gold_langs)
        fs_rd_list.append(rd)
        fs_rg_list.append(rg)
    fs10_rank_d = np.mean(fs_rd_list, axis=0)
    fs10_rank_g = np.mean(fs_rg_list, axis=0)
    _eval_and_record("FS10(0-Corpus,0-ML): 20-Signal Rank-Fusion", fs10_rank_d, fs10_rank_g)
    traces_preds_save["fs10_pf_d"] = fs10_d[:, i_fs_pf]
    traces_preds_save["fs10_rank20_d"] = fs10_rank_d

    # --- Strict 34-language training masks (ZERO aii, sus, gun!) ---
    v3_34 = np.flatnonzero(~np.isin(langs_v3, list(TRACES_LANGS)))
    qe_34 = np.flatnonzero(~np.isin(langs_qe, list(TRACES_LANGS)))
    assert len(set(langs_v3[v3_34]).intersection(TRACES_LANGS)) == 0
    assert len(set(langs_qe[qe_34]).intersection(TRACES_LANGS)) == 0
    assert len(set(langs_v3[v3_34])) == 34 and len(set(langs_qe[qe_34])) == 34
    print(f"\n  Verified strict 34-lang split: V3-34={len(v3_34)} rows, QE-34={len(qe_34)} rows (0 rows from aii/sus/gun)", flush=True)

    # Nested 3-fold inner GroupKFold on the 34 languages for BOTH QE34 weights & V3-34 anomaly meta-stacker!
    inner_gkf = GroupKFold(n_splits=3)
    in34_qe = {f: np.zeros(len(qe_34), dtype=np.float64) for f in ("rgt", "lgb", "cb", "ridge")}
    fams_v3 = ("rgt", "lgb", "cb", "linmlp")
    in34_pmc = {f: np.zeros((len(v3_34), 6), dtype=np.float64) for f in fams_v3}
    in34_pbin = {f: np.zeros(len(v3_34), dtype=np.float64) for f in fams_v3}

    # Split the 34 languages cleanly using V3-34 GroupKFold(3) so inner V3 & QE hold out the exact same languages
    for itr_rel, iva_rel in inner_gkf.split(X_v3[v3_34], y_v3[v3_34], groups=langs_v3[v3_34]):
        iv3_tr, iv3_va = v3_34[itr_rel], v3_34[iva_rel]
        ival_langs = set(langs_v3[iv3_va])
        itr_langs = set(langs_v3[iv3_tr])
        assert len(ival_langs.intersection(itr_langs)) == 0
        iq_va_rel = np.flatnonzero(np.isin(langs_qe[qe_34], list(ival_langs)))
        iq_tr_rel = np.flatnonzero(np.isin(langs_qe[qe_34], list(itr_langs)))
        iq_tr, iq_va = qe_34[iq_tr_rel], qe_34[iq_va_rel]
        w_itr = sample_weights_5050(bt_v3[iv3_tr])

        out_r, _ = train_and_predict_rgt_bag(
            rel_v3[iv3_tr], X_v3[iv3_tr], y_mc_v3[iv3_tr], y_v3[iv3_tr], w_itr,
            rel_qe[iq_tr], X_qe[iq_tr], chrf_qe[iq_tr], langs_qe[iq_tr],
            eval_sets=[(rel_v3[iv3_va], X_v3[iv3_va]), (rel_qe[iq_va], X_qe[iq_va])],
            cfg=cfg_rgt_in, seeds=(42,),
        )
        in34_pmc["rgt"][iva_rel], in34_pbin["rgt"][iva_rel], _ = out_r[0]
        in34_qe["rgt"][iq_va_rel] = out_r[1][2]

        in34_pmc["lgb"][iva_rel], in34_pbin["lgb"][iva_rel] = fit_predict_lgb(X_v3[iv3_tr], y_mc_v3[iv3_tr], y_v3[iv3_tr], w_itr, [X_v3[iv3_va]], seeds=(42,), n_est=280)[0][0]
        in34_pmc["cb"][iva_rel], in34_pbin["cb"][iva_rel] = fit_predict_catboost(X_v3[iv3_tr], y_mc_v3[iv3_tr], y_v3[iv3_tr], w_itr, [X_v3[iv3_va]], seeds=(42,), iters=500)[0][0]
        in34_pmc["linmlp"][iva_rel], in34_pbin["linmlp"][iva_rel] = fit_predict_linmlp(X_v3[iv3_tr], y_mc_v3[iv3_tr], y_v3[iv3_tr], w_itr, [X_v3[iv3_va]], seeds=(42,))[0][0]

        in34_qe["lgb"][iq_va_rel] = fit_predict_lgb_qe(X_qe[iq_tr], chrf_qe[iq_tr], [X_qe[iq_va]], seeds=(42,), n_est=350)[0][0]
        in34_qe["cb"][iq_va_rel] = fit_predict_cb_qe(X_qe[iq_tr], chrf_qe[iq_tr], [X_qe[iq_va]], seeds=(42,), iters=600)[0][0]
        in34_qe["ridge"][iq_va_rel] = fit_predict_ridge_qe(X_qe[iq_tr], chrf_qe[iq_tr], [X_qe[iq_va]])[0][0]

    w_qe34 = fit_qe_blend_weights([in34_qe["rgt"], in34_qe["lgb"], in34_qe["cb"], in34_qe["ridge"]], chrf_qe[qe_34])
    w_v3_34 = sample_weights_5050(bt_v3[v3_34])
    meta_v3_34 = fit_meta_stacker(
        [in34_pmc[f] for f in fams_v3], [in34_pbin[f] for f in fams_v3],
        y_mc_v3[v3_34], y_v3[v3_34], bt_v3[v3_34], w_v3_34,
    )
    print(f"  34-lang inner-OOF QE weights={np.round(w_qe34,3)} | V3-34 a_mc={np.round(meta_v3_34['alpha_mc'],3)} a_bin={np.round(meta_v3_34['alpha_bin'],3)}", flush=True)

    # --- Train outer 34-lang models & predict strictly zero-shot on traces (480 drafts + 120 golds) ---
    # (c) Multi-Task RGT (34 langs, 3-seed bag -> saves rgt_v3_34_no_traces.pt)
    out_rgt34, rgt34_states = train_and_predict_rgt_bag(
        rel_v3[v3_34], X_v3[v3_34], y_mc_v3[v3_34], y_v3[v3_34], w_v3_34,
        rel_qe[qe_34], X_qe[qe_34], chrf_qe[qe_34], langs_qe[qe_34],
        eval_sets=[(rel_tr_d, X_tr_d), (rel_tr_g, X_tr_g)],
        cfg=cfg_rgt_out, seeds=(42, 137, 2026), return_models=True,
    )
    torch.save(
        {
            "cfg": cfg_rgt_out.__dict__,
            "pure_keys": pure_keys,
            "pure_v2_cols": pure_v2_cols,
            "excluded_langs": sorted(TRACES_LANGS),
            "seeds": (42, 137, 2026),
            "models": rgt34_states,
        },
        MODELS_DIR / "rgt_v3_34_no_traces.pt",
    )
    rgt34_pmc_d, rgt34_pbin_d, rgt34_qe_d = out_rgt34[0]
    rgt34_pmc_g, rgt34_pbin_g, rgt34_qe_g = out_rgt34[1]

    # QE34 tabular families
    lgb34_qe_d, lgb34_qe_g = fit_predict_lgb_qe(X_qe[qe_34], chrf_qe[qe_34], [X_tr_d, X_tr_g], seeds=(42, 137), n_est=550)[0]
    cb34_qe_d, cb34_qe_g = fit_predict_cb_qe(X_qe[qe_34], chrf_qe[qe_34], [X_tr_d, X_tr_g], seeds=(42, 137), iters=900)[0]
    rdg34_qe_d, rdg34_qe_g = fit_predict_ridge_qe(X_qe[qe_34], chrf_qe[qe_34], [X_tr_d, X_tr_g])[0]

    ens34_qe_d = w_qe34[0] * rgt34_qe_d + w_qe34[1] * lgb34_qe_d + w_qe34[2] * cb34_qe_d + w_qe34[3] * rdg34_qe_d
    ens34_qe_g = w_qe34[0] * rgt34_qe_g + w_qe34[1] * lgb34_qe_g + w_qe34[2] * cb34_qe_g + w_qe34[3] * rdg34_qe_g

    _eval_and_record("ZS-QE34: Multi-Task RGT (3-seed, 34 langs)", rgt34_qe_d, rgt34_qe_g)
    _eval_and_record("ZS-QE34: LightGBM (Huber+L2, 34 langs)", lgb34_qe_d, lgb34_qe_g)
    _eval_and_record("ZS-QE34: CatBoost (GPU, 34 langs)", cb34_qe_d, cb34_qe_g)
    _eval_and_record("ZS-QE34: Calibrated Ridge (34 langs)", rdg34_qe_d, rdg34_qe_g)
    _eval_and_record("ZS-QE34: 4-Family Universal QE34 Ensemble", ens34_qe_d, ens34_qe_g)

    # Hybrid Zero-ML + QE34 Rank-Fusion (strictly parameter-free 50/50 rank fusion, ZERO tuning on traces!)
    eq_rd, eq_rg = per_lang_rank_norm(ens34_qe_d, draft_langs, ens34_qe_g, gold_langs)
    hyb_rank_d = 0.50 * pf_rank_d + 0.50 * eq_rd
    hyb_rank_g = 0.50 * pf_rank_g + 0.50 * eq_rg
    _eval_and_record("ZS-HYBRID: 50/50 Zero-ML + QE34 Rank-Fusion", hyb_rank_d, hyb_rank_g)

    # Also check 50/50 z_clip_rsa_sym + QE34 Rank-Fusion (reference)
    crs_rd, crs_rg = per_lang_rank_norm(X_tr_d[:, i_crs], draft_langs, X_tr_g[:, i_crs], gold_langs)
    hyb_crs_d = 0.50 * crs_rd + 0.50 * eq_rd
    hyb_crs_g = 0.50 * crs_rg + 0.50 * eq_rg
    _eval_and_record("ZS-HYBRID: 50/50 z_clip_rsa + QE34 Rank-Fus", hyb_crs_d, hyb_crs_g)

    # (e) Best Draft-vs-Gold Anomaly Ensemble (V3-34, strictly 34 languages!)
    lgb34_v3 = fit_predict_lgb(X_v3[v3_34], y_mc_v3[v3_34], y_v3[v3_34], w_v3_34, [X_tr_d, X_tr_g], seeds=(42, 137), n_est=450)[0]
    cb34_v3 = fit_predict_catboost(X_v3[v3_34], y_mc_v3[v3_34], y_v3[v3_34], w_v3_34, [X_tr_d, X_tr_g], seeds=(42, 137), iters=800)[0]
    lm34_v3 = fit_predict_linmlp(X_v3[v3_34], y_mc_v3[v3_34], y_v3[v3_34], w_v3_34, [X_tr_d, X_tr_g], seeds=(42, 137))[0]

    rgt34_anom_d = compute_family_score(rgt34_pmc_d, rgt34_pbin_d)
    rgt34_anom_g = compute_family_score(rgt34_pmc_g, rgt34_pbin_g)
    _eval_and_record("ZS-V3-34: RGT Anomaly (-anom, 34 langs)", -rgt34_anom_d, -rgt34_anom_g)

    ens34_anom_d, _, _ = apply_meta_stacker(
        meta_v3_34,
        [rgt34_pmc_d, lgb34_v3[0][0], cb34_v3[0][0], lm34_v3[0][0]],
        [rgt34_pbin_d, lgb34_v3[0][1], cb34_v3[0][1], lm34_v3[0][1]],
    )
    ens34_anom_g, _, _ = apply_meta_stacker(
        meta_v3_34,
        [rgt34_pmc_g, lgb34_v3[1][0], cb34_v3[1][0], lm34_v3[1][0]],
        [rgt34_pbin_g, lgb34_v3[1][1], cb34_v3[1][1], lm34_v3[1][1]],
    )
    _eval_and_record("ZS-V3-34: 4-Family Anomaly Ens (-anom, 34L)", -ens34_anom_d, -ens34_anom_g)

    # Also check 50/50 rank fusion of (-V3-34 Anomaly Ens) + (QE34 Ensemble) for joint QE + Draft-vs-Gold!
    an_rd, an_rg = per_lang_rank_norm(-ens34_anom_d, draft_langs, -ens34_anom_g, gold_langs)
    _eval_and_record("ZS-JOINT: 50/50 QE34 + (-V3-34 Anom) Rank", 0.50 * eq_rd + 0.50 * an_rd, 0.50 * eq_rg + 0.50 * an_rg)

    traces_preds_save.update({
        "rgt34_qe_d": rgt34_qe_d, "rgt34_qe_g": rgt34_qe_g,
        "ens34_qe_d": ens34_qe_d, "ens34_qe_g": ens34_qe_g,
        "hyb_rank_d": hyb_rank_d, "hyb_rank_g": hyb_rank_g,
        "ens34_anom_d": ens34_anom_d, "ens34_anom_g": ens34_anom_g,
    })

    # ------------------------------------------------------------------
    # PART 3C: Fit Full 37-Lang QE Models & Package Unified Production Artifacts
    # ------------------------------------------------------------------
    print("\n" + "=" * 95, flush=True)
    print("PACKAGING FINAL ARTIFACTS -> oof_predictions.npz & ensemble_v3_artifacts.joblib", flush=True)
    print("=" * 95, flush=True)

    _, lgb_qe_full = fit_predict_lgb_qe(X_qe, chrf_qe, [], seeds=(42, 137), n_est=550, return_models=True)
    _, cb_qe_full = fit_predict_cb_qe(X_qe, chrf_qe, [], seeds=(42, 137), iters=900, return_models=True)
    _, rdg_qe_full = fit_predict_ridge_qe(X_qe, chrf_qe, [], return_models=True)
    w_qe_oof = fit_qe_blend_weights([oof_qe_rgt, oof_qe_lgb, oof_qe_cb, oof_qe_ridge], chrf_qe)

    # Update ensemble_v3_artifacts.joblib to include QE37 ensemble too
    art = joblib.load(MODELS_DIR / "ensemble_v3_artifacts.joblib")
    art["qe_models"] = {
        "fams": ("rgt", "lgb", "cb", "ridge"),
        "lgb_qe_models": lgb_qe_full,
        "cb_qe_models": cb_qe_full,
        "ridge_qe_model": rdg_qe_full,
        "rgt_checkpoint_path": str(MODELS_DIR / "rgt_v3_full.pt"),
        "blend_weights_oof": w_qe_oof.tolist(),
        "fold_weights": qe_fold_weights,
    }
    joblib.dump(art, MODELS_DIR / "ensemble_v3_artifacts.joblib", compress=3)

    # Save unified oof_predictions.npz (all Stage 1 + Stage 2 OOF predictions!)
    oof_all = {k: s1[k] for k in s1.files}
    oof_all.update({
        "oof_qe_lgb": oof_qe_lgb,
        "oof_qe_cb": oof_qe_cb,
        "oof_qe_ridge": oof_qe_ridge,
        "oof_qe_ens": oof_qe_ens,
        "traces_draft_langs": draft_langs,
        "traces_draft_chrf": draft_chrf,
        "traces_gold_langs": gold_langs,
        **{f"traces_{k}": v for k, v in traces_preds_save.items()},
    })
    np.savez_compressed(MODELS_DIR / "oof_predictions.npz", **oof_all)

    summary_stage2 = {
        "qe_synth_37_cv5": qe_cv_results,
        "qe_blend_weights_oof": w_qe_oof.tolist(),
        "qe34_inner_weights": w_qe34.tolist(),
        "traces_3_zero_shot": traces_results,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (MODELS_DIR / "stage2_qe_traces_summary.json").write_text(json.dumps(summary_stage2, indent=2))

    log_experiment({
        "track": "track3_relational_transformer",
        "experiment": "qe_synth_37_and_traces_3_universal_ensemble",
        "zero_pretrained_weights": True,
        "zero_exact_lookup": True,
        "traces_excluded_langs": sorted(TRACES_LANGS),
        "qe_synth_37_cv5": qe_cv_results,
        "qe_blend_weights_oof": w_qe_oof.tolist(),
        "traces_3_macro": {k: v["macro"] for k, v in traces_results.items()},
        "traces_3_by_language": {k: v["by_language"] for k, v in traces_results.items()},
    })
    print(f"\nStage 2 COMPLETE in {time.time()-t0:.1f}s! Unified oof_predictions.npz & ledger updated.", flush=True)


if __name__ == "__main__":
    run_stage2()
