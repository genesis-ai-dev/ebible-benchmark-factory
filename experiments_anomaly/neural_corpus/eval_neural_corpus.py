"""Strict zero-shot language-held-out evaluation for Track 2 (neural-corpus-lm).

Evaluates:
  1. Gold-Corruption-V3 (5-fold GroupKFold by language + V1-18 -> CONFIRM-19):
     - Standalone CorpusMLM, Standalone CorpusCLIP (Pure & All), CorpusMLM + CorpusCLIP (Pure & All)
     - Fusion with Phase 1 (v3_features.npz) and Track 1 V2 Pure Universal (v3_features_v2.npz)
  2. QE-SYNTH-37 (5-fold GroupKFold by language predicting chrF++):
     - Standalone CorpusMLM, Standalone CorpusCLIP, CorpusMLM + CorpusCLIP, and V2+Neural fusion
  3. low-resource-traces-v1 (aii, sus, gun — 480 real LLM drafts + 120 human golds):
     - Parameter-free zero-ML CorpusCLIP, CorpusMLM, and combined signals
     - Zero-shot QE-SYNTH-34 (excluding aii, sus, gun) regressors & V3-34 anomaly detectors
     - Zero-shot fusion with V2 Pure Universal (traces_v2.npz)
  4. Logs all verified runs to experiments_anomaly/ledger.jsonl via harness.log_experiment.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT_EXP = Path(__file__).resolve().parent.parent
NC_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_EXP))

from eval_v2 import (
    PURE_V2_PREFIXES,
    build_traces_eval_dict,
    clean_X,
    eval_qe_synth_cv,
    find_thr_fit50,
    fmt_v3_row,
    print_traces_summary,
    sample_weights_5050,
    select_cols,
)
from harness import BREAK_TO_ID, EXP_DIR, evaluate_v3_predictions, load_language_splits, log_experiment

V3_NC = NC_DIR / "v3_neural_corpus.npz"
QE_NC = NC_DIR / "qe_synth_neural_corpus.npz"
TR_NC = NC_DIR / "traces_neural_corpus.npz"

V3_P1 = EXP_DIR / "v3_features.npz"
V3_V2 = EXP_DIR / "v3_features_v2.npz"
QE_V2 = EXP_DIR / "qe_synth_v2.npz"
TR_V2 = EXP_DIR / "traces_v2.npz"

CLIP_PURE_SUBSTRINGS = ("clip_cos", "clip_rsa_", "clip_loto_", "clip_src_loto_")


def is_clip_pure(k: str) -> bool:
    base = k[2:] if k.startswith("z_") else k
    return any(base.startswith(p) for p in CLIP_PURE_SUBSTRINGS)


def _fit_score(mode: str, X_tr: np.ndarray, y_tr: np.ndarray, bt_tr: np.ndarray, X_va: np.ndarray, n_est: int = 350) -> np.ndarray:
    w = sample_weights_5050(bt_tr)
    y_mc = np.array([BREAK_TO_ID[k] for k in bt_tr], dtype=np.int32)
    clf_lgb = lgb.LGBMClassifier(
        objective="multiclass",
        num_class=6,
        n_estimators=n_est,
        learning_rate=0.03 if n_est >= 300 else 0.05,
        num_leaves=23,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42,
        verbose=-1,
        n_jobs=8,
    )
    clf_lgb.fit(X_tr, y_mc, sample_weight=w)
    s_lgb = 1.0 - clf_lgb.predict_proba(X_va)[:, 0]
    if mode == "lgb_mc":
        return s_lgb
    if mode == "blend_lgb_lr":
        clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.12, max_iter=500))
        clf_lr.fit(X_tr, y_mc, logisticregression__sample_weight=w)
        s_lr = 1.0 - clf_lr.predict_proba(X_va)[:, 0]
        return 0.78 * s_lgb + 0.22 * s_lr
    raise ValueError(mode)


def eval_v3_cv_fast(X: np.ndarray, y: np.ndarray, bt: np.ndarray, langs: np.ndarray, cols: list[int], mode: str = "blend_lgb_lr"):
    Xm = clean_X(X, cols)
    gkf = GroupKFold(n_splits=5)
    oof_scores = np.zeros(len(y), dtype=np.float64)
    oof_preds = np.zeros(len(y), dtype=np.int32)

    for tr, va in gkf.split(Xm, y, groups=langs):
        inner_gkf = GroupKFold(n_splits=3)
        inner_scores = np.zeros(len(tr), dtype=np.float64)
        for itr, iva in inner_gkf.split(Xm[tr], y[tr], groups=langs[tr]):
            inner_scores[iva] = _fit_score(mode, Xm[tr[itr]], y[tr[itr]], bt[tr[itr]], Xm[tr[iva]], n_est=180)
        thr = find_thr_fit50(inner_scores, y[tr], bt[tr])
        va_scores = _fit_score(mode, Xm[tr], y[tr], bt[tr], Xm[va], n_est=350)
        oof_scores[va] = va_scores
        oof_preds[va] = (va_scores >= thr).astype(np.int32)

    return evaluate_v3_predictions(oof_scores, oof_preds, y, bt, langs), oof_scores, oof_preds


def eval_v1_to_confirm_fast(X: np.ndarray, y: np.ndarray, bt: np.ndarray, langs: np.ndarray, cols: list[int], mode: str = "blend_lgb_lr"):
    splits = load_language_splits()
    Xm = clean_X(X, cols)
    tr = np.array([l in splits["v1_18"] for l in langs])
    va = np.array([l in splits["confirm_19"] for l in langs])
    tr_idx = np.flatnonzero(tr)

    inner_gkf = GroupKFold(n_splits=3)
    inner_scores = np.zeros(len(tr_idx), dtype=np.float64)
    for itr, iva in inner_gkf.split(Xm[tr_idx], y[tr_idx], groups=langs[tr_idx]):
        inner_scores[iva] = _fit_score(mode, Xm[tr_idx[itr]], y[tr_idx[itr]], bt[tr_idx[itr]], Xm[tr_idx[iva]], n_est=180)
    thr = find_thr_fit50(inner_scores, y[tr_idx], bt[tr_idx])

    va_scores = _fit_score(mode, Xm[tr], y[tr], bt[tr], Xm[va], n_est=350)
    va_preds = (va_scores >= thr).astype(np.int32)
    res = evaluate_v3_predictions(va_scores, va_preds, y[va], bt[va], langs[va])
    return res["confirm_19"], va_scores, va_preds


def pack_v3_summary(m: dict[str, Any]) -> dict[str, Any]:
    return {
        s: {
            "fit50": round(m[s]["fit50"], 4),
            "fit6": round(m[s]["fit6"], 4),
            "mean5_auroc": round(m[s]["mean5_auroc"], 4),
            "aurocs": {k: round(v, 4) for k, v in m[s]["aurocs"].items()},
            "accs": {k: round(v, 4) for k, v in m[s]["accs"].items()},
        }
        for s in ("all_37", "high_10", "sparse_27", "confirm_19")
    }


def main() -> None:
    t0 = time.time()
    v3_nc = np.load(V3_NC, allow_pickle=True)
    nc_keys = [str(k) for k in v3_nc["keys"]]
    X_nc = v3_nc["X"]
    y_v3 = v3_nc["y"]
    bt_v3 = v3_nc["bt"]
    langs_v3 = v3_nc["langs"]

    cols_mlm = select_cols(nc_keys, ("nlm_",))
    cols_clip_all = select_cols(nc_keys, ("clip_",))
    cols_clip_pure = [i for i, k in enumerate(nc_keys) if is_clip_pure(k)]
    cols_nc_all = list(range(len(nc_keys)))
    cols_nc_pure = sorted(set(cols_mlm + cols_clip_pure))

    print(
        f"Loaded Track 2 NeuralCorpus V3: X={X_nc.shape} | MLM={len(cols_mlm)}f | "
        f"CLIP_all={len(cols_clip_all)}f (pure={len(cols_clip_pure)}f) | All={len(cols_nc_all)}f",
        flush=True,
    )

    print("\n" + "=" * 145)
    print("1. GOLD-CORRUPTION-V3: STANDALONE TRACK 2 (ZERO PRETRAINING, 5-fold GroupKFold by Language)")
    print("=" * 145)

    v3_results: dict[str, dict] = {}
    for name, cols, mode in (
        ("CorpusMLM [LGB+LR]", cols_mlm, "blend_lgb_lr"),
        ("CorpusCLIP_pure [LGB+LR]", cols_clip_pure, "blend_lgb_lr"),
        ("CorpusCLIP_all [LGB+LR]", cols_clip_all, "blend_lgb_lr"),
        ("CorpusMLM+CLIP_pure [LGB+LR]", cols_nc_pure, "blend_lgb_lr"),
        ("CorpusMLM+CLIP_all [LGB+LR]", cols_nc_all, "blend_lgb_lr"),
    ):
        res, _, _ = eval_v3_cv_fast(X_nc, y_v3, bt_v3, langs_v3, cols, mode=mode)
        v3_results[name] = res
        print(fmt_v3_row(f"{name} ({len(cols)}f) [ALL-37]", res["all_37"]), flush=True)
        for sp in ("high_10", "sparse_27", "confirm_19"):
            print(fmt_v3_row(f"    -> {sp.upper()}", res[sp]), flush=True)

    print("\n" + "=" * 145)
    print("2. FUSION: TRACK 1 + TRACK 2 NEURAL CORPUS (5-fold GroupKFold by Language)")
    print("=" * 145)

    fusion_results: dict[str, dict] = {}
    if V3_P1.exists():
        p1 = np.load(V3_P1, allow_pickle=True)
        assert np.array_equal(p1["y"], y_v3) and np.array_equal(p1["bt"], bt_v3) and np.array_equal(p1["langs"], langs_v3)
        X_p1 = p1["X"]
        X_p1_nc = np.hstack([X_p1, X_nc])
        res_p1_only, _, _ = eval_v3_cv_fast(X_p1, y_v3, bt_v3, langs_v3, list(range(X_p1.shape[1])), mode="blend_lgb_lr")
        res_p1_nc, _, _ = eval_v3_cv_fast(X_p1_nc, y_v3, bt_v3, langs_v3, list(range(X_p1_nc.shape[1])), mode="blend_lgb_lr")
        fusion_results["P1_only [LGB+LR]"] = res_p1_only
        fusion_results["P1+Neural_all [LGB+LR]"] = res_p1_nc
        print(fmt_v3_row(f"Phase1 v3_features ({X_p1.shape[1]}f) [LGB+LR]", res_p1_only["all_37"]), flush=True)
        print(fmt_v3_row(f"Phase1 + NeuralCorpus ({X_p1_nc.shape[1]}f) [LGB+LR]", res_p1_nc["all_37"]), flush=True)
        for sp in ("high_10", "sparse_27", "confirm_19"):
            print(fmt_v3_row(f"    -> {sp.upper()}", res_p1_nc[sp]), flush=True)

    has_v2 = V3_V2.exists() and QE_V2.exists() and TR_V2.exists()
    c19_results: dict[str, dict] = {}
    if has_v2:
        v2 = np.load(V3_V2, allow_pickle=True)
        assert np.array_equal(v2["y"], y_v3) and np.array_equal(v2["bt"], bt_v3) and np.array_equal(v2["langs"], langs_v3)
        v2_keys = [str(k) for k in v2["keys"]]
        cols_v2_pure = select_cols(v2_keys, PURE_V2_PREFIXES)
        X_v2_pure = v2["X"][:, cols_v2_pure]
        X_v2_nc_pure = np.hstack([X_v2_pure, X_nc[:, cols_nc_pure]])
        X_v2_nc_all = np.hstack([X_v2_pure, X_nc])

        for name, Xm in (
            ("V2_Pure_only [LGB+LR]", X_v2_pure),
            ("V2_Pure+Neural_pure [LGB+LR]", X_v2_nc_pure),
            ("V2_Pure+Neural_all [LGB+LR]", X_v2_nc_all),
        ):
            res, _, _ = eval_v3_cv_fast(Xm, y_v3, bt_v3, langs_v3, list(range(Xm.shape[1])), mode="blend_lgb_lr")
            fusion_results[name] = res
            print(fmt_v3_row(f"{name} ({Xm.shape[1]}f) [ALL-37]", res["all_37"]), flush=True)
            for sp in ("high_10", "sparse_27", "confirm_19"):
                print(fmt_v3_row(f"    -> {sp.upper()}", res[sp]), flush=True)

        print("\n" + "=" * 145)
        print("2b. STRICT V1-18 -> CONFIRM-19 UNSEEN TRANSFER")
        print("=" * 145)
        for name, Xm, cols in (
            ("CorpusMLM [LGB+LR]", X_nc, cols_mlm),
            ("CorpusCLIP_all [LGB+LR]", X_nc, cols_clip_all),
            ("CorpusMLM+CLIP_pure [LGB+LR]", X_nc, cols_nc_pure),
            ("CorpusMLM+CLIP_all [LGB+LR]", X_nc, cols_nc_all),
            ("V2_Pure_only [LGB+LR]", X_v2_pure, list(range(X_v2_pure.shape[1]))),
            ("V2_Pure+Neural_pure [LGB+LR]", X_v2_nc_pure, list(range(X_v2_nc_pure.shape[1]))),
            ("V2_Pure+Neural_all [LGB+LR]", X_v2_nc_all, list(range(X_v2_nc_all.shape[1]))),
        ):
            cm, _, _ = eval_v1_to_confirm_fast(Xm, y_v3, bt_v3, langs_v3, cols, mode="blend_lgb_lr")
            c19_results[name] = cm
            print(fmt_v3_row(name, cm), flush=True)

    print("\n" + "=" * 145)
    print("3. QE-SYNTH-37 STRICT 5-FOLD GROUP CV REGRESSION (chrF++)")
    print("=" * 145)
    qe_nc = np.load(QE_NC, allow_pickle=True)
    assert [str(k) for k in qe_nc["keys"]] == nc_keys
    X_qe_nc = qe_nc["X"]
    chrf_qe = qe_nc["chrf"].astype(np.float64)
    langs_qe = qe_nc["langs"]

    qe_cv_results: dict[str, dict] = {}
    qe_runs = [
        ("CorpusMLM [LGB+Ridge]", X_qe_nc, cols_mlm, "blend"),
        ("CorpusCLIP_pure [LGB+Ridge]", X_qe_nc, cols_clip_pure, "blend"),
        ("CorpusCLIP_all [LGB+Ridge]", X_qe_nc, cols_clip_all, "blend"),
        ("CorpusMLM+CLIP_all [LGB+Ridge]", X_qe_nc, cols_nc_all, "blend"),
    ]
    if has_v2:
        qe_v2 = np.load(QE_V2, allow_pickle=True)
        assert np.array_equal(qe_v2["langs"], langs_qe) and np.allclose(qe_v2["chrf"], chrf_qe)
        X_qe_v2_pure = qe_v2["X"][:, cols_v2_pure]
        X_qe_fusion = np.hstack([X_qe_v2_pure, X_qe_nc])
        qe_runs.append(("V2_Pure_only [LGB+Ridge]", X_qe_v2_pure, list(range(X_qe_v2_pure.shape[1])), "blend"))
        qe_runs.append(("V2_Pure+Neural_all [LGB+Ridge]", X_qe_fusion, list(range(X_qe_fusion.shape[1])), "blend"))

    for label, Xq, cols, mode in qe_runs:
        qm, _ = eval_qe_synth_cv(Xq, chrf_qe, langs_qe, cols, mode=mode)
        qe_cv_results[label] = qm
        a37, h10, s27 = qm["all_37"], qm["high_10"], qm["sparse_27"]
        print(
            f"  {label:36s} | ALL-37 Sp={a37['pooled_spearman']:.4f} (mac={a37['macro_lang_spearman']:.4f}) "
            f"Pe={a37['pooled_pearson']:.4f} | "
            f"H10 Sp={h10['pooled_spearman']:.4f} | S27 Sp={s27['pooled_spearman']:.4f}",
            flush=True,
        )

    print("\n" + "=" * 145)
    print("4. LOW-RESOURCE-TRACES-V1 (aii [Syriac], sus [Arabic], gun [Guarani]) — ZERO-SHOT!")
    print("=" * 145)
    tr_nc = np.load(TR_NC, allow_pickle=True)
    assert [str(k) for k in tr_nc["keys"]] == nc_keys
    X_td_nc = tr_nc["X_drafts"]
    X_tg_nc = tr_nc["X_golds"]
    d_langs = tr_nc["draft_langs"]
    d_vids = tr_nc["draft_verse_ids"]
    d_keeps = tr_nc["draft_keep_fracs"]
    d_chrf = tr_nc["draft_chrf"]
    g_langs = tr_nc["gold_langs"]

    k2i = {k: i for i, k in enumerate(nc_keys)}
    traces_results: dict[str, dict] = {}

    def _eval_pf(label: str, s_d: np.ndarray, s_g: np.ndarray):
        res = build_traces_eval_dict(s_d, s_g, d_langs, d_vids, d_keeps, d_chrf, g_langs)
        traces_results[label] = res
        print_traces_summary(label, res)

    _eval_pf("PF: CorpusCLIP z_clip_cos", X_td_nc[:, k2i["z_clip_cos"]], X_tg_nc[:, k2i["z_clip_cos"]])
    _eval_pf("PF: CorpusCLIP z_clip_csls", X_td_nc[:, k2i["z_clip_csls"]], X_tg_nc[:, k2i["z_clip_csls"]])
    _eval_pf("PF: CorpusCLIP z_clip_rsa_sym", X_td_nc[:, k2i["z_clip_rsa_sym_pearson"]], X_tg_nc[:, k2i["z_clip_rsa_sym_pearson"]])

    clip_pf_d = (
        X_td_nc[:, k2i["z_clip_cos"]]
        + X_td_nc[:, k2i["z_clip_csls"]]
        + 0.5 * X_td_nc[:, k2i["z_clip_rsa_sym_pearson"]]
        - 0.3 * X_td_nc[:, k2i["z_clip_loto_improve_pos_sum"]]
    )
    clip_pf_g = (
        X_tg_nc[:, k2i["z_clip_cos"]]
        + X_tg_nc[:, k2i["z_clip_csls"]]
        + 0.5 * X_tg_nc[:, k2i["z_clip_rsa_sym_pearson"]]
        - 0.3 * X_tg_nc[:, k2i["z_clip_loto_improve_pos_sum"]]
    )
    _eval_pf("PF: CorpusCLIP Composite (ZERO ML)", clip_pf_d, clip_pf_g)

    mlm_pf_d = X_td_nc[:, k2i["z_nlm_pll_mean"]] + 0.5 * X_td_nc[:, k2i["z_nlm_pll_min"]] - 0.5 * X_td_nc[:, k2i["z_nlm_rtd_max"]]
    mlm_pf_g = X_tg_nc[:, k2i["z_nlm_pll_mean"]] + 0.5 * X_tg_nc[:, k2i["z_nlm_pll_min"]] - 0.5 * X_tg_nc[:, k2i["z_nlm_rtd_max"]]
    _eval_pf("PF: CorpusMLM Composite (ZERO ML)", mlm_pf_d, mlm_pf_g)
    _eval_pf("PF: CorpusMLM+CLIP Composite (ZERO ML)", clip_pf_d + 0.4 * mlm_pf_d, clip_pf_g + 0.4 * mlm_pf_g)

    exclude_3 = {"aii", "sus", "gun"}
    tr_qe34 = np.array([l not in exclude_3 for l in langs_qe])
    assert not any(l in exclude_3 for l in langs_qe[tr_qe34]), "LEAKAGE!"
    y_qe34 = chrf_qe[tr_qe34]

    def _run_qe34_traces(label: str, Xtr: np.ndarray, Xd: np.ndarray, Xg: np.ndarray):
        reg_lgb = lgb.LGBMRegressor(
            n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0,
            random_state=42, verbose=-1, n_jobs=8,
        )
        reg_lgb.fit(Xtr, y_qe34)
        reg_r = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
        reg_r.fit(Xtr, y_qe34)
        pd_out = 0.80 * reg_lgb.predict(Xd) + 0.20 * reg_r.predict(Xd)
        pg_out = 0.80 * reg_lgb.predict(Xg) + 0.20 * reg_r.predict(Xg)
        _eval_pf(label, pd_out, pg_out)

    print("-" * 145)
    _run_qe34_traces("ZS-QE34: CorpusMLM [LGB+Ridge]", clean_X(X_qe_nc[tr_qe34], cols_mlm), clean_X(X_td_nc, cols_mlm), clean_X(X_tg_nc, cols_mlm))
    _run_qe34_traces("ZS-QE34: CorpusCLIP_all [LGB+Ridge]", clean_X(X_qe_nc[tr_qe34], cols_clip_all), clean_X(X_td_nc, cols_clip_all), clean_X(X_tg_nc, cols_clip_all))
    _run_qe34_traces("ZS-QE34: CorpusMLM+CLIP [LGB+Ridge]", clean_X(X_qe_nc[tr_qe34], cols_nc_all), clean_X(X_td_nc, cols_nc_all), clean_X(X_tg_nc, cols_nc_all))

    tr_v3_34 = np.array([l not in exclude_3 for l in langs_v3])
    assert not any(l in exclude_3 for l in langs_v3[tr_v3_34]), "LEAKAGE!"
    anom_d = _fit_score("blend_lgb_lr", clean_X(X_nc[tr_v3_34], cols_nc_all), y_v3[tr_v3_34], bt_v3[tr_v3_34], clean_X(X_td_nc, cols_nc_all))
    anom_g = _fit_score("blend_lgb_lr", clean_X(X_nc[tr_v3_34], cols_nc_all), y_v3[tr_v3_34], bt_v3[tr_v3_34], clean_X(X_tg_nc, cols_nc_all))
    _eval_pf("ZS-V3-34: CorpusMLM+CLIP (-anom)", -anom_d, -anom_g)

    if has_v2:
        tr_v2 = np.load(TR_V2, allow_pickle=True)
        assert np.array_equal(tr_v2["draft_langs"], d_langs) and np.array_equal(tr_v2["draft_verse_ids"], d_vids)
        X_td_v2p = tr_v2["X_drafts"][:, cols_v2_pure]
        X_tg_v2p = tr_v2["X_golds"][:, cols_v2_pure]
        X_td_fus = np.hstack([X_td_v2p, X_td_nc])
        X_tg_fus = np.hstack([X_tg_v2p, X_tg_nc])
        print("-" * 145)
        _run_qe34_traces(
            "ZS-QE34: V2_Pure only [LGB+Ridge]",
            clean_X(X_qe_v2_pure[tr_qe34], list(range(X_qe_v2_pure.shape[1]))),
            clean_X(X_td_v2p, list(range(X_td_v2p.shape[1]))),
            clean_X(X_tg_v2p, list(range(X_tg_v2p.shape[1]))),
        )
        _run_qe34_traces(
            "ZS-QE34: V2_Pure+Neural [LGB+Ridge]",
            clean_X(X_qe_fusion[tr_qe34], list(range(X_qe_fusion.shape[1]))),
            clean_X(X_td_fus, list(range(X_td_fus.shape[1]))),
            clean_X(X_tg_fus, list(range(X_tg_fus.shape[1]))),
        )
        anom_fd = _fit_score("blend_lgb_lr", clean_X(X_v2_nc_all[tr_v3_34], list(range(X_v2_nc_all.shape[1]))), y_v3[tr_v3_34], bt_v3[tr_v3_34], clean_X(X_td_fus, list(range(X_td_fus.shape[1]))))
        anom_fg = _fit_score("blend_lgb_lr", clean_X(X_v2_nc_all[tr_v3_34], list(range(X_v2_nc_all.shape[1]))), y_v3[tr_v3_34], bt_v3[tr_v3_34], clean_X(X_tg_fus, list(range(X_tg_fus.shape[1]))))
        _eval_pf("ZS-V3-34: V2_Pure+Neural (-anom)", -anom_fd, -anom_fg)

    log_experiment({
        "track": "track2_neural_corpus_lm",
        "experiment": "v3_37_standalone_and_fusion",
        "zero_pretrained_weights": True,
        "n_neural_features": len(nc_keys),
        "standalone_v3": {k: pack_v3_summary(v) for k, v in v3_results.items()},
        "fusion_v3": {k: pack_v3_summary(v) for k, v in fusion_results.items()},
        "confirm19_transfer": {
            k: {
                "fit50": round(v["fit50"], 4),
                "mean5_auroc": round(v["mean5_auroc"], 4),
                "aurocs": {bk: round(bv, 4) for bk, bv in v["aurocs"].items()},
                "accs": {bk: round(bv, 4) for bk, bv in v["accs"].items()},
            }
            for k, v in c19_results.items()
        },
    })
    log_experiment({
        "track": "track2_neural_corpus_lm",
        "experiment": "qe_synth_37_and_traces_3",
        "zero_pretrained_weights": True,
        "qe_synth_37_cv": qe_cv_results,
        "traces_3_macro": {k: v["macro"] for k, v in traces_results.items()},
        "traces_3_by_lang": {k: v["by_language"] for k, v in traces_results.items()},
    })
    print(f"\nLogged verified Track 2 results to experiments_anomaly/ledger.jsonl in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
