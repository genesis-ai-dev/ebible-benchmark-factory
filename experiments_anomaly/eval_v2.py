"""Rigorous zero-shot evaluations & ablations for Track 1 (engine_v2) across V3-37, QE-SYNTH-37, and TRACES-3."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import (
    BREAK_ORDER,
    BREAK_TO_ID,
    EXP_DIR,
    evaluate_traces_scores,
    evaluate_v3_predictions,
    load_language_splits,
    log_experiment,
)

V3_V2 = EXP_DIR / "v3_features_v2.npz"
QE_V2 = EXP_DIR / "qe_synth_v2.npz"
TRACES_V2 = EXP_DIR / "traces_v2.npz"

PHASE1_PREFIXES = ("struct_", "comp_", "ncd_", "rsa_", "lm_", "typo_", "align_")
NEW_CHANNELS = {
    "infill": ("infill_",),
    "swap": ("swap_",),
    "subalign": ("subalign_",),
    "loto": ("loto_", "loto2_"),
    "blm": ("blm_",),
    "skip": ("skip_",),
}
PURE_V2_PREFIXES = PHASE1_PREFIXES + ("infill_", "swap_", "subalign_", "loto_", "loto2_", "blm_", "skip_")
FULL_V2_PREFIXES = PURE_V2_PREFIXES + ("lookup_",)


def select_cols(keys: list[str], prefixes: tuple[str, ...]) -> list[int]:
    idx = []
    for i, k in enumerate(keys):
        base = k[2:] if k.startswith("z_") else k
        if any(base.startswith(p) for p in prefixes):
            idx.append(i)
    return idx


def clean_X(X: np.ndarray, cols: list[int]) -> np.ndarray:
    return np.nan_to_num(X[:, cols].astype(np.float64), nan=0.0, posinf=15.0, neginf=-15.0)


def sample_weights_5050(bt_arr: np.ndarray) -> np.ndarray:
    w = np.ones(len(bt_arr), dtype=np.float64)
    for k in BREAK_ORDER:
        c = int(np.sum(bt_arr == k))
        if c > 0:
            w[bt_arr == k] = (0.5 / c) if k == "human" else (0.1 / c)
    return w * (len(bt_arr) / np.sum(w))


def find_thr_fit50(scores: np.ndarray, y: np.ndarray, bt: np.ndarray) -> float:
    qs = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 193)))
    best_thr, best_val = 0.5, -1.0
    for thr in qs:
        preds = (scores >= thr).astype(np.int32)
        h_acc = float(np.mean(preds[bt == "human"] == y[bt == "human"]))
        c_accs = [float(np.mean(preds[bt == k] == y[bt == k])) for k in BREAK_ORDER[1:]]
        fit50 = 0.5 * (h_acc + sum(c_accs) / 5.0)
        if fit50 > best_val:
            best_val = fit50
            best_thr = float(thr)
    return best_thr


def _make_v3_clf(mode: str):
    if mode == "lgb_mc":
        return lgb.LGBMClassifier(
            objective="multiclass",
            num_class=6,
            n_estimators=350,
            learning_rate=0.03,
            num_leaves=23,
            min_child_samples=40,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=42,
            verbose=-1,
            n_jobs=12,
        )
    if mode == "lgb_bin":
        return lgb.LGBMClassifier(
            n_estimators=350,
            learning_rate=0.03,
            num_leaves=23,
            min_child_samples=45,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.7,
            reg_alpha=2.0,
            reg_lambda=10.0,
            random_state=42,
            verbose=-1,
            n_jobs=12,
        )
    if mode == "hgb_mc":
        return HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.04,
            max_leaf_nodes=23,
            min_samples_leaf=40,
            l2_regularization=5.0,
            random_state=42,
        )
    if mode == "lr_mc":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.12, max_iter=600))
    raise ValueError(mode)


def _fit_score_single(mode: str, X_tr: np.ndarray, y_tr: np.ndarray, bt_tr: np.ndarray, X_va: np.ndarray) -> np.ndarray:
    w = sample_weights_5050(bt_tr)
    y_mc = np.array([BREAK_TO_ID[k] for k in bt_tr], dtype=np.int32)
    if mode == "blend_lgb_lr":
        s1 = _fit_score_single("lgb_mc", X_tr, y_tr, bt_tr, X_va)
        s2 = _fit_score_single("lr_mc", X_tr, y_tr, bt_tr, X_va)
        return 0.78 * s1 + 0.22 * s2
    if mode == "blend_lgb_hgb_lr":
        s1 = _fit_score_single("lgb_mc", X_tr, y_tr, bt_tr, X_va)
        s2 = _fit_score_single("hgb_mc", X_tr, y_tr, bt_tr, X_va)
        s3 = _fit_score_single("lr_mc", X_tr, y_tr, bt_tr, X_va)
        return 0.55 * s1 + 0.30 * s2 + 0.15 * s3

    clf = _make_v3_clf(mode)
    if mode == "lr_mc":
        clf.fit(X_tr, y_mc, logisticregression__sample_weight=w)
        return 1.0 - clf.predict_proba(X_va)[:, 0]
    if mode == "lgb_bin":
        clf.fit(X_tr, y_tr, sample_weight=w)
        return clf.predict_proba(X_va)[:, 1]
    clf.fit(X_tr, y_mc, sample_weight=w)
    return 1.0 - clf.predict_proba(X_va)[:, 0]


def eval_v3_group_cv(X: np.ndarray, y: np.ndarray, bt: np.ndarray, langs: np.ndarray, cols: list[int], mode: str = "lgb_mc"):
    """Strict 5-fold GroupKFold by language with nested 3-fold inner OOF threshold calibration (ZERO leakage!)."""
    Xm = clean_X(X, cols)
    gkf = GroupKFold(n_splits=5)
    oof_scores = np.zeros(len(y), dtype=np.float64)
    oof_preds = np.zeros(len(y), dtype=np.int32)

    for tr, va in gkf.split(Xm, y, groups=langs):
        inner_gkf = GroupKFold(n_splits=3)
        inner_scores = np.zeros(len(tr), dtype=np.float64)
        for itr, iva in inner_gkf.split(Xm[tr], y[tr], groups=langs[tr]):
            inner_scores[iva] = _fit_score_single(mode, Xm[tr[itr]], y[tr[itr]], bt[tr[itr]], Xm[tr[iva]])
        thr = find_thr_fit50(inner_scores, y[tr], bt[tr])
        va_scores = _fit_score_single(mode, Xm[tr], y[tr], bt[tr], Xm[va])
        oof_scores[va] = va_scores
        oof_preds[va] = (va_scores >= thr).astype(np.int32)

    metrics = evaluate_v3_predictions(oof_scores, oof_preds, y, bt, langs)
    return metrics, oof_scores, oof_preds


def eval_v3_v1_to_confirm(
    X: np.ndarray, y: np.ndarray, bt: np.ndarray, langs: np.ndarray, cols: list[int], mode: str = "lgb_mc"
):
    """Strict V1-18 -> CONFIRM-19 transfer with inner 3-fold GroupKFold threshold calibration strictly on V1-18."""
    splits = load_language_splits()
    Xm = clean_X(X, cols)
    tr = np.array([l in splits["v1_18"] for l in langs])
    va = np.array([l in splits["confirm_19"] for l in langs])

    inner_gkf = GroupKFold(n_splits=3)
    tr_idx = np.flatnonzero(tr)
    inner_scores = np.zeros(len(tr_idx), dtype=np.float64)
    for itr, iva in inner_gkf.split(Xm[tr_idx], y[tr_idx], groups=langs[tr_idx]):
        inner_scores[iva] = _fit_score_single(mode, Xm[tr_idx[itr]], y[tr_idx[itr]], bt[tr_idx[itr]], Xm[tr_idx[iva]])
    thr = find_thr_fit50(inner_scores, y[tr_idx], bt[tr_idx])

    va_scores = _fit_score_single(mode, Xm[tr], y[tr], bt[tr], Xm[va])
    va_preds = (va_scores >= thr).astype(np.int32)
    res = evaluate_v3_predictions(va_scores, va_preds, y[va], bt[va], langs[va])
    return res["confirm_19"], va_scores, va_preds


def fmt_v3_row(label: str, m: dict[str, Any]) -> str:
    a = m["accs"]
    u = m["aurocs"]
    return (
        f"{label:42s} | 50/50={m['fit50']:.4f} | m5AUC={m['mean5_auroc']:.4f} | "
        f"AUC[w={u['wrong_verse']:.4f} o={u['omit']:.4f} g={u['neighbor_graft']:.4f} n={u['name_number']:.4f} t={u['char_edit']:.4f}] | "
        f"Acc[h={a['human']:.3f} w={a['wrong_verse']:.3f} o={a['omit']:.3f} g={a['neighbor_graft']:.3f} n={a['name_number']:.3f} t={a['char_edit']:.3f}]"
    )


def eval_qe_synth_cv(X: np.ndarray, chrf: np.ndarray, langs: np.ndarray, cols: list[int], mode: str = "lgb"):
    """Strict 5-fold GroupKFold by language regression predicting chrF++ (0..100)."""
    splits = load_language_splits()
    Xm = clean_X(X, cols)
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(chrf), dtype=np.float64)

    for tr, va in gkf.split(Xm, chrf, groups=langs):
        if mode == "ridge":
            reg = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
            reg.fit(Xm[tr], chrf[tr])
            oof[va] = reg.predict(Xm[va])
        elif mode == "lgb":
            reg = lgb.LGBMRegressor(
                n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0,
                random_state=42, verbose=-1, n_jobs=12,
            )
            reg.fit(Xm[tr], chrf[tr])
            oof[va] = reg.predict(Xm[va])
        elif mode == "blend":
            reg1 = lgb.LGBMRegressor(
                n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0,
                random_state=42, verbose=-1, n_jobs=12,
            )
            reg2 = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
            reg1.fit(Xm[tr], chrf[tr])
            reg2.fit(Xm[tr], chrf[tr])
            oof[va] = 0.80 * reg1.predict(Xm[va]) + 0.20 * reg2.predict(Xm[va])
        else:
            raise ValueError(mode)

    def _stats(mask: np.ndarray):
        sp = float(spearmanr(oof[mask], chrf[mask]).statistic)
        pe = float(pearsonr(oof[mask], chrf[mask]).statistic)
        per_l_sp, per_l_pe = [], []
        for code in sorted(set(langs[mask].tolist())):
            lm = mask & (langs == code)
            per_l_sp.append(float(spearmanr(oof[lm], chrf[lm]).statistic))
            per_l_pe.append(float(pearsonr(oof[lm], chrf[lm]).statistic))
        return {
            "pooled_spearman": sp,
            "pooled_pearson": pe,
            "macro_lang_spearman": float(np.mean(per_l_sp)),
            "macro_lang_pearson": float(np.mean(per_l_pe)),
        }

    all_m = np.ones(len(chrf), dtype=bool)
    high_m = np.array([l in splits["high_10"] for l in langs])
    sparse_m = np.array([l in splits["sparse_27"] for l in langs])
    return {"all_37": _stats(all_m), "high_10": _stats(high_m), "sparse_27": _stats(sparse_m)}, oof


def build_traces_eval_dict(
    draft_scores: np.ndarray,
    gold_scores: np.ndarray | None,
    draft_langs: np.ndarray,
    draft_vids: np.ndarray,
    draft_keeps: np.ndarray,
    draft_chrf: np.ndarray,
    gold_langs: np.ndarray,
):
    d_by_l: dict[str, list[dict[str, Any]]] = {}
    for i in range(len(draft_scores)):
        code = str(draft_langs[i])
        d_by_l.setdefault(code, []).append({
            "verse_id": str(draft_vids[i]),
            "keep_fraction": float(draft_keeps[i]),
            "score": float(draft_scores[i]),
            "chrf": float(draft_chrf[i]),
        })
    g_by_l = None
    if gold_scores is not None:
        g_by_l = {}
        for i in range(len(gold_scores)):
            code = str(gold_langs[i])
            g_by_l.setdefault(code, []).append(float(gold_scores[i]))
    return evaluate_traces_scores(d_by_l, g_by_l)


def print_traces_summary(title: str, res: dict[str, Any]):
    m = res["macro"]
    auc_str = f" | GoldAUC={m['draft_vs_gold_auroc']:.4f}" if "draft_vs_gold_auroc" in m else ""
    print(
        f"  {title:42s} | Sp={m['spearman']:+.4f} Pe={m['pearson']:+.4f} "
        f"| Pair={m['pairwise_acc']:.4f} | Bo4Gain={m['rerank_gain_over_rand']:+.2f} "
        f"(Headrm={m['oracle_headroom_pct']:.1f}%){auc_str}"
    )
    for code, v in sorted(res["by_language"].items()):
        a_s = f" GoldAUC={v['draft_vs_gold_auroc']:.4f}" if v["draft_vs_gold_auroc"] is not None else ""
        print(
            f"      [{code}] Sp={v['spearman']:+.4f} Pe={v['pearson']:+.4f} Pair={v['pairwise_acc']:.4f} "
            f"Bo4={v['rerank_chrf']:.2f} (rand={v['random_chrf']:.2f} k100={v['keep100_chrf']:.2f} "
            f"orc={v['oracle_chrf']:.2f} gain={v['rerank_gain_over_rand']:+.2f} hr={v['oracle_headroom_pct']:.1f}%){a_s}"
        )


def main():
    t0 = time.time()
    v3 = np.load(V3_V2, allow_pickle=True)
    keys = list(v3["keys"])
    X_v3, y_v3, bt_v3, langs_v3 = v3["X"], v3["y"], v3["bt"], v3["langs"]
    print(f"Loaded V3-37 v2: X={X_v3.shape}, rel_tensors={v3['rel_tensors'].shape}, n_feats={len(keys)}")

    # =========================================================================
    # SECTION 1: V3-37 STRICT 5-FOLD GROUP CV & CHANNEL ABLATIONS
    # =========================================================================
    print("\n" + "=" * 145)
    print("1. V3-37 STRICT 5-FOLD LANGUAGE-HELD-OUT GROUP CV (Nested OOF Thresholds, ZERO Leakage)")
    print("=" * 145)

    cols_p1 = select_cols(keys, PHASE1_PREFIXES)
    cols_v2_pure = select_cols(keys, PURE_V2_PREFIXES)
    cols_v2_full = select_cols(keys, FULL_V2_PREFIXES)

    res_p1, _, _ = eval_v3_group_cv(X_v3, y_v3, bt_v3, langs_v3, cols_p1, mode="lgb_mc")
    print(fmt_v3_row(f"Phase1 Pure Universal ({len(cols_p1)}f) [LGB]", res_p1["all_37"]))

    # Incremental +1 channel ablations on top of Phase 1 Pure Universal
    add_deltas = {}
    for ch_name, ch_pref in NEW_CHANNELS.items():
        cols_add = select_cols(keys, PHASE1_PREFIXES + ch_pref)
        res_add, _, _ = eval_v3_group_cv(X_v3, y_v3, bt_v3, langs_v3, cols_add, mode="lgb_mc")
        d50 = res_add["all_37"]["fit50"] - res_p1["all_37"]["fit50"]
        dauc = res_add["all_37"]["mean5_auroc"] - res_p1["all_37"]["mean5_auroc"]
        add_deltas[ch_name] = {
            "delta_fit50": d50,
            "delta_mean5_auroc": dauc,
            "metrics": res_add["all_37"],
        }
        print(fmt_v3_row(f"  + {ch_name:9s} ({len(cols_add):3d}f) d50={d50:+.4f} dA={dauc:+.4f}", res_add["all_37"]))

    print("-" * 145)
    v3_models = {}
    for mode, tag in (
        ("lr_mc", f"V2 Pure Universal ({len(cols_v2_pure)}f) [LR-MC]"),
        ("lgb_bin", f"V2 Pure Universal ({len(cols_v2_pure)}f) [LGB-BIN]"),
        ("lgb_mc", f"V2 Pure Universal ({len(cols_v2_pure)}f) [LGB-MC]"),
        ("hgb_mc", f"V2 Pure Universal ({len(cols_v2_pure)}f) [HGB-MC]"),
        ("blend_lgb_lr", f"V2 Pure Universal ({len(cols_v2_pure)}f) [LGB+LR]"),
        ("blend_lgb_hgb_lr", f"V2 Pure Universal ({len(cols_v2_pure)}f) [LGB+HGB+LR]"),
    ):
        res_m, _, _ = eval_v3_group_cv(X_v3, y_v3, bt_v3, langs_v3, cols_v2_pure, mode=mode)
        v3_models[mode] = res_m
        print(fmt_v3_row(tag, res_m["all_37"]))

    # Full (+ Exact Lookup) reference line
    res_full, _, _ = eval_v3_group_cv(X_v3, y_v3, bt_v3, langs_v3, cols_v2_full, mode="blend_lgb_hgb_lr")
    print(fmt_v3_row(f"V2 FULL (+Lookup, {len(cols_v2_full)}f) [LGB+HGB+LR]", res_full["all_37"]))

    # High-10 vs Sparse-27 breakdown for best Pure Universal models
    best_mode = max(("lgb_mc", "hgb_mc", "blend_lgb_lr", "blend_lgb_hgb_lr"), key=lambda m: v3_models[m]["all_37"]["mean5_auroc"])
    print(f"\nHigh-10 vs Sparse-27 Breakdown (Best Pure Universal = {best_mode}):")
    print(fmt_v3_row(f"  ALL-37    [{best_mode}]", v3_models[best_mode]["all_37"]))
    print(fmt_v3_row(f"  HIGH-10   [{best_mode}]", v3_models[best_mode]["high_10"]))
    print(fmt_v3_row(f"  SPARSE-27 [{best_mode}]", v3_models[best_mode]["sparse_27"]))
    print(fmt_v3_row("  ALL-37    [LGB-MC]", v3_models["lgb_mc"]["all_37"]))
    print(fmt_v3_row("  HIGH-10   [LGB-MC]", v3_models["lgb_mc"]["high_10"]))
    print(fmt_v3_row("  SPARSE-27 [LGB-MC]", v3_models["lgb_mc"]["sparse_27"]))

    # Leave-one-channel-out ablation from V2 Pure Universal [LGB-MC]
    print("\nLeave-One-Channel-Out Ablation from V2 Pure Universal [LGB-MC]:")
    base_v2_lgb = v3_models["lgb_mc"]["all_37"]
    loco_deltas = {}
    for ch_name, ch_pref in NEW_CHANNELS.items():
        keep_pref = tuple(p for p in PURE_V2_PREFIXES if p not in ch_pref)
        cols_minus = select_cols(keys, keep_pref)
        res_minus, _, _ = eval_v3_group_cv(X_v3, y_v3, bt_v3, langs_v3, cols_minus, mode="lgb_mc")
        drop50 = base_v2_lgb["fit50"] - res_minus["all_37"]["fit50"]
        drop_auc = base_v2_lgb["mean5_auroc"] - res_minus["all_37"]["mean5_auroc"]
        loco_deltas[ch_name] = {"contrib_fit50": drop50, "contrib_mean5_auroc": drop_auc}
        print(fmt_v3_row(f"  w/o {ch_name:9s} (contrib: 50={drop50:+.4f} A={drop_auc:+.4f})", res_minus["all_37"]))

    # =========================================================================
    # SECTION 2: STRICT V1-18 -> CONFIRM-19 UNSEEN TRANSFER
    # =========================================================================
    print("\n" + "=" * 145)
    print("2. STRICT V1-18 -> CONFIRM-19 UNSEEN LANGUAGES TRANSFER (Nested OOF Thresholds on V1-18 ONLY)")
    print("=" * 145)
    c19_results = {}
    for label, cols, mode in (
        ("Phase1 Pure Universal [LGB-MC]", cols_p1, "lgb_mc"),
        ("V2 Pure Universal [LR-MC]", cols_v2_pure, "lr_mc"),
        ("V2 Pure Universal [LGB-MC]", cols_v2_pure, "lgb_mc"),
        ("V2 Pure Universal [HGB-MC]", cols_v2_pure, "hgb_mc"),
        ("V2 Pure Universal [LGB+LR]", cols_v2_pure, "blend_lgb_lr"),
        ("V2 Pure Universal [LGB+HGB+LR]", cols_v2_pure, "blend_lgb_hgb_lr"),
        ("V2 FULL (+Lookup) [LGB+HGB+LR]", cols_v2_full, "blend_lgb_hgb_lr"),
    ):
        c19_m, _, _ = eval_v3_v1_to_confirm(X_v3, y_v3, bt_v3, langs_v3, cols, mode=mode)
        c19_results[label] = c19_m
        print(fmt_v3_row(label, c19_m))

    # Top-20 feature importances of V2 Pure Universal LGB-MC on V1-18
    splits = load_language_splits()
    tr_v1 = np.array([l in splits["v1_18"] for l in langs_v3])
    clf_imp = _make_v3_clf("lgb_mc")
    clf_imp.fit(
        clean_X(X_v3[tr_v1], cols_v2_pure),
        np.array([BREAK_TO_ID[k] for k in bt_v3[tr_v1]], dtype=np.int32),
        sample_weight=sample_weights_5050(bt_v3[tr_v1]),
    )
    imps = sorted(zip([keys[i] for i in cols_v2_pure], clf_imp.feature_importances_), key=lambda kv: kv[1], reverse=True)
    print("\nTop 20 Feature Importances (V2 Pure Universal LGB-MC trained on V1-18):")
    for k, imp in imps[:20]:
        print(f"  {k:38s}: {imp}")

    # =========================================================================
    # SECTION 3: QE-SYNTH-37 STRICT 5-FOLD GROUP CV REGRESSION (chrF++)
    # =========================================================================
    print("\n" + "=" * 145)
    print("3. QE-SYNTH-37 STRICT 5-FOLD LANGUAGE-HELD-OUT GROUP CV REGRESSION (Predicting chrF++, Pure Universal)")
    print("=" * 145)
    qe = np.load(QE_V2, allow_pickle=True)
    X_qe, chrf_qe, langs_qe = qe["X"], qe["chrf"].astype(np.float64), qe["langs"]
    assert list(qe["keys"]) == keys

    qe_cv_results = {}
    for label, cols, mode in (
        ("Phase1 Pure Universal [LGB-Reg]", cols_p1, "lgb"),
        ("V2 Pure Universal [Ridge]", cols_v2_pure, "ridge"),
        ("V2 Pure Universal [LGB-Reg]", cols_v2_pure, "lgb"),
        ("V2 Pure Universal [LGB+Ridge]", cols_v2_pure, "blend"),
    ):
        qm, _ = eval_qe_synth_cv(X_qe, chrf_qe, langs_qe, cols, mode=mode)
        qe_cv_results[label] = qm
        print(
            f"  {label:36s} | ALL-37 Sp={qm['all_37']['pooled_spearman']:.4f} (mac={qm['all_37']['macro_lang_spearman']:.4f}) "
            f"Pe={qm['all_37']['pooled_pearson']:.4f} | "
            f"H10 Sp={qm['high_10']['pooled_spearman']:.4f} Pe={qm['high_10']['pooled_pearson']:.4f} | "
            f"S27 Sp={qm['sparse_27']['pooled_spearman']:.4f} Pe={qm['sparse_27']['pooled_pearson']:.4f}"
        )

    # =========================================================================
    # SECTION 4: TRACES-3 (low-resource-traces-v1: aii, sus, gun) — ZERO-SHOT!
    # =========================================================================
    print("\n" + "=" * 145)
    print("4. TRACES-3 (low-resource-traces-v1: aii [Syriac], sus [Arabic], gun [Guarani]) — STRICTLY ZERO-SHOT")
    print("=" * 145)
    tr = np.load(TRACES_V2, allow_pickle=True)
    assert list(tr["keys"]) == keys
    fs10_keys = list(tr["fs10_keys"])
    X_td, X_tg = tr["X_drafts"], tr["X_golds"]
    d_langs, d_vids, d_keeps, d_chrf = tr["draft_langs"], tr["draft_verse_ids"], tr["draft_keep_fracs"], tr["draft_chrf"]
    g_langs = tr["gold_langs"]
    F10_d, F10_g = tr["fs10_drafts"], tr["fs10_golds"]

    traces_results = {}

    # (4a) Pure 10-shot parameter-free (ZERO corpus, ZERO training!)
    pf_idx = fs10_keys.index("fs10_param_free_score")
    res_fs10_pf = build_traces_eval_dict(F10_d[:, pf_idx], F10_g[:, pf_idx], d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["fs10_param_free"] = res_fs10_pf
    print_traces_summary("Pure 10-Shot Param-Free (ZERO corpus/ML)", res_fs10_pf)

    # Also check Phase 1 10-shot 5-signal standardized combo vs V2 10-shot standardized combo (for direct comparison)
    v2_fs10_cols = [
        fs10_keys.index(k)
        for k in (
            "fs10_rsa_pearson", "fs10_rsa_mean_tgt", "fs10_skip_pearson", "fs10_skip_mean_tgt",
            "fs10_wrsa_mean_tgt", "fs10_ncd_mean_tgt", "fs10_g3_cov", "fs10_g4_cov",
            "fs10_lex_cov", "fs10_neg_clm_bpc", "fs10_neg_comp_z", "fs10_neg_len_z", "fs10_neg_rep_z",
        )
    ]
    # Standardize using ONLY within-language mean/std of drafts (for direct comparison with Phase 1)
    fs10_std_d = np.zeros(len(d_chrf), dtype=np.float64)
    fs10_std_g = np.zeros(len(g_langs), dtype=np.float64)
    for code in sorted(set(d_langs.tolist())):
        dm = d_langs == code
        gm = g_langs == code
        mu = np.mean(F10_d[dm][:, v2_fs10_cols], axis=0)
        sd = np.std(F10_d[dm][:, v2_fs10_cols], axis=0) + 1e-6
        fs10_std_d[dm] = np.mean((F10_d[dm][:, v2_fs10_cols] - mu) / sd, axis=1)
        fs10_std_g[gm] = np.mean((F10_g[gm][:, v2_fs10_cols] - mu) / sd, axis=1)
    res_fs10_std = build_traces_eval_dict(fs10_std_d, fs10_std_g, d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["fs10_v2_std13"] = res_fs10_std
    print_traces_summary("Pure 10-Shot V2 (13-sig std, ZERO corpus)", res_fs10_std)

    # (4b) Pure corpus-backed algorithmic parameter-free composite (ZERO ML training!)
    # Uses out-of-fold calibrated z_* signals (all already on identical z-score units!)
    corp_sig_weights = [
        ("z_align_sym_idf_sum", +1.0),
        ("z_subalign_sym_idf_sum", +1.0),
        ("z_subalign_src_cov_frac", +0.8),
        ("z_subalign_tgt_cov_frac", +0.8),
        ("z_rsa_fwd_echo_gap", +1.0),
        ("z_rsa_rev_echo_gap", +1.0),
        ("z_skip_rsa_fwd_echo_gap", +1.0),
        ("z_ncd_echo_gap", +1.0),
        ("z_blm_c_bidi_bpc", -0.8),
        ("z_blm_w_bidi_bi_mean", -0.8),
        ("z_align_fwd_miss_subword_max", -0.7),
        ("z_align_rev_foreign_subword_max", -0.7),
        ("z_infill_joint_max", -0.5),
        ("z_swap_joint_max", -0.5),
    ]
    corp_pf_d = np.zeros(len(d_chrf), dtype=np.float64)
    corp_pf_g = np.zeros(len(g_langs), dtype=np.float64)
    for k_name, wt in corp_sig_weights:
        ci = keys.index(k_name)
        corp_pf_d += wt * np.clip(np.nan_to_num(X_td[:, ci], nan=0.0), -10.0, 10.0)
        corp_pf_g += wt * np.clip(np.nan_to_num(X_tg[:, ci], nan=0.0), -10.0, 10.0)
    res_corp_pf = build_traces_eval_dict(corp_pf_d, corp_pf_g, d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["corpus_param_free"] = res_corp_pf
    print_traces_summary("Corpus-Backed Param-Free (ZERO ML)", res_corp_pf)

    # (4c) STRICTLY ZERO-SHOT QE-SYNTH-34 trained regressors (EXCLUDING aii, sus, gun!)
    exclude_3 = {"aii", "sus", "gun"}
    tr_qe34 = np.array([l not in exclude_3 for l in langs_qe])
    assert not any(l in exclude_3 for l in langs_qe[tr_qe34]), "LEAKAGE!"
    X_qe34_p1 = clean_X(X_qe[tr_qe34], cols_p1)
    X_qe34_v2 = clean_X(X_qe[tr_qe34], cols_v2_pure)
    y_qe34 = chrf_qe[tr_qe34]

    X_td_p1, X_tg_p1 = clean_X(X_td, cols_p1), clean_X(X_tg, cols_p1)
    X_td_v2, X_tg_v2 = clean_X(X_td, cols_v2_pure), clean_X(X_tg, cols_v2_pure)

    # Phase 1 baseline QE-SYNTH-34 LGB
    reg_p1 = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0,
        random_state=42, verbose=-1, n_jobs=12,
    )
    reg_p1.fit(X_qe34_p1, y_qe34)
    res_qe34_p1 = build_traces_eval_dict(reg_p1.predict(X_td_p1), reg_p1.predict(X_tg_p1), d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["qe34_phase1_lgb"] = res_qe34_p1
    print_traces_summary("Zero-Shot QE-SYNTH-34 Phase1 [LGB-Reg]", res_qe34_p1)

    # V2 QE-SYNTH-34 LGB, Ridge, and LGB+Ridge
    reg_v2_lgb = lgb.LGBMRegressor(
        n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=40,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=10.0,
        random_state=42, verbose=-1, n_jobs=12,
    )
    reg_v2_lgb.fit(X_qe34_v2, y_qe34)
    pred_d_lgb = reg_v2_lgb.predict(X_td_v2)
    pred_g_lgb = reg_v2_lgb.predict(X_tg_v2)
    res_qe34_lgb = build_traces_eval_dict(pred_d_lgb, pred_g_lgb, d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["qe34_v2_lgb"] = res_qe34_lgb
    print_traces_summary("Zero-Shot QE-SYNTH-34 V2 [LGB-Reg]", res_qe34_lgb)

    reg_v2_ridge = make_pipeline(StandardScaler(), Ridge(alpha=50.0))
    reg_v2_ridge.fit(X_qe34_v2, y_qe34)
    pred_d_r = reg_v2_ridge.predict(X_td_v2)
    pred_g_r = reg_v2_ridge.predict(X_tg_v2)
    res_qe34_ridge = build_traces_eval_dict(pred_d_r, pred_g_r, d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["qe34_v2_ridge"] = res_qe34_ridge
    print_traces_summary("Zero-Shot QE-SYNTH-34 V2 [Ridge]", res_qe34_ridge)

    pred_d_blend = 0.80 * pred_d_lgb + 0.20 * pred_d_r
    pred_g_blend = 0.80 * pred_g_lgb + 0.20 * pred_g_r
    res_qe34_blend = build_traces_eval_dict(pred_d_blend, pred_g_blend, d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["qe34_v2_blend"] = res_qe34_blend
    print_traces_summary("Zero-Shot QE-SYNTH-34 V2 [LGB+Ridge]", res_qe34_blend)

    # (4d) STRICTLY ZERO-SHOT V3-34 anomaly detector (EXCLUDING aii, sus, gun!)
    tr_v3_34 = np.array([l not in exclude_3 for l in langs_v3])
    assert not any(l in exclude_3 for l in langs_v3[tr_v3_34]), "LEAKAGE!"
    anom_d = _fit_score_single("blend_lgb_hgb_lr", clean_X(X_v3[tr_v3_34], cols_v2_pure), y_v3[tr_v3_34], bt_v3[tr_v3_34], X_td_v2)
    anom_g = _fit_score_single("blend_lgb_hgb_lr", clean_X(X_v3[tr_v3_34], cols_v2_pure), y_v3[tr_v3_34], bt_v3[tr_v3_34], X_tg_v2)
    # Higher = better quality = -anomaly_score
    res_v3_34 = build_traces_eval_dict(-anom_d, -anom_g, d_langs, d_vids, d_keeps, d_chrf, g_langs)
    traces_results["v3_34_v2_detector"] = res_v3_34
    print_traces_summary("Zero-Shot V3-34 V2 Detector (-anom)", res_v3_34)

    # =========================================================================
    # SECTION 5: LOG VERIFIED RUNS TO experiments_anomaly/ledger.jsonl
    # =========================================================================
    log_experiment({
        "track": "track1_v2_algorithmic",
        "experiment": "v3_37_pure_universal_v2",
        "n_features": len(cols_v2_pure),
        "v3_cv_lgb_mc": v3_models["lgb_mc"],
        "v3_cv_best_mode": best_mode,
        "v3_cv_best": v3_models[best_mode],
        "v3_cv_full_lookup": res_full["all_37"],
        "v3_cv_phase1_ref": res_p1["all_37"],
        "channel_add_deltas": {k: {"d_fit50": v["delta_fit50"], "d_m5auc": v["delta_mean5_auroc"]} for k, v in add_deltas.items()},
        "channel_loco_deltas": loco_deltas,
        "confirm19": {k: {"fit50": v["fit50"], "mean5_auroc": v["mean5_auroc"], "accs": v["accs"], "aurocs": v["aurocs"]} for k, v in c19_results.items()},
    })
    log_experiment({
        "track": "track1_v2_algorithmic",
        "experiment": "qe_synth_37_and_traces_3_v2",
        "qe_synth_37_cv": qe_cv_results,
        "traces_3": {k: v["macro"] for k, v in traces_results.items()},
        "traces_3_by_lang": {k: v["by_language"] for k, v in traces_results.items()},
    })
    print(f"\nLogged verified Track 1 v2 results to experiments_anomaly/ledger.jsonl! Total eval time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
