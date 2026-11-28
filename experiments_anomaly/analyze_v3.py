"""Deep per-corruption AUROC, calibrated 50/50 evaluation, and 6-class specialist analysis on v3_features.npz."""
from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CACHE_PATH = Path("experiments_anomaly/v3_features.npz")
BREAK_ORDER = ("human", "wrong_verse", "omit", "neighbor_graft", "name_number", "char_edit")
BREAK_TO_ID = {k: i for i, k in enumerate(BREAK_ORDER)}


def select_cols(keys: list[str], prefixes: tuple[str, ...]) -> list[int]:
    idx = []
    for i, k in enumerate(keys):
        base = k[2:] if k.startswith("z_") else k
        if any(base.startswith(p) for p in prefixes):
            idx.append(i)
    return idx


def per_type_aurocs(scores: np.ndarray, bt: np.ndarray) -> dict[str, float]:
    h = bt == "human"
    out = {}
    for k in BREAK_ORDER[1:]:
        m = h | (bt == k)
        yk = (bt[m] == k).astype(np.int32)
        out[k] = float(roc_auc_score(yk, scores[m]))
    out["mean5"] = float(np.mean(list(out.values())))
    return out


def eval_at_threshold(scores: np.ndarray, y: np.ndarray, bt: np.ndarray, thr: float):
    preds = (scores >= thr).astype(np.int32)
    accs = {k: float(np.mean(preds[bt == k] == y[bt == k])) for k in BREAK_ORDER}
    fit50 = 0.5 * (accs["human"] + sum(accs[k] for k in BREAK_ORDER[1:]) / 5.0)
    fit6 = sum(accs.values()) / 6.0
    return fit50, fit6, accs


def find_thr_for_fit50(scores: np.ndarray, y: np.ndarray, bt: np.ndarray, min_human: float = 0.0) -> float:
    qs = np.unique(np.quantile(scores, np.linspace(0.01, 0.99, 199)))
    best_thr, best_val = 0.5, -1.0
    for thr in qs:
        fit50, _, accs = eval_at_threshold(scores, y, bt, float(thr))
        if accs["human"] < min_human:
            continue
        if fit50 > best_val:
            best_val = fit50
            best_thr = float(thr)
    return best_thr


def fit_predict_oof(X, y, bt, langs, cols, mode="multiclass_lgb"):
    """Strict 5-fold GroupKFold by language; threshold calibrated via inner OOF (zero leakage!)."""
    X_sub = np.nan_to_num(X[:, cols], nan=0.0, posinf=15.0, neginf=-15.0)
    gkf = GroupKFold(n_splits=5)
    oof_score = np.zeros(len(y), dtype=np.float64)
    oof_pred_50 = np.zeros(len(y), dtype=np.int32)
    oof_pred_h88 = np.zeros(len(y), dtype=np.int32)
    y_mc = np.array([BREAK_TO_ID[k] for k in bt], dtype=np.int32)

    def make_clf():
        if mode == "binary_lgb":
            return lgb.LGBMClassifier(
                n_estimators=250, learning_rate=0.03, num_leaves=23, min_child_samples=50,
                subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=10.0,
                random_state=42, verbose=-1, n_jobs=8,
            )
        if mode == "multiclass_lgb":
            return lgb.LGBMClassifier(
                objective="multiclass", num_class=6,
                n_estimators=300, learning_rate=0.03, num_leaves=23, min_child_samples=40,
                subsample=0.8, colsample_bytree=0.75, reg_alpha=2.0, reg_lambda=10.0,
                random_state=42, verbose=-1, n_jobs=8,
            )
        if mode == "multiclass_lr":
            return make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=600))
        if mode == "multiclass_mlp":
            return make_pipeline(
                StandardScaler(),
                MLPClassifier(hidden_layer_sizes=(128, 64), alpha=1e-2, max_iter=80, early_stopping=True, random_state=42),
            )
        raise ValueError(mode)

    def sample_weights(bt_arr):
        w = np.ones(len(bt_arr), dtype=np.float64)
        for k in BREAK_ORDER:
            c = int(np.sum(bt_arr == k))
            if c > 0:
                w[bt_arr == k] = (0.5 / c) if k == "human" else (0.1 / c)
        return w * (len(bt_arr) / np.sum(w))

    def score_from_clf(clf, Xm):
        if mode.startswith("multiclass"):
            probs = clf.predict_proba(Xm)
            # Anomaly score = 1 - P(human)
            return 1.0 - probs[:, 0]
        return clf.predict_proba(Xm)[:, 1]

    for tr, va in gkf.split(X_sub, y, groups=langs):
        # Inner 3-fold GroupKFold inside tr ONLY to calibrate out-of-sample thresholds cleanly!
        inner_gkf = GroupKFold(n_splits=3)
        inner_scores = np.zeros(len(tr), dtype=np.float64)
        for itr, iva in inner_gkf.split(X_sub[tr], y[tr], groups=langs[tr]):
            ic = make_clf()
            wt = sample_weights(bt[tr[itr]])
            yt = y_mc[tr[itr]] if mode.startswith("multiclass") else y[tr[itr]]
            if mode == "multiclass_lr":
                ic.fit(X_sub[tr[itr]], yt, logisticregression__sample_weight=wt)
            elif mode == "multiclass_mlp":
                ic.fit(X_sub[tr[itr]], yt)
            else:
                ic.fit(X_sub[tr[itr]], yt, sample_weight=wt)
            inner_scores[iva] = score_from_clf(ic, X_sub[tr[iva]])

        thr_50 = find_thr_for_fit50(inner_scores, y[tr], bt[tr], min_human=0.0)
        thr_h88 = find_thr_for_fit50(inner_scores, y[tr], bt[tr], min_human=0.88)

        clf = make_clf()
        wt = sample_weights(bt[tr])
        yt = y_mc[tr] if mode.startswith("multiclass") else y[tr]
        if mode == "multiclass_lr":
            clf.fit(X_sub[tr], yt, logisticregression__sample_weight=wt)
        elif mode == "multiclass_mlp":
            clf.fit(X_sub[tr], yt)
        else:
            clf.fit(X_sub[tr], yt, sample_weight=wt)
        s_va = score_from_clf(clf, X_sub[va])
        oof_score[va] = s_va
        oof_pred_50[va] = (s_va >= thr_50).astype(np.int32)
        oof_pred_h88[va] = (s_va >= thr_h88).astype(np.int32)

    return oof_score, oof_pred_50, oof_pred_h88


def summarize_preds(name, scores, preds, y, bt):
    accs = {k: float(np.mean(preds[bt == k] == y[bt == k])) for k in BREAK_ORDER}
    fit50 = 0.5 * (accs["human"] + sum(accs[k] for k in BREAK_ORDER[1:]) / 5.0)
    fit6 = sum(accs.values()) / 6.0
    aucs = per_type_aurocs(scores, bt)
    print(
        f"{name:40s} | 50/50={fit50:.4f} | meanAUC={aucs['mean5']:.4f} | "
        f"hum={accs['human']:.3f} wrg={accs['wrong_verse']:.3f} omt={accs['omit']:.3f} "
        f"grf={accs['neighbor_graft']:.3f} nam={accs['name_number']:.3f} typ={accs['char_edit']:.3f}"
    )
    return fit50, aucs


def main():
    d = np.load(CACHE_PATH, allow_pickle=True)
    keys, X, y, bt, langs = list(d["keys"]), d["X"], d["y"], d["bt"], d["langs"]

    groups = [
        ("0. Structural/Length only", ("struct_",)),
        ("1. Fixed Compression + NCD only", ("comp_", "ncd_")),
        ("2. Active-Anchor RSA only", ("rsa_",)),
        ("3. Target Word+Char LM only", ("lm_",)),
        ("4. Bayesian Edit-1 Typo only", ("typo_",)),
        ("5. Bidirectional Alignment only", ("align_",)),
        ("6. PURE UNIVERSAL (No Lookup)", ("struct_", "comp_", "ncd_", "rsa_", "lm_", "typo_", "align_")),
        ("7. FULL (+ Exact Lookup)", ("struct_", "comp_", "ncd_", "rsa_", "lm_", "typo_", "align_", "lookup_")),
    ]

    print("=" * 124)
    print("PER-CHANNEL STRICT ZERO-SHOT LANGUAGE-HELD-OUT (5-FOLD GROUP CV, 37 LANGS) — 6-CLASS SPECIALIST LGB")
    print("Baseline l0003.py: ALL-37 50/50=0.7446 | hum=0.878 wrg=1.000 omt=0.476 grf=0.381 nam=0.542 typ=0.655")
    print("=" * 124)
    auc_rows = []
    for name, pref in groups:
        cols = select_cols(keys, pref)
        scores, pred50, pred88 = fit_predict_oof(X, y, bt, langs, cols, mode="multiclass_lgb")
        _, aucs = summarize_preds(f"{name} [opt50]", scores, pred50, y, bt)
        if name.startswith(("6.", "7.")):
            summarize_preds(f"{name} [hum>=.88]", scores, pred88, y, bt)
        auc_rows.append((name, aucs))

    print("\n" + "=" * 108)
    print("PER-CORRUPTION THRESHOLD-FREE AUROC (human vs each wreck type, strictly held-out unseen languages!)")
    print("=" * 108)
    for name, a in auc_rows:
        print(
            f"{name:38s} | mean5={a['mean5']:.4f} | "
            f"wrong={a['wrong_verse']:.4f} omit={a['omit']:.4f} graft={a['neighbor_graft']:.4f} "
            f"name={a['name_number']:.4f} typo={a['char_edit']:.4f}"
        )

    print("\n" + "=" * 124)
    print("MODEL FAMILY COMPARISON ON PURE UNIVERSAL FEATURES (No Exact Lookup — 37 Unseen Languages 5-Fold Group CV)")
    print("=" * 124)
    pure_cols = select_cols(keys, ("struct_", "comp_", "ncd_", "rsa_", "lm_", "typo_", "align_"))
    for mk in ("multiclass_lr", "multiclass_mlp", "binary_lgb", "multiclass_lgb"):
        scores, pred50, pred88 = fit_predict_oof(X, y, bt, langs, pure_cols, mode=mk)
        summarize_preds(f"PURE UNIVERSAL [{mk}] opt50", scores, pred50, y, bt)
        summarize_preds(f"PURE UNIVERSAL [{mk}] hum>=.88", scores, pred88, y, bt)

    # Strict V1-18 -> CONFIRM-19 transfer with nested OOF threshold
    v1_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-v1/data/languages.json").read_text())["languages"]}
    confirm_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-confirm-v1/data/languages.json").read_text())["languages"]}
    tr_m = np.array([l in v1_langs for l in langs])
    va_m = np.array([l in confirm_langs for l in langs])
    print("\n" + "=" * 124)
    print("STRICT V1-18 -> CONFIRM-19 UNSEEN LANGUAGES (l0003.py: 50/50=0.7256 | hum=0.855 wrg=1.000 omt=0.426 grf=0.357 nam=0.537 typ=0.662)")
    print("=" * 124)
    for tag, pref in [
        ("PURE UNIVERSAL (No Lookup)", ("struct_", "comp_", "ncd_", "rsa_", "lm_", "typo_", "align_")),
        ("FULL (+ Exact Lookup)", ("struct_", "comp_", "ncd_", "rsa_", "lm_", "typo_", "align_", "lookup_")),
    ]:
        cols = select_cols(keys, pref)
        X_sub = np.nan_to_num(X[:, cols], nan=0.0, posinf=15.0, neginf=-15.0)
        y_mc = np.array([BREAK_TO_ID[k] for k in bt], dtype=np.int32)
        # Inner OOF threshold on V1-18
        inner_gkf = GroupKFold(n_splits=3)
        tr_idx = np.where(tr_m)[0]
        inner_scores = np.zeros(len(tr_idx))
        for itr, iva in inner_gkf.split(X_sub[tr_idx], y[tr_idx], groups=langs[tr_idx]):
            w = np.ones(len(itr))
            for k in BREAK_ORDER:
                c = int(np.sum(bt[tr_idx[itr]] == k))
                if c > 0:
                    w[bt[tr_idx[itr]] == k] = (0.5 / c) if k == "human" else (0.1 / c)
            w *= len(itr) / np.sum(w)
            ic = lgb.LGBMClassifier(
                objective="multiclass", num_class=6, n_estimators=300, learning_rate=0.03,
                num_leaves=23, min_child_samples=40, subsample=0.8, colsample_bytree=0.75,
                reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=8,
            )
            ic.fit(X_sub[tr_idx[itr]], y_mc[tr_idx[itr]], sample_weight=w)
            inner_scores[iva] = 1.0 - ic.predict_proba(X_sub[tr_idx[iva]])[:, 0]
        thr50 = find_thr_for_fit50(inner_scores, y[tr_idx], bt[tr_idx], min_human=0.0)
        thr86 = find_thr_for_fit50(inner_scores, y[tr_idx], bt[tr_idx], min_human=0.86)

        w = np.ones(len(tr_idx))
        for k in BREAK_ORDER:
            c = int(np.sum(bt[tr_idx] == k))
            if c > 0:
                w[bt[tr_idx] == k] = (0.5 / c) if k == "human" else (0.1 / c)
        w *= len(tr_idx) / np.sum(w)
        clf = lgb.LGBMClassifier(
            objective="multiclass", num_class=6, n_estimators=300, learning_rate=0.03,
            num_leaves=23, min_child_samples=40, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=8,
        )
        clf.fit(X_sub[tr_idx], y_mc[tr_idx], sample_weight=w)
        s_va = 1.0 - clf.predict_proba(X_sub[va_m])[:, 0]
        summarize_preds(f"{tag} [opt50]", s_va, (s_va >= thr50).astype(int), y[va_m], bt[va_m])
        summarize_preds(f"{tag} [hum>=.86]", s_va, (s_va >= thr86).astype(int), y[va_m], bt[va_m])


if __name__ == "__main__":
    main()
