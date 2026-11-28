"""Track 3 Stage 1: RelationalGeometryTransformer (RGT) + 4-Family Universal Ensemble on V3-37 & V1->CONFIRM-19.

Strictly leak-free:
  - 5-fold GroupKFold by language (exact same held-out languages for V3 and QE-SYNTH!)
  - Strict V1-18 -> CONFIRM-19 transfer
  - All scalers, meta-stacker blend weights, 5-class anomaly weights, and opt50/h90 thresholds
    fitted STRICTLY via nested 3-fold inner GroupKFold inside each outer training fold!
  - Zero raw text tokens, zero pretrained weights, zero exact lookup for all Pure Universal models.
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
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT_EXP = Path(__file__).resolve().parent.parent
MODELS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_EXP))
sys.path.insert(0, str(MODELS_DIR))

from eval_v2 import find_thr_fit50, sample_weights_5050
from harness import (
    BREAK_ORDER,
    BREAK_TO_ID,
    EXP_DIR,
    evaluate_v3_predictions,
    load_language_splits,
    log_experiment,
)
from rgt_model import (
    FeaturePreprocessor,
    RGTTrainConfig,
    augment_rel_tensors,
    set_seed,
    train_and_predict_rgt_bag,
)


def load_all_v3_and_qe():
    v2 = np.load(EXP_DIR / "v3_features_v2.npz", allow_pickle=True)
    nc = np.load(EXP_DIR / "neural_corpus" / "v3_neural_corpus.npz", allow_pickle=True)
    q2 = np.load(EXP_DIR / "qe_synth_v2.npz", allow_pickle=True)
    qn = np.load(EXP_DIR / "neural_corpus" / "qe_synth_neural_corpus.npz", allow_pickle=True)
    bl = np.load(EXP_DIR / "baselines" / "v3_baselines.npz", allow_pickle=True)

    assert np.array_equal(v2["langs"], nc["langs"]) and np.array_equal(v2["bt"], nc["bt"]) and np.array_equal(v2["y"], nc["y"])
    assert np.array_equal(v2["langs"], bl["langs"]) and np.array_equal(v2["bt"], bl["bt"]) and np.array_equal(v2["y"], bl["y"])
    assert np.array_equal(q2["langs"], qn["langs"]) and np.allclose(q2["chrf"], qn["chrf"])

    v2_keys = [str(k) for k in v2["keys"]]
    nc_keys = [str(k) for k in nc["keys"]]
    pure_v2_cols = [i for i, k in enumerate(v2_keys) if "lookup" not in k]
    lookup_cols = [i for i, k in enumerate(v2_keys) if "lookup" in k]
    assert len(pure_v2_cols) == 343 and len(lookup_cols) == 2

    pure_keys = [v2_keys[i] for i in pure_v2_cols] + nc_keys
    assert len(pure_keys) == 483

    X_v3_pure = np.concatenate([v2["X"][:, pure_v2_cols], nc["X"]], axis=1).astype(np.float32)
    X_qe_pure = np.concatenate([q2["X"][:, pure_v2_cols], qn["X"]], axis=1).astype(np.float32)
    X_v3_lookup = v2["X"][:, lookup_cols].astype(np.float32)

    bl_cols = [
        "labse_raw_q", "labse_anom_raw", "labse_anom_z",
        "bge_m3_raw_q", "bge_m3_anom_raw", "bge_m3_anom_z",
        "comet_qe_raw_q", "comet_qe_anom_raw", "comet_qe_anom_z",
    ]
    X_v3_bl = np.column_stack([bl[c] for c in bl_cols]).astype(np.float32)

    rel_v3 = augment_rel_tensors(v2["rel_tensors"])
    rel_qe = augment_rel_tensors(q2["rel_tensors"])

    y_v3 = v2["y"].astype(np.int32)
    bt_v3 = v2["bt"]
    langs_v3 = v2["langs"]
    y_mc_v3 = np.array([BREAK_TO_ID[k] for k in bt_v3], dtype=np.int32)

    chrf_qe = q2["chrf"].astype(np.float32)
    langs_qe = q2["langs"]

    return {
        "pure_keys": pure_keys,
        "pure_v2_cols": pure_v2_cols,
        "X_v3_pure": X_v3_pure,
        "X_qe_pure": X_qe_pure,
        "X_v3_full_lookup": np.concatenate([X_v3_pure, X_v3_lookup], axis=1),
        "X_v3_hybrid_bl": np.concatenate([X_v3_pure, X_v3_bl], axis=1),
        "rel_v3": rel_v3,
        "rel_qe": rel_qe,
        "y_v3": y_v3,
        "y_mc_v3": y_mc_v3,
        "bt_v3": bt_v3,
        "langs_v3": langs_v3,
        "chrf_qe": chrf_qe,
        "langs_qe": langs_qe,
    }


def get_canonical_folds(X_v3: np.ndarray, y_v3: np.ndarray, langs_v3: np.ndarray, n_splits: int = 5):
    gkf = GroupKFold(n_splits=n_splits)
    folds = []
    for tr, va in gkf.split(X_v3, y_v3, groups=langs_v3):
        val_langs = set(langs_v3[va])
        assert len(val_langs.intersection(set(langs_v3[tr]))) == 0
        folds.append((tr, va, val_langs))
    return folds


def _clean_tab(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X.astype(np.float32), nan=0.0, posinf=15.0, neginf=-15.0)


def fit_predict_lgb(
    X_tr: np.ndarray, y_mc_tr: np.ndarray, y_bin_tr: np.ndarray, w_tr: np.ndarray,
    X_evals: list[np.ndarray], seeds: tuple[int, ...] = (42, 137), n_est: int = 450,
    return_models: bool = False,
):
    Xtr = _clean_tab(X_tr)
    Xevs = [_clean_tab(x) for x in X_evals]
    pmc_agg = [np.zeros((len(x), 6), dtype=np.float64) for x in Xevs]
    pbin_agg = [np.zeros(len(x), dtype=np.float64) for x in Xevs]
    models = [] if return_models else None

    lr = 0.025 if n_est >= 350 else 0.04
    for sd in seeds:
        clf_mc = lgb.LGBMClassifier(
            objective="multiclass", num_class=6,
            n_estimators=n_est, learning_rate=lr,
            num_leaves=23, min_child_samples=40,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=2.0, reg_lambda=12.0,
            random_state=sd, verbose=-1, n_jobs=12,
        )
        clf_mc.fit(Xtr, y_mc_tr, sample_weight=w_tr)

        clf_bin = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=n_est, learning_rate=lr,
            num_leaves=23, min_child_samples=45,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.55,
            reg_alpha=2.0, reg_lambda=12.0,
            random_state=sd + 7, verbose=-1, n_jobs=12,
        )
        clf_bin.fit(Xtr, y_bin_tr, sample_weight=w_tr)

        for k, xe in enumerate(Xevs):
            pmc_agg[k] += clf_mc.predict_proba(xe)
            pbin_agg[k] += clf_bin.predict_proba(xe)[:, 1]
        if return_models and models is not None:
            models.append((clf_mc, clf_bin))

    n_s = float(len(seeds))
    return [(a / n_s, b / n_s) for a, b in zip(pmc_agg, pbin_agg)], models


def fit_predict_catboost(
    X_tr: np.ndarray, y_mc_tr: np.ndarray, y_bin_tr: np.ndarray, w_tr: np.ndarray,
    X_evals: list[np.ndarray], seeds: tuple[int, ...] = (42, 137), iters: int = 800,
    return_models: bool = False,
):
    Xtr = _clean_tab(X_tr)
    Xevs = [_clean_tab(x) for x in X_evals]
    pmc_agg = [np.zeros((len(x), 6), dtype=np.float64) for x in Xevs]
    pbin_agg = [np.zeros(len(x), dtype=np.float64) for x in Xevs]
    models = [] if return_models else None

    lr = 0.04 if iters >= 600 else 0.06
    for sd in seeds:
        cb_mc = CatBoostClassifier(
            loss_function="MultiClass", iterations=iters, depth=6,
            learning_rate=lr, l2_leaf_reg=8.0,
            random_seed=sd, task_type="GPU", verbose=0,
        )
        cb_mc.fit(Xtr, y_mc_tr, sample_weight=w_tr)

        cb_bin = CatBoostClassifier(
            loss_function="Logloss", iterations=iters, depth=6,
            learning_rate=lr, l2_leaf_reg=8.0,
            random_seed=sd + 7, task_type="GPU", verbose=0,
        )
        cb_bin.fit(Xtr, y_bin_tr, sample_weight=w_tr)

        for k, xe in enumerate(Xevs):
            pmc_agg[k] += cb_mc.predict_proba(xe)
            pbin_agg[k] += cb_bin.predict_proba(xe)[:, 1]
        if return_models and models is not None:
            models.append((cb_mc, cb_bin))

    n_s = float(len(seeds))
    return [(a / n_s, b / n_s) for a, b in zip(pmc_agg, pbin_agg)], models


class CalibratedRegMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 192, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.head_mc = nn.Linear(hidden, 6)
        self.head_bin = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor):
        if self.training:
            x = x + torch.randn_like(x) * 0.08
        h = self.net(x)
        return self.head_mc(h), self.head_bin(h).squeeze(-1)


def fit_predict_linmlp(
    X_tr: np.ndarray, y_mc_tr: np.ndarray, y_bin_tr: np.ndarray, w_tr: np.ndarray,
    X_evals: list[np.ndarray], seeds: tuple[int, ...] = (42, 137),
    return_models: bool = False,
):
    prep = FeaturePreprocessor(clip_val=10.0)
    Xtr_s = prep.fit_transform(X_tr)
    Xevs_s = [prep.transform(x) for x in X_evals]

    lr_mc = LogisticRegression(C=0.06, max_iter=600)
    lr_mc.fit(Xtr_s, y_mc_tr, sample_weight=w_tr)
    lr_bin = LogisticRegression(C=0.06, max_iter=600)
    lr_bin.fit(Xtr_s, y_bin_tr, sample_weight=w_tr)

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tx = torch.from_numpy(Xtr_s).to(dev)
    tymc = torch.from_numpy(y_mc_tr.astype(np.int64)).to(dev)
    tybin = torch.from_numpy(y_bin_tr.astype(np.float32)).to(dev)
    tw = torch.from_numpy(w_tr.astype(np.float32)).to(dev)

    mlp_mc_agg = [np.zeros((len(x), 6), dtype=np.float64) for x in Xevs_s]
    mlp_bin_agg = [np.zeros(len(x), dtype=np.float64) for x in Xevs_s]
    mlp_states = [] if return_models else None

    N = len(Xtr_s)
    bs = 256
    for sd in seeds:
        set_seed(sd)
        m = CalibratedRegMLP(Xtr_s.shape[1], hidden=192, dropout=0.35).to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=18, eta_min=2e-5)
        for _ in range(18):
            m.train()
            perm = torch.randperm(N, device=dev)
            for i in range(0, N, bs):
                idx = perm[i : i + bs]
                lmc, lbin = m(tx[idx])
                loss_mc = (F.cross_entropy(lmc, tymc[idx], reduction="none", label_smoothing=0.02) * tw[idx]).sum() / (tw[idx].sum() + 1e-8)
                loss_bin = (F.binary_cross_entropy_with_logits(lbin, tybin[idx], reduction="none") * tw[idx]).sum() / (tw[idx].sum() + 1e-8)
                loss = loss_mc + 0.45 * loss_bin
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            for k, xe in enumerate(Xevs_s):
                lmc, lbin = m(torch.from_numpy(xe).to(dev))
                mlp_mc_agg[k] += F.softmax(lmc, dim=-1).cpu().numpy()
                mlp_bin_agg[k] += torch.sigmoid(lbin).cpu().numpy()
        if return_models and mlp_states is not None:
            mlp_states.append({k: v.cpu() for k, v in m.state_dict().items()})
        del m

    n_s = float(len(seeds))
    out = []
    for k, xe in enumerate(Xevs_s):
        pmc = 0.50 * lr_mc.predict_proba(xe) + 0.50 * (mlp_mc_agg[k] / n_s)
        pbin = 0.50 * lr_bin.predict_proba(xe)[:, 1] + 0.50 * (mlp_bin_agg[k] / n_s)
        out.append((pmc, pbin))

    saved = {"prep": prep.state_dict(), "lr_mc": lr_mc, "lr_bin": lr_bin, "mlp_states": mlp_states} if return_models else None
    return out, saved


def _softmax_simplex(z: np.ndarray) -> np.ndarray:
    e = np.exp(z - np.max(z))
    return e / np.sum(e)


def _balanced_mean5_auroc(scores: np.ndarray, bt: np.ndarray) -> float:
    h = bt == "human"
    aucs = []
    for k in BREAK_ORDER[1:]:
        m = h | (bt == k)
        aucs.append(roc_auc_score((bt[m] == k).astype(np.int32), scores[m]))
    return float(np.mean(aucs))


def find_thr_h90(scores: np.ndarray, bt: np.ndarray) -> float:
    h_scores = scores[bt == "human"]
    return float(np.quantile(h_scores, 0.90))


def compute_family_score(pmc: np.ndarray, pbin: np.ndarray, w_bin: float = 0.50) -> np.ndarray:
    p_anom_mc = np.clip(1.0 - pmc[:, 0], 1e-6, 1.0 - 1e-6)
    p_b = np.clip(pbin, 1e-6, 1.0 - 1e-6)
    l_mc = np.log(p_anom_mc / (1.0 - p_anom_mc))
    l_b = np.log(p_b / (1.0 - p_b))
    z = (1.0 - w_bin) * l_mc + w_bin * l_b
    return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))


def fit_meta_stacker(
    fam_pmc: list[np.ndarray],
    fam_pbin: list[np.ndarray],
    y_mc: np.ndarray,
    y_bin: np.ndarray,
    bt: np.ndarray,
    w_5050: np.ndarray,
) -> dict[str, Any]:
    n_fam = len(fam_pmc)
    prior_f = np.ones(n_fam, dtype=np.float64) / n_fam

    def loss_mc_blend(z):
        a = _softmax_simplex(z)
        P = sum(a[i] * fam_pmc[i] for i in range(n_fam))
        p_true = np.clip(P[np.arange(len(y_mc)), y_mc], 1e-7, 1.0)
        nll = -np.sum(w_5050 * np.log(p_true)) / np.sum(w_5050)
        reg = 0.05 * np.sum((a - prior_f) ** 2)
        return float(nll + reg)

    res_mc = minimize(loss_mc_blend, np.zeros(n_fam), method="BFGS")
    alpha_mc = _softmax_simplex(res_mc.x)

    def loss_bin_blend(z):
        a = _softmax_simplex(z)
        p = np.clip(sum(a[i] * fam_pbin[i] for i in range(n_fam)), 1e-7, 1.0 - 1e-7)
        bce = -np.sum(w_5050 * (y_bin * np.log(p) + (1.0 - y_bin) * np.log(1.0 - p))) / np.sum(w_5050)
        reg = 0.05 * np.sum((a - prior_f) ** 2)
        return float(bce + reg)

    res_bin = minimize(loss_bin_blend, np.zeros(n_fam), method="BFGS")
    alpha_bin = _softmax_simplex(res_bin.x)

    P_blend = sum(alpha_mc[i] * fam_pmc[i] for i in range(n_fam))
    b_blend = sum(alpha_bin[i] * fam_pbin[i] for i in range(n_fam))

    w0 = np.array([0.12, 0.12, 0.12, 0.12, 0.12, 0.40], dtype=np.float64)
    P_corrupt = P_blend[:, 1:6]

    def _score_from_w(w6: np.ndarray, P5: np.ndarray, b: np.ndarray) -> np.ndarray:
        w_sum5 = float(np.sum(w6[:5]))
        num = P5 @ w6[:5]
        p_h = np.clip(1.0 - np.sum(P5, axis=1), 1e-6, 1.0)
        p_wmc = num / np.maximum(1e-7, num + (w_sum5 / 5.0) * p_h)
        return (1.0 - w6[5]) * p_wmc + w6[5] * b

    def obj_w(z):
        w6 = _softmax_simplex(z)
        sc = _score_from_w(w6, P_corrupt, b_blend)
        auc = _balanced_mean5_auroc(sc, bt)
        reg = 0.04 * np.sum((w6 - w0) ** 2)
        return float(-auc + reg)

    res_w = minimize(obj_w, np.log(w0), method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e-5})
    w6_opt = _softmax_simplex(res_w.x)

    sc_inner = _score_from_w(w6_opt, P_corrupt, b_blend)
    thr_opt50 = find_thr_fit50(sc_inner, y_bin, bt)
    thr_h90 = find_thr_h90(sc_inner, bt)

    return {
        "alpha_mc": alpha_mc,
        "alpha_bin": alpha_bin,
        "w6_opt": w6_opt,
        "thr_opt50": thr_opt50,
        "thr_h90": thr_h90,
        "inner_m5auc": _balanced_mean5_auroc(sc_inner, bt),
    }


def apply_meta_stacker(
    meta: dict[str, Any],
    fam_pmc: list[np.ndarray],
    fam_pbin: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    P_blend = sum(meta["alpha_mc"][i] * fam_pmc[i] for i in range(len(fam_pmc)))
    b_blend = sum(meta["alpha_bin"][i] * fam_pbin[i] for i in range(len(fam_pbin)))
    w6 = meta["w6_opt"]
    P5 = P_blend[:, 1:6]
    w_sum5 = float(np.sum(w6[:5]))
    num = P5 @ w6[:5]
    p_h = np.clip(1.0 - np.sum(P5, axis=1), 1e-6, 1.0)
    p_wmc = num / np.maximum(1e-7, num + (w_sum5 / 5.0) * p_h)
    sc = (1.0 - w6[5]) * p_wmc + w6[5] * b_blend
    return sc, P_blend, b_blend


def fmt_row(label: str, res: dict[str, Any]) -> str:
    a, h, s, c = res["all_37"], res["high_10"], res["sparse_27"], res["confirm_19"]
    return (
        f"{label:38s} | "
        f"ALL37 {a['fit50']:.4f}/{a['fit6']:.4f}/{a['mean5_auroc']:.4f} | "
        f"H10 {h['fit50']:.4f}/{h['mean5_auroc']:.4f} | "
        f"SP27 {s['fit50']:.4f}/{s['mean5_auroc']:.4f} | "
        f"C19 {c['fit50']:.4f}/{c['mean5_auroc']:.4f}"
    )


def fmt_breaks(label: str, sub: dict[str, Any]) -> str:
    acc_s = " ".join(f"{k[:5]}={sub['accs'][k]:.4f}" for k in BREAK_ORDER)
    auc_s = " ".join(f"{k[:5]}={sub['aurocs'][k]:.4f}" for k in BREAK_ORDER[1:])
    return f"  {label:24s} ACC: [{acc_s}]\n  {'':24s} AUC: [{auc_s}]"


def run_all():
    t_global = time.time()
    data = load_all_v3_and_qe()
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

    N_v3 = len(y_v3)
    N_qe = len(chrf_qe)
    folds = get_canonical_folds(X_v3, y_v3, langs_v3, n_splits=5)

    print(f"Loaded V3={X_v3.shape}, QE={X_qe.shape}, rel_v3={rel_v3.shape}, rel_qe={rel_qe.shape}", flush=True)
    for fi, (_, _, vl) in enumerate(folds):
        print(f"  Fold {fi} ({len(vl)} langs): {sorted(vl)}", flush=True)

    cfg_rgt_outer = RGTTrainConfig(epochs=24, swa_epochs=6, mode="full")
    cfg_rgt_inner = RGTTrainConfig(epochs=20, swa_epochs=5, mode="full")
    cfg_anc_outer = RGTTrainConfig(epochs=24, swa_epochs=6, mode="anchor_only")
    cfg_anc_inner = RGTTrainConfig(epochs=18, swa_epochs=4, mode="anchor_only")

    fams = ("rgt", "lgb", "cb", "linmlp")
    oof_pmc = {f: np.zeros((N_v3, 6), dtype=np.float64) for f in fams}
    oof_pbin = {f: np.zeros(N_v3, dtype=np.float64) for f in fams}
    oof_sc = {f: np.zeros(N_v3, dtype=np.float64) for f in fams}
    oof_pred50 = {f: np.zeros(N_v3, dtype=np.int32) for f in fams}
    oof_pred90 = {f: np.zeros(N_v3, dtype=np.int32) for f in fams}

    oof_rgt_qe = np.zeros(N_qe, dtype=np.float64)
    oof_anc_pmc = np.zeros((N_v3, 6), dtype=np.float64)
    oof_anc_pbin = np.zeros(N_v3, dtype=np.float64)
    oof_anc_sc = np.zeros(N_v3, dtype=np.float64)
    oof_anc_pred50 = np.zeros(N_v3, dtype=np.int32)
    oof_anc_pred90 = np.zeros(N_v3, dtype=np.int32)
    oof_anc_qe = np.zeros(N_qe, dtype=np.float64)

    oof_ens_sc = np.zeros(N_v3, dtype=np.float64)
    oof_ens_pmc = np.zeros((N_v3, 6), dtype=np.float64)
    oof_ens_pbin = np.zeros(N_v3, dtype=np.float64)
    oof_ens_pred50 = np.zeros(N_v3, dtype=np.int32)
    oof_ens_pred90 = np.zeros(N_v3, dtype=np.int32)

    fold_metas = []

    print("\n" + "=" * 95, flush=True)
    print("PART 1 & 2A: 5-FOLD GROUPKFOLD BY LANGUAGE (483 Pure Universal + 48x8 Rel Tensors)", flush=True)
    print("=" * 95, flush=True)

    for fi, (tr, va, val_langs) in enumerate(folds):
        t_f = time.time()
        q_va = np.isin(langs_qe, list(val_langs))
        q_tr = ~q_va
        assert len(set(langs_qe[q_tr]).intersection(val_langs)) == 0

        inner_gkf = GroupKFold(n_splits=3)
        n_tr = len(tr)
        in_pmc = {f: np.zeros((n_tr, 6), dtype=np.float64) for f in fams}
        in_pbin = {f: np.zeros(n_tr, dtype=np.float64) for f in fams}
        in_anc_sc = np.zeros(n_tr, dtype=np.float64)

        for itr_rel, iva_rel in inner_gkf.split(X_v3[tr], y_v3[tr], groups=langs_v3[tr]):
            itr = tr[itr_rel]
            iva = tr[iva_rel]
            in_tr_langs = set(langs_v3[itr])
            assert len(set(langs_v3[iva]).intersection(in_tr_langs)) == 0
            q_itr = np.isin(langs_qe, list(in_tr_langs))
            w_itr = sample_weights_5050(bt_v3[itr])

            out_rgt, _ = train_and_predict_rgt_bag(
                rel_v3[itr], X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr,
                rel_qe[q_itr], X_qe[q_itr], chrf_qe[q_itr], langs_qe[q_itr],
                eval_sets=[(rel_v3[iva], X_v3[iva])], cfg=cfg_rgt_inner, seeds=(42,),
            )
            in_pmc["rgt"][iva_rel], in_pbin["rgt"][iva_rel], _ = out_rgt[0]

            out_anc, _ = train_and_predict_rgt_bag(
                rel_v3[itr], X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr,
                rel_qe[q_itr], X_qe[q_itr], chrf_qe[q_itr], langs_qe[q_itr],
                eval_sets=[(rel_v3[iva], X_v3[iva])], cfg=cfg_anc_inner, seeds=(42,),
            )
            in_anc_sc[iva_rel] = compute_family_score(out_anc[0][0], out_anc[0][1])

            out_lgb, _ = fit_predict_lgb(X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_v3[iva]], seeds=(42,), n_est=280)
            in_pmc["lgb"][iva_rel], in_pbin["lgb"][iva_rel] = out_lgb[0]

            out_cb, _ = fit_predict_catboost(X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_v3[iva]], seeds=(42,), iters=500)
            in_pmc["cb"][iva_rel], in_pbin["cb"][iva_rel] = out_cb[0]

            out_lm, _ = fit_predict_linmlp(X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_v3[iva]], seeds=(42,))
            in_pmc["linmlp"][iva_rel], in_pbin["linmlp"][iva_rel] = out_lm[0]

        w_tr = sample_weights_5050(bt_v3[tr])
        meta = fit_meta_stacker(
            [in_pmc[f] for f in fams], [in_pbin[f] for f in fams],
            y_mc_v3[tr], y_v3[tr], bt_v3[tr], w_tr,
        )
        fold_metas.append(meta)

        fam_thr50 = {}
        fam_thr90 = {}
        for f in fams:
            sc_in = compute_family_score(in_pmc[f], in_pbin[f])
            fam_thr50[f] = find_thr_fit50(sc_in, y_v3[tr], bt_v3[tr])
            fam_thr90[f] = find_thr_h90(sc_in, bt_v3[tr])
        anc_thr50 = find_thr_fit50(in_anc_sc, y_v3[tr], bt_v3[tr])
        anc_thr90 = find_thr_h90(in_anc_sc, bt_v3[tr])

        # Outer models
        out_anc_va, _ = train_and_predict_rgt_bag(
            rel_v3[tr], X_v3[tr], y_mc_v3[tr], y_v3[tr], w_tr,
            rel_qe[q_tr], X_qe[q_tr], chrf_qe[q_tr], langs_qe[q_tr],
            eval_sets=[(rel_v3[va], X_v3[va]), (rel_qe[q_va], X_qe[q_va])],
            cfg=cfg_anc_outer, seeds=(42, 137),
        )
        oof_anc_pmc[va], oof_anc_pbin[va], _ = out_anc_va[0]
        _, _, oof_anc_qe[q_va] = out_anc_va[1]
        oof_anc_sc[va] = compute_family_score(oof_anc_pmc[va], oof_anc_pbin[va])
        oof_anc_pred50[va] = (oof_anc_sc[va] >= anc_thr50).astype(np.int32)
        oof_anc_pred90[va] = (oof_anc_sc[va] >= anc_thr90).astype(np.int32)

        out_rgt_va, _ = train_and_predict_rgt_bag(
            rel_v3[tr], X_v3[tr], y_mc_v3[tr], y_v3[tr], w_tr,
            rel_qe[q_tr], X_qe[q_tr], chrf_qe[q_tr], langs_qe[q_tr],
            eval_sets=[(rel_v3[va], X_v3[va]), (rel_qe[q_va], X_qe[q_va])],
            cfg=cfg_rgt_outer, seeds=(42, 137, 2026),
        )
        oof_pmc["rgt"][va], oof_pbin["rgt"][va], _ = out_rgt_va[0]
        _, _, oof_rgt_qe[q_va] = out_rgt_va[1]

        out_lgb_va, _ = fit_predict_lgb(X_v3[tr], y_mc_v3[tr], y_v3[tr], w_tr, [X_v3[va]], seeds=(42, 137), n_est=450)
        oof_pmc["lgb"][va], oof_pbin["lgb"][va] = out_lgb_va[0]

        out_cb_va, _ = fit_predict_catboost(X_v3[tr], y_mc_v3[tr], y_v3[tr], w_tr, [X_v3[va]], seeds=(42, 137), iters=800)
        oof_pmc["cb"][va], oof_pbin["cb"][va] = out_cb_va[0]

        out_lm_va, _ = fit_predict_linmlp(X_v3[tr], y_mc_v3[tr], y_v3[tr], w_tr, [X_v3[va]], seeds=(42, 137))
        oof_pmc["linmlp"][va], oof_pbin["linmlp"][va] = out_lm_va[0]

        for f in fams:
            oof_sc[f][va] = compute_family_score(oof_pmc[f][va], oof_pbin[f][va])
            oof_pred50[f][va] = (oof_sc[f][va] >= fam_thr50[f]).astype(np.int32)
            oof_pred90[f][va] = (oof_sc[f][va] >= fam_thr90[f]).astype(np.int32)

        sc_va, pmc_va, pbin_va = apply_meta_stacker(meta, [oof_pmc[f][va] for f in fams], [oof_pbin[f][va] for f in fams])
        oof_ens_sc[va] = sc_va
        oof_ens_pmc[va] = pmc_va
        oof_ens_pbin[va] = pbin_va
        oof_ens_pred50[va] = (sc_va >= meta["thr_opt50"]).astype(np.int32)
        oof_ens_pred90[va] = (sc_va >= meta["thr_h90"]).astype(np.int32)

        f_res = evaluate_v3_predictions(sc_va, oof_ens_pred50[va], y_v3[va], bt_v3[va], langs_v3[va])["all_37"]
        r_res = evaluate_v3_predictions(oof_sc["rgt"][va], oof_pred50["rgt"][va], y_v3[va], bt_v3[va], langs_v3[va])["all_37"]
        print(
            f"Fold {fi} ({time.time()-t_f:.1f}s) | RGT={r_res['fit50']:.4f}/{r_res['mean5_auroc']:.4f} | "
            f"Ens={f_res['fit50']:.4f}/{f_res['mean5_auroc']:.4f} | "
            f"a_mc={np.round(meta['alpha_mc'],3)} a_bin={np.round(meta['alpha_bin'],3)} w6={np.round(meta['w6_opt'],3)}",
            flush=True,
        )

    cv_results = {}
    cv_results["RGT_AnchorOnly (48x8 only)"] = evaluate_v3_predictions(oof_anc_sc, oof_anc_pred50, y_v3, bt_v3, langs_v3)
    for f, lbl in [
        ("rgt", "RGT_MultiTask (PyTorch, 483+48x8)"),
        ("lgb", "LightGBM (mc+bin, 483 Pure)"),
        ("cb", "CatBoost (mc+bin, 483 Pure)"),
        ("linmlp", "Calib Linear+RegMLP (483 Pure)"),
    ]:
        cv_results[lbl] = evaluate_v3_predictions(oof_sc[f], oof_pred50[f], y_v3, bt_v3, langs_v3)

    cv_results["4-Family Universal Ens [opt50]"] = evaluate_v3_predictions(oof_ens_sc, oof_ens_pred50, y_v3, bt_v3, langs_v3)
    cv_results["4-Family Universal Ens [h>=0.90]"] = evaluate_v3_predictions(oof_ens_sc, oof_ens_pred90, y_v3, bt_v3, langs_v3)

    print("\n--- 5-FOLD GROUPKFOLD V3-37 SUMMARY (fit50 / fit6 / m5AUC) ---", flush=True)
    for lbl, r in cv_results.items():
        print(fmt_row(lbl, r), flush=True)
    print("\n--- PER-BREAK-TYPE DETAILS ---", flush=True)
    print(fmt_breaks("Ens [opt50] ALL-37", cv_results["4-Family Universal Ens [opt50]"]["all_37"]), flush=True)
    print(fmt_breaks("Ens [opt50] SPARSE-27", cv_results["4-Family Universal Ens [opt50]"]["sparse_27"]), flush=True)
    print(fmt_breaks("Ens [h>=0.90] ALL-37", cv_results["4-Family Universal Ens [h>=0.90]"]["all_37"]), flush=True)
    print(fmt_breaks("RGT_MultiTask ALL-37", cv_results["RGT_MultiTask (PyTorch, 483+48x8)"]["all_37"]), flush=True)
    print(fmt_breaks("RGT_AnchorOnly ALL-37", cv_results["RGT_AnchorOnly (48x8 only)"]["all_37"]), flush=True)

    # ------------------------------------------------------------------
    # PART 2B: Strict V1-18 -> CONFIRM-19 Transfer
    # ------------------------------------------------------------------
    print("\n" + "=" * 95, flush=True)
    print("PART 2B: STRICT V1-18 -> CONFIRM-19 ZERO-SHOT TRANSFER", flush=True)
    print("=" * 95, flush=True)
    t_trf = time.time()
    splits = load_language_splits()
    v1_set = splits["v1_18"]
    c19_set = splits["confirm_19"]
    tr_v1 = np.flatnonzero(np.isin(langs_v3, list(v1_set)))
    va_c19 = np.flatnonzero(np.isin(langs_v3, list(c19_set)))
    q_tr_v1 = np.isin(langs_qe, list(v1_set))
    assert len(set(langs_v3[tr_v1]).intersection(set(langs_v3[va_c19]))) == 0
    assert len(set(langs_qe[q_tr_v1]).intersection(c19_set)) == 0

    inner_gkf = GroupKFold(n_splits=3)
    in_pmc = {f: np.zeros((len(tr_v1), 6), dtype=np.float64) for f in fams}
    in_pbin = {f: np.zeros(len(tr_v1), dtype=np.float64) for f in fams}
    for itr_rel, iva_rel in inner_gkf.split(X_v3[tr_v1], y_v3[tr_v1], groups=langs_v3[tr_v1]):
        itr, iva = tr_v1[itr_rel], tr_v1[iva_rel]
        q_itr = np.isin(langs_qe, list(set(langs_v3[itr])))
        w_itr = sample_weights_5050(bt_v3[itr])
        out_r, _ = train_and_predict_rgt_bag(
            rel_v3[itr], X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr,
            rel_qe[q_itr], X_qe[q_itr], chrf_qe[q_itr], langs_qe[q_itr],
            eval_sets=[(rel_v3[iva], X_v3[iva])], cfg=cfg_rgt_inner, seeds=(42,),
        )
        in_pmc["rgt"][iva_rel], in_pbin["rgt"][iva_rel], _ = out_r[0]
        in_pmc["lgb"][iva_rel], in_pbin["lgb"][iva_rel] = fit_predict_lgb(X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_v3[iva]], seeds=(42,), n_est=280)[0][0]
        in_pmc["cb"][iva_rel], in_pbin["cb"][iva_rel] = fit_predict_catboost(X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_v3[iva]], seeds=(42,), iters=500)[0][0]
        in_pmc["linmlp"][iva_rel], in_pbin["linmlp"][iva_rel] = fit_predict_linmlp(X_v3[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_v3[iva]], seeds=(42,))[0][0]

    w_v1 = sample_weights_5050(bt_v3[tr_v1])
    meta_v1 = fit_meta_stacker([in_pmc[f] for f in fams], [in_pbin[f] for f in fams], y_mc_v3[tr_v1], y_v3[tr_v1], bt_v3[tr_v1], w_v1)
    thr_v1_fam50 = {f: find_thr_fit50(compute_family_score(in_pmc[f], in_pbin[f]), y_v3[tr_v1], bt_v3[tr_v1]) for f in fams}

    c19_pmc, c19_pbin = {}, {}
    out_r_c19, _ = train_and_predict_rgt_bag(
        rel_v3[tr_v1], X_v3[tr_v1], y_mc_v3[tr_v1], y_v3[tr_v1], w_v1,
        rel_qe[q_tr_v1], X_qe[q_tr_v1], chrf_qe[q_tr_v1], langs_qe[q_tr_v1],
        eval_sets=[(rel_v3[va_c19], X_v3[va_c19])], cfg=cfg_rgt_outer, seeds=(42, 137, 2026),
    )
    c19_pmc["rgt"], c19_pbin["rgt"], _ = out_r_c19[0]
    c19_pmc["lgb"], c19_pbin["lgb"] = fit_predict_lgb(X_v3[tr_v1], y_mc_v3[tr_v1], y_v3[tr_v1], w_v1, [X_v3[va_c19]], seeds=(42, 137), n_est=450)[0][0]
    c19_pmc["cb"], c19_pbin["cb"] = fit_predict_catboost(X_v3[tr_v1], y_mc_v3[tr_v1], y_v3[tr_v1], w_v1, [X_v3[va_c19]], seeds=(42, 137), iters=800)[0][0]
    c19_pmc["linmlp"], c19_pbin["linmlp"] = fit_predict_linmlp(X_v3[tr_v1], y_mc_v3[tr_v1], y_v3[tr_v1], w_v1, [X_v3[va_c19]], seeds=(42, 137))[0][0]

    c19_results = {}
    for f, lbl in [("rgt", "RGT_MultiTask"), ("lgb", "LightGBM"), ("cb", "CatBoost"), ("linmlp", "Calib Linear+RegMLP")]:
        sc = compute_family_score(c19_pmc[f], c19_pbin[f])
        pr = (sc >= thr_v1_fam50[f]).astype(np.int32)
        c19_results[lbl] = evaluate_v3_predictions(sc, pr, y_v3[va_c19], bt_v3[va_c19], langs_v3[va_c19])["confirm_19"]

    c19_ens_sc, _, _ = apply_meta_stacker(meta_v1, [c19_pmc[f] for f in fams], [c19_pbin[f] for f in fams])
    c19_results["4-Family Universal Ens [opt50]"] = evaluate_v3_predictions(
        c19_ens_sc, (c19_ens_sc >= meta_v1["thr_opt50"]).astype(np.int32),
        y_v3[va_c19], bt_v3[va_c19], langs_v3[va_c19],
    )["confirm_19"]
    c19_results["4-Family Universal Ens [h>=0.90]"] = evaluate_v3_predictions(
        c19_ens_sc, (c19_ens_sc >= meta_v1["thr_h90"]).astype(np.int32),
        y_v3[va_c19], bt_v3[va_c19], langs_v3[va_c19],
    )["confirm_19"]

    print(f"V1-18 -> CONFIRM-19 done in {time.time()-t_trf:.1f}s:", flush=True)
    for lbl, r in c19_results.items():
        print(f"  {lbl:36s} | fit50={r['fit50']:.4f} | fit6={r['fit6']:.4f} | m5AUC={r['mean5_auroc']:.4f} | human={r['accs']['human']:.4f}", flush=True)
    print(fmt_breaks("C19 Transfer [opt50]", c19_results["4-Family Universal Ens [opt50]"]), flush=True)

    # ------------------------------------------------------------------
    # PART 2C: Bonus Hybrid Check (+LaBSE, BGE-M3, COMET-QE) & Secondary (+Lookup)
    # ------------------------------------------------------------------
    print("\n" + "=" * 95, flush=True)
    print("PART 2C: BONUS HYBRID (+Pretrained Baselines) & SECONDARY (+Lookup) CHECKS", flush=True)
    print("=" * 95, flush=True)

    def _run_aug_cv(X_aug: np.ndarray, label: str):
        # 4-family ensemble where LGB, CatBoost, LinMLP & V3-only RGT see X_aug (strictly leak-free!)
        fams_aug = ("rgt", "lgb", "cb", "linmlp")
        oof_p_mc = {f: np.zeros((N_v3, 6), dtype=np.float64) for f in fams_aug}
        oof_p_bin = {f: np.zeros(N_v3, dtype=np.float64) for f in fams_aug}
        oof_s = np.zeros(N_v3, dtype=np.float64)
        oof_pr50 = np.zeros(N_v3, dtype=np.int32)
        oof_pr90 = np.zeros(N_v3, dtype=np.int32)
        cfg_v3only_in = RGTTrainConfig(epochs=20, swa_epochs=5, qe_loss_weight=0.0, mode="full")
        cfg_v3only_out = RGTTrainConfig(epochs=24, swa_epochs=6, qe_loss_weight=0.0, mode="full")

        for fi, (tr, va, _) in enumerate(folds):
            inner_gkf = GroupKFold(n_splits=3)
            in_m = {f: np.zeros((len(tr), 6), dtype=np.float64) for f in fams_aug}
            in_b = {f: np.zeros(len(tr), dtype=np.float64) for f in fams_aug}
            for itr_rel, iva_rel in inner_gkf.split(X_aug[tr], y_v3[tr], groups=langs_v3[tr]):
                itr, iva = tr[itr_rel], tr[iva_rel]
                w_itr = sample_weights_5050(bt_v3[itr])
                out_r, _ = train_and_predict_rgt_bag(
                    rel_v3[itr], X_aug[itr], y_mc_v3[itr], y_v3[itr], w_itr,
                    None, None, None, None,
                    eval_sets=[(rel_v3[iva], X_aug[iva])], cfg=cfg_v3only_in, seeds=(42,),
                )
                in_m["rgt"][iva_rel], in_b["rgt"][iva_rel], _ = out_r[0]
                in_m["lgb"][iva_rel], in_b["lgb"][iva_rel] = fit_predict_lgb(X_aug[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_aug[iva]], seeds=(42,), n_est=280)[0][0]
                in_m["cb"][iva_rel], in_b["cb"][iva_rel] = fit_predict_catboost(X_aug[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_aug[iva]], seeds=(42,), iters=500)[0][0]
                in_m["linmlp"][iva_rel], in_b["linmlp"][iva_rel] = fit_predict_linmlp(X_aug[itr], y_mc_v3[itr], y_v3[itr], w_itr, [X_aug[iva]], seeds=(42,))[0][0]

            w_tr = sample_weights_5050(bt_v3[tr])
            meta_a = fit_meta_stacker([in_m[f] for f in fams_aug], [in_b[f] for f in fams_aug], y_mc_v3[tr], y_v3[tr], bt_v3[tr], w_tr)

            out_ro, _ = train_and_predict_rgt_bag(
                rel_v3[tr], X_aug[tr], y_mc_v3[tr], y_v3[tr], w_tr,
                None, None, None, None,
                eval_sets=[(rel_v3[va], X_aug[va])], cfg=cfg_v3only_out, seeds=(42, 137),
            )
            oof_p_mc["rgt"][va], oof_p_bin["rgt"][va], _ = out_ro[0]
            oof_p_mc["lgb"][va], oof_p_bin["lgb"][va] = fit_predict_lgb(X_aug[tr], y_mc_v3[tr], y_v3[tr], w_tr, [X_aug[va]], seeds=(42, 137), n_est=450)[0][0]
            oof_p_mc["cb"][va], oof_p_bin["cb"][va] = fit_predict_catboost(X_aug[tr], y_mc_v3[tr], y_v3[tr], w_tr, [X_aug[va]], seeds=(42, 137), iters=800)[0][0]
            oof_p_mc["linmlp"][va], oof_p_bin["linmlp"][va] = fit_predict_linmlp(X_aug[tr], y_mc_v3[tr], y_v3[tr], w_tr, [X_aug[va]], seeds=(42, 137))[0][0]

            sc_va, _, _ = apply_meta_stacker(meta_a, [oof_p_mc[f][va] for f in fams_aug], [oof_p_bin[f][va] for f in fams_aug])
            oof_s[va] = sc_va
            oof_pr50[va] = (sc_va >= meta_a["thr_opt50"]).astype(np.int32)
            oof_pr90[va] = (sc_va >= meta_a["thr_h90"]).astype(np.int32)

        r50 = evaluate_v3_predictions(oof_s, oof_pr50, y_v3, bt_v3, langs_v3)
        r90 = evaluate_v3_predictions(oof_s, oof_pr90, y_v3, bt_v3, langs_v3)
        print(fmt_row(label + " [opt50]", r50), flush=True)
        print(fmt_row(label + " [h>=0.90]", r90), flush=True)
        return r50, r90, oof_s, oof_pr50

    hyb_r50, hyb_r90, oof_hyb_sc, oof_hyb_pr50 = _run_aug_cv(data["X_v3_hybrid_bl"], "BONUS Hybrid (+LaBSE/BGE/COMET)")
    lkp_r50, lkp_r90, oof_lkp_sc, oof_lkp_pr50 = _run_aug_cv(data["X_v3_full_lookup"], "SECONDARY FULL (+2 Lookup cols)")

    # ------------------------------------------------------------------
    # PART 2D: Save Full 37-Language Production Checkpoints + Stage 1 OOF
    # ------------------------------------------------------------------
    print("\n" + "=" * 95, flush=True)
    print("TRAINING & SAVING FULL 37-LANGUAGE CHECKPOINTS -> experiments_anomaly/models/", flush=True)
    print("=" * 95, flush=True)
    t_full = time.time()
    w_all = sample_weights_5050(bt_v3)
    _, rgt_full_states = train_and_predict_rgt_bag(
        rel_v3, X_v3, y_mc_v3, y_v3, w_all,
        rel_qe, X_qe, chrf_qe, langs_qe,
        eval_sets=[], cfg=cfg_rgt_outer, seeds=(42, 137, 2026), return_models=True,
    )
    torch.save(
        {
            "cfg": cfg_rgt_outer.__dict__,
            "pure_keys": data["pure_keys"],
            "pure_v2_cols": data["pure_v2_cols"],
            "seeds": (42, 137, 2026),
            "models": rgt_full_states,
        },
        MODELS_DIR / "rgt_v3_full.pt",
    )

    _, lgb_full = fit_predict_lgb(X_v3, y_mc_v3, y_v3, w_all, [], seeds=(42, 137), n_est=450, return_models=True)
    _, cb_full = fit_predict_catboost(X_v3, y_mc_v3, y_v3, w_all, [], seeds=(42, 137), iters=800, return_models=True)
    _, lm_full = fit_predict_linmlp(X_v3, y_mc_v3, y_v3, w_all, [], seeds=(42, 137), return_models=True)

    meta_full = fit_meta_stacker(
        [oof_pmc[f] for f in fams], [oof_pbin[f] for f in fams],
        y_mc_v3, y_v3, bt_v3, w_all,
    )
    joblib.dump(
        {
            "pure_keys": data["pure_keys"],
            "pure_v2_cols": data["pure_v2_cols"],
            "fams": fams,
            "lgb_models": lgb_full,
            "cb_models": cb_full,
            "linmlp_models": lm_full,
            "rgt_checkpoint_path": str(MODELS_DIR / "rgt_v3_full.pt"),
            "meta_stacker_oof": meta_full,
            "fold_metas": fold_metas,
        },
        MODELS_DIR / "ensemble_v3_artifacts.joblib",
        compress=3,
    )
    print(f"Saved rgt_v3_full.pt & ensemble_v3_artifacts.joblib in {time.time()-t_full:.1f}s", flush=True)

    np.savez_compressed(
        MODELS_DIR / "v3_oof_stage1.npz",
        y_v3=y_v3, bt_v3=bt_v3, langs_v3=langs_v3,
        chrf_qe=chrf_qe, langs_qe=langs_qe,
        oof_anc_pmc=oof_anc_pmc, oof_anc_pbin=oof_anc_pbin, oof_anc_sc=oof_anc_sc, oof_anc_pred50=oof_anc_pred50, oof_anc_qe=oof_anc_qe,
        oof_rgt_pmc=oof_pmc["rgt"], oof_rgt_pbin=oof_pbin["rgt"], oof_rgt_sc=oof_sc["rgt"], oof_rgt_pred50=oof_pred50["rgt"], oof_rgt_qe=oof_rgt_qe,
        oof_lgb_pmc=oof_pmc["lgb"], oof_lgb_pbin=oof_pbin["lgb"], oof_lgb_sc=oof_sc["lgb"], oof_lgb_pred50=oof_pred50["lgb"],
        oof_cb_pmc=oof_pmc["cb"], oof_cb_pbin=oof_pbin["cb"], oof_cb_sc=oof_sc["cb"], oof_cb_pred50=oof_pred50["cb"],
        oof_linmlp_pmc=oof_pmc["linmlp"], oof_linmlp_pbin=oof_pbin["linmlp"], oof_linmlp_sc=oof_sc["linmlp"], oof_linmlp_pred50=oof_pred50["linmlp"],
        oof_ens_sc=oof_ens_sc, oof_ens_pmc=oof_ens_pmc, oof_ens_pbin=oof_ens_pbin, oof_ens_pred50=oof_ens_pred50, oof_ens_pred90=oof_ens_pred90,
        oof_hyb_sc=oof_hyb_sc, oof_hyb_pr50=oof_hyb_pr50,
        oof_lkp_sc=oof_lkp_sc, oof_lkp_pr50=oof_lkp_pr50,
        c19_ens_sc=c19_ens_sc,
    )

    summary_stage1 = {
        "cv5_v3_pure": cv_results,
        "v1_to_confirm19": c19_results,
        "bonus_hybrid_pretrained": {"opt50": hyb_r50, "h90": hyb_r90},
        "secondary_full_lookup": {"opt50": lkp_r50, "h90": lkp_r90},
        "meta_oof_weights": {
            "alpha_mc": meta_full["alpha_mc"].tolist(),
            "alpha_bin": meta_full["alpha_bin"].tolist(),
            "w6_opt": meta_full["w6_opt"].tolist(),
            "thr_opt50": meta_full["thr_opt50"],
            "thr_h90": meta_full["thr_h90"],
        },
        "elapsed_sec": round(time.time() - t_global, 1),
    }
    (MODELS_DIR / "stage1_v3_summary.json").write_text(json.dumps(summary_stage1, indent=2))

    log_experiment({
        "track": "track3_relational_transformer",
        "experiment": "v3_37_rgt_and_4family_ensemble",
        "zero_pretrained_weights": True,
        "zero_exact_lookup": True,
        "n_pure_features": 483,
        "rel_tensor_shape": [48, 8],
        "cv5_v3_pure": cv_results,
        "v1_to_confirm19": c19_results,
        "bonus_hybrid_pretrained": {"opt50": hyb_r50, "h90": hyb_r90},
        "secondary_full_lookup": {"opt50": lkp_r50, "h90": lkp_r90},
        "meta_oof_weights": summary_stage1["meta_oof_weights"],
    })
    print(f"\nStage 1 COMPLETE in {time.time()-t_global:.1f}s! Logged to experiments_anomaly/ledger.jsonl", flush=True)


if __name__ == "__main__":
    run_all()
