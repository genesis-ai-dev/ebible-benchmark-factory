"""Extract multi-channel features for all 37 languages in gold-corruption-v3 & run zero-shot ablations."""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ebiblebench import corruption_fitness as cf
from engine import LanguageModelPack

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
V3_DIR = Path("benchmark-data/gold-corruption-v3")
CACHE_PATH = Path("experiments_anomaly/v3_features.npz")
BREAK_ORDER = ("human", "wrong_verse", "omit", "neighbor_graft", "name_number", "char_edit")


def process_language(args):
    l_meta, src_file, vref, eval_indices = args
    code = l_meta["code"]
    t0 = time.time()
    l_local = dict(l_meta, target_file=str(CORPUS_DIR / Path(l_meta["target_file"]).name))
    items = cf._items_for_language(
        l_local,
        source_file=str(src_file),
        vref=vref,
        eval_indices=eval_indices,
        rows_path=V3_DIR / "data" / "corruptions" / f"{code}.jsonl",
    )
    corpus_rows = list(items[0].corpus)
    pack = LanguageModelPack(corpus_rows, fit_cal=True)
    feat_dicts = [pack.extract(it.source, it.text) for it in items]
    keys = sorted(feat_dicts[0].keys())
    X = np.array([[fd[k] for k in keys] for fd in feat_dicts], dtype=np.float32)
    y = np.array([1 if it.should_flag else 0 for it in items], dtype=np.int32)
    bt = np.array([it.break_type for it in items])
    langs = np.array([code for _ in items])
    dt = time.time() - t0
    print(f"  [{code}] {len(items):4d} items | corpus={len(corpus_rows):5d} | {dt:.1f}s", flush=True)
    return code, keys, X, y, bt, langs


def extract_or_load():
    if CACHE_PATH.exists():
        d = np.load(CACHE_PATH, allow_pickle=True)
        print(f"Loaded cached features from {CACHE_PATH}: X={d['X'].shape}")
        return list(d["keys"]), d["X"], d["y"], d["bt"], d["langs"]

    langs_meta = json.loads((V3_DIR / "data" / "languages.json").read_text())
    verses = json.loads((V3_DIR / "data" / "verses.json").read_text())["verses"]
    eval_indices = {v["index"] for v in verses}
    src_file = CORPUS_DIR / Path(langs_meta["source"]["file"]).name
    vref = CORPUS_DIR / "vref.txt"

    tasks = [(l, src_file, vref, eval_indices) for l in langs_meta["languages"]]
    t0 = time.time()
    print(f"Extracting 5-channel features for {len(tasks)} languages using 16 workers...", flush=True)
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(process_language, tasks):
            results.append(res)
    keys = results[0][1]
    X = np.vstack([r[2] for r in results])
    y = np.concatenate([r[3] for r in results])
    bt = np.concatenate([r[4] for r in results])
    langs = np.concatenate([r[5] for r in results])
    np.savez_compressed(CACHE_PATH, keys=np.array(keys), X=X, y=y, bt=bt, langs=langs)
    print(f"Saved {CACHE_PATH}: X={X.shape} in {time.time() - t0:.1f}s\n")
    return keys, X, y, bt, langs


def score_predictions(probs: np.ndarray, y: np.ndarray, bt: np.ndarray, thr: float):
    preds = (probs >= thr).astype(np.int32)
    accs = {}
    for k in BREAK_ORDER:
        m = bt == k
        if np.any(m):
            accs[k] = float(np.mean(preds[m] == y[m]))
    fit6 = sum(accs.values()) / len(accs)
    fit50 = 0.5 * (accs["human"] + sum(v for k, v in accs.items() if k != "human") / 5.0)
    auroc = float(roc_auc_score(y, probs))
    return fit6, fit50, auroc, accs


def find_best_threshold(probs: np.ndarray, y: np.ndarray, bt: np.ndarray, objective: str = "fit6") -> float:
    best_thr = 0.5
    best_val = -1.0
    for thr in np.linspace(0.05, 0.95, 91):
        fit6, fit50, _, _ = score_predictions(probs, y, bt, float(thr))
        val = fit6 if objective == "fit6" else fit50
        if val > best_val:
            best_val = val
            best_thr = float(thr)
    return best_thr


def make_weights(bt: np.ndarray, objective: str = "fit6") -> np.ndarray:
    w = np.ones(len(bt), dtype=np.float64)
    counts = {k: int(np.sum(bt == k)) for k in BREAK_ORDER}
    if objective == "fit6":
        for k, c in counts.items():
            if c > 0:
                w[bt == k] = 1.0 / (6.0 * c)
    else:
        for k, c in counts.items():
            if c > 0:
                w[bt == k] = (0.5 / c) if k == "human" else (0.1 / c)
    w *= len(bt) / np.sum(w)
    return w


def select_cols(keys: list[str], prefixes: tuple[str, ...]) -> list[int]:
    idx = []
    for i, k in enumerate(keys):
        base = k[2:] if k.startswith("z_") else k
        if any(base.startswith(p) for p in prefixes):
            idx.append(i)
    return idx


def eval_group_cv(X, y, bt, langs, cols, model_kind="lgb", objective="fit6"):
    gkf = GroupKFold(n_splits=5)
    oof_probs = np.zeros(len(y), dtype=np.float64)
    oof_preds = np.zeros(len(y), dtype=np.int32)
    X_sub = np.nan_to_num(X[:, cols], nan=0.0, posinf=15.0, neginf=-15.0)

    for tr, va in gkf.split(X_sub, y, groups=langs):
        w_tr = make_weights(bt[tr], objective)
        if model_kind == "lr":
            clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
            clf.fit(X_sub[tr], y[tr], logisticregression__sample_weight=w_tr)
            p_tr = clf.predict_proba(X_sub[tr])[:, 1]
            p_va = clf.predict_proba(X_sub[va])[:, 1]
        else:
            clf = lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.04,
                num_leaves=31,
                min_child_samples=40,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
                n_jobs=8,
            )
            clf.fit(X_sub[tr], y[tr], sample_weight=w_tr)
            p_tr = clf.predict_proba(X_sub[tr])[:, 1]
            p_va = clf.predict_proba(X_sub[va])[:, 1]
        # Tune threshold strictly on training fold!
        thr = find_best_threshold(p_tr, y[tr], bt[tr], objective)
        oof_probs[va] = p_va
        oof_preds[va] = (p_va >= thr).astype(np.int32)

    accs = {}
    for k in BREAK_ORDER:
        m = bt == k
        accs[k] = float(np.mean(oof_preds[m] == y[m]))
    fit6 = sum(accs.values()) / len(accs)
    fit50 = 0.5 * (accs["human"] + sum(v for k, v in accs.items() if k != "human") / 5.0)
    auroc = float(roc_auc_score(y, oof_probs))
    return fit6, fit50, auroc, accs, oof_probs


def eval_v1_to_confirm(X, y, bt, langs, cols, v1_langs, confirm_langs, model_kind="lgb", objective="fit6"):
    X_sub = np.nan_to_num(X[:, cols], nan=0.0, posinf=15.0, neginf=-15.0)
    tr = np.array([l in v1_langs for l in langs])
    va = np.array([l in confirm_langs for l in langs])
    w_tr = make_weights(bt[tr], objective)
    if model_kind == "lr":
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.2, max_iter=500))
        clf.fit(X_sub[tr], y[tr], logisticregression__sample_weight=w_tr)
        p_tr = clf.predict_proba(X_sub[tr])[:, 1]
        p_va = clf.predict_proba(X_sub[va])[:, 1]
    else:
        clf = lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.04,
            num_leaves=31,
            min_child_samples=40,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=5.0,
            random_state=42,
            verbose=-1,
            n_jobs=8,
        )
        clf.fit(X_sub[tr], y[tr], sample_weight=w_tr)
        p_tr = clf.predict_proba(X_sub[tr])[:, 1]
        p_va = clf.predict_proba(X_sub[va])[:, 1]
    thr = find_best_threshold(p_tr, y[tr], bt[tr], objective)
    fit6, fit50, auroc, accs = score_predictions(p_va, y[va], bt[va], thr)
    return fit6, fit50, auroc, accs, clf


def main():
    keys, X, y, bt, langs = extract_or_load()
    v1_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-v1/data/languages.json").read_text())["languages"]}
    confirm_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-confirm-v1/data/languages.json").read_text())["languages"]}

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

    print("=" * 112)
    print("STRICT ZERO-SHOT LANGUAGE-HELD-OUT 5-FOLD GROUP CV ACROSS ALL 37 LANGUAGES (objective = 6-pile fitness)")
    print("Baseline l0003.py: ALL-37 6-pile=0.6554 | 50/50=0.7446 | human=0.878 wrong=1.000 omit=0.476 graft=0.381 name=0.542 typo=0.655")
    print("=" * 112)
    for name, pref in groups:
        cols = select_cols(keys, pref)
        for mk in ("lr", "lgb"):
            if mk == "lr" and name.startswith(("0.", "1.", "2.", "3.", "4.", "5.")):
                continue
            fit6, fit50, auroc, accs, _ = eval_group_cv(X, y, bt, langs, cols, model_kind=mk, objective="fit6")
            tag = f"{name} [{mk.upper()}]"
            print(
                f"{tag:38s} | 6p={fit6:.4f} | 50/50={fit50:.4f} | AUC={auroc:.4f} | "
                f"hum={accs['human']:.3f} wrg={accs['wrong_verse']:.3f} omt={accs['omit']:.3f} "
                f"grf={accs['neighbor_graft']:.3f} nam={accs['name_number']:.3f} typ={accs['char_edit']:.3f}"
            )

    print("\n" + "=" * 112)
    print("STRICT V1-18 -> CONFIRM-19 UNSEEN LANGUAGES TRANSFER (l0003.py: 6-pile=0.6396 | 50/50=0.7256)")
    print("=" * 112)
    for obj in ("fit6", "fit50"):
        for name, pref in groups[-2:]:
            cols = select_cols(keys, pref)
            fit6, fit50, auroc, accs, clf = eval_v1_to_confirm(X, y, bt, langs, cols, v1_langs, confirm_langs, "lgb", obj)
            tag = f"{name} [{obj}]"
            print(
                f"{tag:38s} | 6p={fit6:.4f} | 50/50={fit50:.4f} | AUC={auroc:.4f} | "
                f"hum={accs['human']:.3f} wrg={accs['wrong_verse']:.3f} omt={accs['omit']:.3f} "
                f"grf={accs['neighbor_graft']:.3f} nam={accs['name_number']:.3f} typ={accs['char_edit']:.3f}"
            )

    # Top feature importances on Pure Universal LGB
    cols_pure = select_cols(keys, ("struct_", "comp_", "ncd_", "rsa_", "lm_", "typo_", "align_"))
    _, _, _, _, clf_pure = eval_v1_to_confirm(X, y, bt, langs, cols_pure, v1_langs, confirm_langs, "lgb", "fit6")
    imps = sorted(zip([keys[i] for i in cols_pure], clf_pure.feature_importances_), key=lambda kv: kv[1], reverse=True)
    print("\nTop 20 feature importances (PURE UNIVERSAL — No Exact Lookup):")
    for k, imp in imps[:20]:
        print(f"  {k:36s}: {imp}")


if __name__ == "__main__":
    main()
