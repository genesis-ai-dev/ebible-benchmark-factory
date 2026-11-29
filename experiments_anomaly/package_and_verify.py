"""Train and export standalone CPU-ready Pure Universal Champion (V1-18 -> unseen CONFIRM-19 + Full-37) and verify live via ebiblebench."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ebiblebench import corruption_fitness as cf
from harness import BREAK_ORDER, BREAK_TO_ID, CORPUS_DIR, V3_DIR, load_language_splits

V2_CACHE = Path("experiments_anomaly/v3_features_v2.npz")
MODELS_DIR = Path("experiments_anomaly/models")
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def make_weights(bt_arr: np.ndarray) -> np.ndarray:
    w = np.ones(len(bt_arr), dtype=np.float64)
    for k in BREAK_ORDER:
        c = int(np.sum(bt_arr == k))
        if c > 0:
            w[bt_arr == k] = (0.5 / c) if k == "human" else (0.1 / c)
    return w * (len(bt_arr) / np.sum(w))


def find_thr(scores: np.ndarray, y: np.ndarray, bt: np.ndarray, min_human: float = 0.88) -> float:
    qs = np.unique(np.quantile(scores, np.linspace(0.05, 0.95, 181)))
    best_thr, best_val = 0.5, -1.0
    for thr in qs:
        preds = (scores >= thr).astype(np.int32)
        h_acc = float(np.mean(preds[bt == "human"] == 0))
        if h_acc < min_human:
            continue
        c_acc = sum(float(np.mean(preds[bt == k] == 1)) for k in BREAK_ORDER[1:]) / 5.0
        val = 0.5 * (h_acc + c_acc)
        if val > best_val:
            best_val = val
            best_thr = float(thr)
    return best_thr


def fit_v2_bundle(X: np.ndarray, y: np.ndarray, bt: np.ndarray, langs: np.ndarray, pure_keys: list[str], tag: str):
    y_mc = np.array([BREAK_TO_ID[k] for k in bt], dtype=np.int32)
    # Inner 3-fold GroupKFold OOF to pick calibrated threshold
    gkf = GroupKFold(n_splits=3)
    oof_s = np.zeros(len(y), dtype=np.float64)
    for tr, va in gkf.split(X, y, groups=langs):
        w = make_weights(bt[tr])
        m_lgb = lgb.LGBMClassifier(
            objective="multiclass", num_class=6, n_estimators=320, learning_rate=0.03,
            num_leaves=23, min_child_samples=40, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=8,
        )
        m_lgb.fit(X[tr], y_mc[tr], sample_weight=w)
        m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=600))
        m_lr.fit(X[tr], y_mc[tr], logisticregression__sample_weight=w)
        p_lgb = 1.0 - m_lgb.predict_proba(X[va])[:, 0]
        p_lr = 1.0 - m_lr.predict_proba(X[va])[:, 0]
        oof_s[va] = 0.65 * p_lgb + 0.35 * p_lr

    thr = find_thr(oof_s, y, bt, min_human=0.89)
    w_all = make_weights(bt)
    clf_lgb = lgb.LGBMClassifier(
        objective="multiclass", num_class=6, n_estimators=320, learning_rate=0.03,
        num_leaves=23, min_child_samples=40, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=10.0, random_state=42, verbose=-1, n_jobs=8,
    )
    clf_lgb.fit(X, y_mc, sample_weight=w_all)
    clf_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.15, max_iter=600))
    clf_lr.fit(X, y_mc, logisticregression__sample_weight=w_all)

    bundle = {
        "tag": tag,
        "keys": pure_keys,
        "clf_lgb": clf_lgb,
        "clf_lr": clf_lr,
        "w_lgb": 0.65,
        "w_lr": 0.35,
        "threshold": thr,
        "break_order": BREAK_ORDER,
    }
    out_path = MODELS_DIR / f"v2_cpu_champion_{tag}.joblib"
    joblib.dump(bundle, out_path, compress=3)
    print(f"Saved {out_path} (n_train={len(y)}, n_feats={len(pure_keys)}, thr={thr:.4f})")
    return out_path


def main():
    d = np.load(V2_CACHE, allow_pickle=True)
    keys, X, y, bt, langs = list(d["keys"]), d["X"], d["y"], d["bt"], d["langs"]
    pure_idx = [i for i, k in enumerate(keys) if not (k.startswith("lookup_") or k.startswith("z_lookup_"))]
    pure_keys = [keys[i] for i in pure_idx]
    X_pure = np.nan_to_num(X[:, pure_idx], nan=0.0, posinf=15.0, neginf=-15.0)

    splits = load_language_splits()
    v1_m = np.array([l in splits["v1_18"] for l in langs])

    # 1. Save strict V1-18 model (zero-shot verified on unseen CONFIRM-19!)
    p_v18 = fit_v2_bundle(X_pure[v1_m], y[v1_m], bt[v1_m], langs[v1_m], pure_keys, "v1_18")
    # 2. Save Full-37 production model (for new unseen languages outside the 37!)
    p_all = fit_v2_bundle(X_pure, y, bt, langs, pure_keys, "all37")

    # 3. Live end-to-end verification via ebiblebench.corruption_fitness.load_flag on 3 unseen CONFIRM-19 languages!
    #    (agr = Aguaruna [sparse Latin], guj = Gujarati [non-Latin Indic], fra = French [high-res Latin])
    print("\n=== LIVE END-TO-END EBIBLEBENCH VERIFICATION (strict V1-18 model -> 3 UNSEEN CONFIRM-19 languages) ===")
    import os
    os.environ["UNIVERSAL_CHAMPION_BUNDLE"] = str(p_v18.resolve())
    flag_univ = cf.load_flag("experiments_anomaly/universal_champion.py")
    flag_l0003 = cf.load_flag("benchmark-data/gold-corruption-v1/saved/l0003.py")

    v3_meta = splits["all_meta"]
    verses = json.loads((V3_DIR / "data" / "verses.json").read_text())["verses"]
    eval_indices = {v["index"] for v in verses}
    src_file = CORPUS_DIR / Path(v3_meta["source"]["file"]).name
    vref = CORPUS_DIR / "vref.txt"

    for code in ("agr", "guj", "fra"):
        l_meta = [l for l in v3_meta["languages"] if l["code"] == code][0]
        l_local = dict(l_meta, target_file=str(CORPUS_DIR / Path(l_meta["target_file"]).name))
        items = cf._items_for_language(
            l_local,
            source_file=str(src_file),
            vref=vref,
            eval_indices=eval_indices,
            rows_path=V3_DIR / "data" / "corruptions" / f"{code}.jsonl",
        )
        t0 = time.time()
        r_u = cf.evaluate(cf.from_flag(flag_univ), items)
        dt_u = time.time() - t0
        r_3 = cf.evaluate(cf.from_flag(flag_l0003), items)
        def _f50(r):
            bt_a = r["accuracy_by_break_type"]
            return 0.5 * (bt_a["human"] + sum(v for k, v in bt_a.items() if k != "human") / 5.0)
        bu = r_u["accuracy_by_break_type"]
        b3 = r_3["accuracy_by_break_type"]
        print(f"[{code}] l0003.py : 50/50={_f50(r_3):.4f} | hum={b3['human']:.3f} wrg={b3['wrong_verse']:.3f} omt={b3['omit']:.3f} grf={b3['neighbor_graft']:.3f} nam={b3['name_number']:.3f} typ={b3['char_edit']:.3f}")
        print(f"[{code}] UNIVERSAL: 50/50={_f50(r_u):.4f} | hum={bu['human']:.3f} wrg={bu['wrong_verse']:.3f} omt={bu['omit']:.3f} grf={bu['neighbor_graft']:.3f} nam={bu['name_number']:.3f} typ={bu['char_edit']:.3f} ({dt_u:.1f}s)")


if __name__ == "__main__":
    main()
