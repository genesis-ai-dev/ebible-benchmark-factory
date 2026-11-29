"""Parallel 16-worker extractor for v3_features_v2.npz, qe_synth_v2.npz, and traces_v2.npz."""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ebiblebench import corruption_fitness as cf
from ebiblebench.corpus import CorpusPair
from engine_v2 import LanguageModelPackV2, fewshot_10_profile_v2
from harness import CORPUS_DIR, EXP_DIR, QE_SYNTH_PATH, TRACES_DIR, V3_DIR, chrf_pp

V3_OUT = EXP_DIR / "v3_features_v2.npz"
QE_OUT = EXP_DIR / "qe_synth_v2.npz"
TRACES_OUT = EXP_DIR / "traces_v2.npz"


def process_v3_and_qe_language(args):
    l_meta, src_file, vref, eval_indices, qe_rows_for_lang = args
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
    pack = LanguageModelPackV2(corpus_rows, fit_cal=True)
    t_fit = time.time() - t0

    # 1. Extract V3 items
    t1 = time.time()
    v3_feats = []
    v3_tensors = []
    for it in items:
        fd, rt = pack.extract_with_tensor(it.source, it.text)
        v3_feats.append(fd)
        v3_tensors.append(rt)
    keys = sorted(v3_feats[0].keys())
    X_v3 = np.array([[fd[k] for k in keys] for fd in v3_feats], dtype=np.float32)
    T_v3 = np.stack(v3_tensors, axis=0).astype(np.float32)
    y_v3 = np.array([1 if it.should_flag else 0 for it in items], dtype=np.int32)
    bt_v3 = np.array([it.break_type for it in items])
    langs_v3 = np.array([code for _ in items])

    # 2. Extract QE-SYNTH items using the EXACT same corpus model & calibration!
    qe_indices = [r[0] for r in qe_rows_for_lang]
    qe_feats = []
    qe_tensors = []
    for _orig_idx, r in qe_rows_for_lang:
        fd, rt = pack.extract_with_tensor(r["source"], r["candidate"])
        qe_feats.append(fd)
        qe_tensors.append(rt)
    X_qe = np.array([[fd[k] for k in keys] for fd in qe_feats], dtype=np.float32)
    T_qe = np.stack(qe_tensors, axis=0).astype(np.float32)

    dt = time.time() - t0
    print(
        f"  [{code}] corpus={len(corpus_rows):5d} | v3={len(items):3d} qe={len(qe_rows_for_lang):3d} "
        f"| fit={t_fit:.1f}s ext={time.time()-t1:.1f}s total={dt:.1f}s",
        flush=True,
    )
    return code, keys, X_v3, T_v3, y_v3, bt_v3, langs_v3, qe_indices, X_qe, T_qe


def process_traces_language(args):
    l_meta, src_file, vref, eval_indices = args
    code = l_meta["code"]
    t0 = time.time()
    tgt_file = CORPUS_DIR / Path(l_meta["target_file"]).name
    pair = CorpusPair.load(str(src_file), str(tgt_file), vref)
    corpus_rows = [
        {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
        for idx in pair.valid_indices
        if idx not in eval_indices
    ]
    pack = LanguageModelPackV2(corpus_rows, fit_cal=True)

    rows = [
        json.loads(line)
        for line in (TRACES_DIR / "data" / "traces" / f"{code}.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    draft_feats, draft_tensors, draft_fs10 = [], [], []
    draft_langs, draft_vids, draft_keeps, draft_chrfs = [], [], [], []
    gold_feats, gold_tensors, gold_fs10 = [], [], []
    gold_langs, gold_vids = [], []

    for r in rows:
        src = r["source"]
        gld = r["gold"]
        vid = r["verse_id"]

        gf, gt = pack.extract_with_tensor(src, gld)
        gold_feats.append(gf)
        gold_tensors.append(gt)
        gold_langs.append(code)
        gold_vids.append(vid)

        ex_100 = [g for g in r["generations"] if abs(g["keep_fraction"] - 1.0) < 1e-6][0]["examples"]
        gold_fs10.append(fewshot_10_profile_v2(src, gld, ex_100))

        for g in r["generations"]:
            hyp = g.get("output") or ""
            df, dt_ten = pack.extract_with_tensor(src, hyp)
            draft_feats.append(df)
            draft_tensors.append(dt_ten)
            draft_langs.append(code)
            draft_vids.append(vid)
            draft_keeps.append(float(g["keep_fraction"]))
            draft_chrfs.append(chrf_pp(hyp, gld))
            draft_fs10.append(fewshot_10_profile_v2(src, hyp, g["examples"]))

    keys = sorted(gold_feats[0].keys())
    fs10_keys = sorted(gold_fs10[0].keys())
    X_drafts = np.array([[fd[k] for k in keys] for fd in draft_feats], dtype=np.float32)
    T_drafts = np.stack(draft_tensors, axis=0).astype(np.float32)
    X_golds = np.array([[fd[k] for k in keys] for fd in gold_feats], dtype=np.float32)
    T_golds = np.stack(gold_tensors, axis=0).astype(np.float32)
    F10_drafts = np.array([[fd[k] for k in fs10_keys] for fd in draft_fs10], dtype=np.float32)
    F10_golds = np.array([[fd[k] for k in fs10_keys] for fd in gold_fs10], dtype=np.float32)

    print(
        f"  [traces:{code}] corpus={len(corpus_rows):5d} | drafts={len(draft_feats)} golds={len(gold_feats)} "
        f"| {time.time()-t0:.1f}s",
        flush=True,
    )
    return (
        code, keys, fs10_keys,
        X_drafts, T_drafts, np.array(draft_langs), np.array(draft_vids),
        np.array(draft_keeps, dtype=np.float32), np.array(draft_chrfs, dtype=np.float32),
        X_golds, T_golds, np.array(gold_langs), np.array(gold_vids),
        F10_drafts, F10_golds,
    )


def main():
    t_all = time.time()

    # -------------------------------------------------------------------------
    # PART 1: V3-37 + QE-SYNTH-37 (shared LanguageModelPackV2 per language!)
    # -------------------------------------------------------------------------
    langs_meta = json.loads((V3_DIR / "data" / "languages.json").read_text(encoding="utf-8"))
    verses = json.loads((V3_DIR / "data" / "verses.json").read_text(encoding="utf-8"))["verses"]
    eval_indices = {v["index"] for v in verses}
    src_file = CORPUS_DIR / Path(langs_meta["source"]["file"]).name
    vref = CORPUS_DIR / "vref.txt"

    qe_rows = [json.loads(line) for line in QE_SYNTH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    qe_by_lang: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, r in enumerate(qe_rows):
        qe_by_lang[r["language"]].append((i, r))

    tasks = [(l, src_file, vref, eval_indices, qe_by_lang[l["code"]]) for l in langs_meta["languages"]]
    print(f"=== Extracting V3-37 + QE-SYNTH-37 ({len(tasks)} langs, 16 CPU workers) ===", flush=True)
    t0 = time.time()
    results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=16) as ex:
        for res in ex.map(process_v3_and_qe_language, tasks):
            results.append(res)

    keys = results[0][1]
    X_v3 = np.vstack([r[2] for r in results])
    T_v3 = np.concatenate([r[3] for r in results], axis=0)
    y_v3 = np.concatenate([r[4] for r in results])
    bt_v3 = np.concatenate([r[5] for r in results])
    langs_v3 = np.concatenate([r[6] for r in results])

    # Sanity verify exact row alignment with Phase 1 v3_features.npz
    v1_cache = EXP_DIR / "v3_features.npz"
    if v1_cache.exists():
        old = np.load(v1_cache, allow_pickle=True)
        assert np.array_equal(y_v3, old["y"]), "y mismatch vs v3_features.npz!"
        assert np.array_equal(bt_v3, old["bt"]), "bt mismatch vs v3_features.npz!"
        assert np.array_equal(langs_v3, old["langs"]), "langs mismatch vs v3_features.npz!"
        print("  Verified 100% exact row alignment with Phase 1 v3_features.npz!", flush=True)

    np.savez_compressed(
        V3_OUT,
        keys=np.array(keys),
        X=X_v3,
        rel_tensors=T_v3,
        y=y_v3,
        bt=bt_v3,
        langs=langs_v3,
    )
    print(f"Saved {V3_OUT}: X={X_v3.shape}, rel_tensors={T_v3.shape} in {time.time()-t0:.1f}s", flush=True)

    # Scatter QE-SYNTH rows back into exact original qe_synth_37.jsonl row order
    n_qe = len(qe_rows)
    D = X_v3.shape[1]
    X_qe = np.zeros((n_qe, D), dtype=np.float32)
    T_qe = np.zeros((n_qe, 48, 8), dtype=np.float32)
    filled = np.zeros(n_qe, dtype=bool)
    for r in results:
        q_idx, xq, tq = r[7], r[8], r[9]
        X_qe[q_idx] = xq
        T_qe[q_idx] = tq
        filled[q_idx] = True
    assert bool(np.all(filled)), f"Missing {np.sum(~filled)} QE rows!"

    chrf_qe = np.array([float(r["chrf"]) for r in qe_rows], dtype=np.float32)
    kind_qe = np.array([r["kind"] for r in qe_rows])
    langs_qe = np.array([r["language"] for r in qe_rows])
    vids_qe = np.array([r["verse_id"] for r in qe_rows])

    np.savez_compressed(
        QE_OUT,
        keys=np.array(keys),
        X=X_qe,
        rel_tensors=T_qe,
        chrf=chrf_qe,
        kind=kind_qe,
        langs=langs_qe,
        verse_ids=vids_qe,
    )
    print(f"Saved {QE_OUT}: X={X_qe.shape}, rel_tensors={T_qe.shape}", flush=True)

    # -------------------------------------------------------------------------
    # PART 2: low-resource-traces-v1 (aii, sus, gun — 3 workers in parallel)
    # -------------------------------------------------------------------------
    print("\n=== Extracting low-resource-traces-v1 (3 langs, 3 workers) ===", flush=True)
    t1 = time.time()
    tr_meta = json.loads((TRACES_DIR / "data" / "languages.json").read_text(encoding="utf-8"))
    tr_verses = json.loads((TRACES_DIR / "data" / "verses.json").read_text(encoding="utf-8"))["verses"]
    tr_eval_indices = {v["index"] for v in tr_verses}
    tr_src_file = CORPUS_DIR / Path(tr_meta["source"]["file"]).name
    tr_tasks = [(l, tr_src_file, vref, tr_eval_indices) for l in tr_meta["languages"]]

    tr_results = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=3) as ex:
        for res in ex.map(process_traces_language, tr_tasks):
            tr_results.append(res)

    tr_keys = tr_results[0][1]
    assert tr_keys == keys, "Feature key mismatch between V3 and traces!"
    fs10_keys = tr_results[0][2]

    np.savez_compressed(
        TRACES_OUT,
        keys=np.array(tr_keys),
        fs10_keys=np.array(fs10_keys),
        X_drafts=np.vstack([r[3] for r in tr_results]),
        rel_drafts=np.concatenate([r[4] for r in tr_results], axis=0),
        draft_langs=np.concatenate([r[5] for r in tr_results]),
        draft_verse_ids=np.concatenate([r[6] for r in tr_results]),
        draft_keep_fracs=np.concatenate([r[7] for r in tr_results]),
        draft_chrf=np.concatenate([r[8] for r in tr_results]),
        X_golds=np.vstack([r[9] for r in tr_results]),
        rel_golds=np.concatenate([r[10] for r in tr_results], axis=0),
        gold_langs=np.concatenate([r[11] for r in tr_results]),
        gold_verse_ids=np.concatenate([r[12] for r in tr_results]),
        fs10_drafts=np.vstack([r[13] for r in tr_results]),
        fs10_golds=np.vstack([r[14] for r in tr_results]),
    )
    print(f"Saved {TRACES_OUT} in {time.time()-t1:.1f}s", flush=True)
    print(f"\nALL THREE DATASETS EXTRACTED CLEANLY in {time.time()-t_all:.1f}s total!", flush=True)


if __name__ == "__main__":
    main()
