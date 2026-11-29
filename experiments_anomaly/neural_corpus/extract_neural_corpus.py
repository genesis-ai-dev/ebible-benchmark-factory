"""Track 2 extractor: builds v3_neural_corpus.npz, qe_synth_neural_corpus.npz, and traces_neural_corpus.npz.

Strictly ZERO pretrained weights: every language trains its own BPE + CorpusMLM + CorpusCLIP
from scratch on `train_sub` (corpus minus 200 held-out calibration verses), computes strictly
out-of-fold per-language z-scores on `cal_set`, and caches row-aligned feature matrices.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT_EXP = Path(__file__).resolve().parent.parent
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT_EXP))
sys.path.insert(0, str(OUT_DIR))

from ebiblebench import corruption_fitness as cf
from ebiblebench.corpus import CorpusPair
from harness import CORPUS_DIR, EXP_DIR, QE_SYNTH_PATH, TRACES_DIR, V3_DIR, chrf_pp
from models import NeuralCorpusPack

V3_OUT = OUT_DIR / "v3_neural_corpus.npz"
QE_OUT = OUT_DIR / "qe_synth_neural_corpus.npz"
TRACES_OUT = OUT_DIR / "traces_neural_corpus.npz"
STATS_OUT = OUT_DIR / "extraction_stats.json"


def main() -> None:
    torch.set_float32_matmul_precision("high")
    assert torch.cuda.is_available(), "CUDA GPU required!"
    device = torch.device("cuda:0")
    print(f"Using GPU: {torch.cuda.get_device_name(device)}", flush=True)

    t_all = time.time()
    vref = CORPUS_DIR / "vref.txt"
    all_stats: dict[str, dict] = {"v3_37": {}, "traces_3": {}}

    # =========================================================================
    # PART 1: gold-corruption-v3 (37 langs, 15,880 rows) + QE-SYNTH-37 (23,649 rows)
    # =========================================================================
    langs_meta = json.loads((V3_DIR / "data" / "languages.json").read_text(encoding="utf-8"))
    verses = json.loads((V3_DIR / "data" / "verses.json").read_text(encoding="utf-8"))["verses"]
    eval_indices = [v["index"] for v in verses]
    src_file = CORPUS_DIR / Path(langs_meta["source"]["file"]).name

    qe_rows = [json.loads(line) for line in QE_SYNTH_PATH.open("r", encoding="utf-8") if line.strip()]
    qe_by_lang: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, r in enumerate(qe_rows):
        qe_by_lang[r["language"]].append((i, r))

    n_langs = len(langs_meta["languages"])
    print(f"=== Track 2: Extracting V3-37 + QE-SYNTH-37 ({n_langs} languages, from scratch on GPU 0) ===", flush=True)

    v3_X_list, v3_y_list, v3_bt_list, v3_lang_list = [], [], [], []
    keys_ref: list[str] | None = None
    n_qe = len(qe_rows)
    X_qe: np.ndarray | None = None
    filled_qe = np.zeros(n_qe, dtype=bool)

    for li, l_meta in enumerate(langs_meta["languages"], start=1):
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
        pack = NeuralCorpusPack(corpus_rows, device=device, cal_size=200, max_len=128, seed=20261127 + li)

        if keys_ref is None:
            keys_ref = list(pack.all_keys)
            X_qe = np.zeros((n_qe, len(keys_ref)), dtype=np.float32)
        else:
            assert pack.all_keys == keys_ref, f"Key mismatch for {code}!"

        # Extract V3 rows
        t_ext = time.time()
        X_v3_l = pack.extract_matrix([it.source for it in items], [it.text for it in items])
        v3_X_list.append(X_v3_l)
        v3_y_list.append(np.array([1 if it.should_flag else 0 for it in items], dtype=np.int32))
        v3_bt_list.append(np.array([it.break_type for it in items]))
        v3_lang_list.append(np.array([code for _ in items]))

        # Extract QE-SYNTH rows for this language using EXACT same corpus model + OOF calibration
        q_pairs = qe_by_lang[code]
        q_idx = [p[0] for p in q_pairs]
        X_qe_l = pack.extract_matrix([p[1]["source"] for p in q_pairs], [p[1]["candidate"] for p in q_pairs])
        assert X_qe is not None
        X_qe[q_idx] = X_qe_l
        filled_qe[q_idx] = True

        ext_s = time.time() - t_ext
        tot_s = time.time() - t0
        st = dict(pack.stats, ext_s=ext_s, total_s=tot_s)
        all_stats["v3_37"][code] = st
        print(
            f"  [{li:2d}/{n_langs}] {code:4s} ({l_meta["role"]:6s}) | n={len(corpus_rows):5d} | "
            f"R@1={st["cal_clip_r1_200"]:.3f} mlmL={st["mlm_final_loss"]:.2f} | "
            f"mlm={st["mlm_train_s"]:.1f}s clip={st["clip_train_s"]:.1f}s ext={ext_s:.1f}s "
            f"tot={tot_s:.1f}s (elap={(time.time()-t_all)/60:.1f}m)",
            flush=True,
        )

        del pack
        gc.collect()
        torch.cuda.empty_cache()

    assert keys_ref is not None and X_qe is not None
    assert bool(np.all(filled_qe)), f"Missing {int(np.sum(~filled_qe))} QE rows!"

    X_v3 = np.vstack(v3_X_list).astype(np.float32)
    y_v3 = np.concatenate(v3_y_list)
    bt_v3 = np.concatenate(v3_bt_list)
    langs_v3 = np.concatenate(v3_lang_list)

    # Strict 100% row-alignment check against v3_features.npz
    v1_cache = EXP_DIR / "v3_features.npz"
    if v1_cache.exists():
        old = np.load(v1_cache, allow_pickle=True)
        assert X_v3.shape[0] == old["X"].shape[0], f"Row count mismatch: {X_v3.shape[0]} vs {old["X"].shape[0]}"
        assert np.array_equal(y_v3, old["y"]), "y mismatch vs v3_features.npz!"
        assert np.array_equal(bt_v3, old["bt"]), "bt mismatch vs v3_features.npz!"
        assert np.array_equal(langs_v3, old["langs"]), "langs mismatch vs v3_features.npz!"
        print("  VERIFIED 100% exact row alignment with v3_features.npz (15,880 rows)!", flush=True)

    assert not np.isnan(X_v3).any() and not np.isinf(X_v3).any(), "NaN/Inf in X_v3!"
    assert not np.isnan(X_qe).any() and not np.isinf(X_qe).any(), "NaN/Inf in X_qe!"

    np.savez_compressed(
        V3_OUT,
        keys=np.array(keys_ref),
        X=X_v3,
        y=y_v3,
        bt=bt_v3,
        langs=langs_v3,
    )
    print(f"Saved {V3_OUT}: X={X_v3.shape}", flush=True)

    chrf_qe = np.array([float(r["chrf"]) for r in qe_rows], dtype=np.float32)
    kind_qe = np.array([r["kind"] for r in qe_rows])
    langs_qe = np.array([r["language"] for r in qe_rows])
    vids_qe = np.array([r["verse_id"] for r in qe_rows])

    np.savez_compressed(
        QE_OUT,
        keys=np.array(keys_ref),
        X=X_qe,
        chrf=chrf_qe,
        kind=kind_qe,
        langs=langs_qe,
        verse_ids=vids_qe,
    )
    print(f"Saved {QE_OUT}: X={X_qe.shape}", flush=True)

    # =========================================================================
    # PART 2: low-resource-traces-v1 (aii, sus, gun — strictly valid_indices - traces_eval_indices)
    # =========================================================================
    print("\n=== Track 2: Extracting low-resource-traces-v1 (aii, sus, gun — fresh leak-free models) ===", flush=True)
    tr_meta = json.loads((TRACES_DIR / "data" / "languages.json").read_text(encoding="utf-8"))
    tr_verses = json.loads((TRACES_DIR / "data" / "verses.json").read_text(encoding="utf-8"))["verses"]
    tr_eval_indices = {v["index"] for v in tr_verses}
    tr_src_file = CORPUS_DIR / Path(tr_meta["source"]["file"]).name

    d_X_list, d_lang_list, d_vid_list, d_keep_list, d_chrf_list = [], [], [], [], []
    g_X_list, g_lang_list, g_vid_list = [], [], []

    for ti, l_meta in enumerate(tr_meta["languages"], start=1):
        code = l_meta["code"]
        t0 = time.time()
        tgt_file = CORPUS_DIR / Path(l_meta["target_file"]).name
        pair = CorpusPair.load(str(tr_src_file), str(tgt_file), vref)
        corpus_rows = [
            {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
            for idx in pair.valid_indices
            if idx not in tr_eval_indices
        ]
        pack = NeuralCorpusPack(corpus_rows, device=device, cal_size=200, max_len=128, seed=20261200 + ti)
        assert pack.all_keys == keys_ref, f"Key mismatch on traces {code}!"

        rows = [
            json.loads(line)
            for line in (TRACES_DIR / "data" / "traces" / f"{code}.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        g_srcs, g_txts, g_vids = [], [], []
        d_srcs, d_txts, d_vids, d_keeps, d_chrfs = [], [], [], [], []
        for r in rows:
            src, gld, vid = r["source"], r["gold"], r["verse_id"]
            g_srcs.append(src)
            g_txts.append(gld)
            g_vids.append(vid)
            for g in r["generations"]:
                hyp = g.get("output") or ""
                d_srcs.append(src)
                d_txts.append(hyp)
                d_vids.append(vid)
                d_keeps.append(float(g["keep_fraction"]))
                d_chrfs.append(chrf_pp(hyp, gld))

        t_ext = time.time()
        X_g = pack.extract_matrix(g_srcs, g_txts)
        X_d = pack.extract_matrix(d_srcs, d_txts)
        ext_s = time.time() - t_ext

        g_X_list.append(X_g)
        g_lang_list.append(np.array([code for _ in g_vids]))
        g_vid_list.append(np.array(g_vids))

        d_X_list.append(X_d)
        d_lang_list.append(np.array([code for _ in d_vids]))
        d_vid_list.append(np.array(d_vids))
        d_keep_list.append(np.array(d_keeps, dtype=np.float32))
        d_chrf_list.append(np.array(d_chrfs, dtype=np.float32))

        tot_s = time.time() - t0
        st = dict(pack.stats, ext_s=ext_s, total_s=tot_s)
        all_stats["traces_3"][code] = st
        print(
            f"  [TRACES {ti}/3] {code:4s} | n={len(corpus_rows):5d} | "
            f"R@1={st["cal_clip_r1_200"]:.3f} mlmL={st["mlm_final_loss"]:.2f} | "
            f"drafts={len(d_vids)} golds={len(g_vids)} | tot={tot_s:.1f}s",
            flush=True,
        )

        del pack
        gc.collect()
        torch.cuda.empty_cache()

    X_drafts = np.vstack(d_X_list).astype(np.float32)
    X_golds = np.vstack(g_X_list).astype(np.float32)
    draft_langs = np.concatenate(d_lang_list)
    draft_vids = np.concatenate(d_vid_list)
    draft_keeps = np.concatenate(d_keep_list)
    draft_chrf = np.concatenate(d_chrf_list)
    gold_langs = np.concatenate(g_lang_list)
    gold_vids = np.concatenate(g_vid_list)

    # Verify exact row alignment with traces_v2.npz
    tr_v2 = EXP_DIR / "traces_v2.npz"
    if tr_v2.exists():
        old_tr = np.load(tr_v2, allow_pickle=True)
        assert np.array_equal(draft_langs, old_tr["draft_langs"]), "draft_langs mismatch vs traces_v2.npz!"
        assert np.array_equal(draft_vids, old_tr["draft_verse_ids"]), "draft_verse_ids mismatch vs traces_v2.npz!"
        assert np.allclose(draft_keeps, old_tr["draft_keep_fracs"]), "draft_keep_fracs mismatch vs traces_v2.npz!"
        assert np.array_equal(gold_langs, old_tr["gold_langs"]), "gold_langs mismatch vs traces_v2.npz!"
        assert np.array_equal(gold_vids, old_tr["gold_verse_ids"]), "gold_verse_ids mismatch vs traces_v2.npz!"
        print("  VERIFIED 100% exact row alignment with traces_v2.npz (480 drafts + 120 golds)!", flush=True)

    np.savez_compressed(
        TRACES_OUT,
        keys=np.array(keys_ref),
        X_drafts=X_drafts,
        draft_langs=draft_langs,
        draft_verse_ids=draft_vids,
        draft_keep_fracs=draft_keeps,
        draft_chrf=draft_chrf,
        X_golds=X_golds,
        gold_langs=gold_langs,
        gold_verse_ids=gold_vids,
    )
    print(f"Saved {TRACES_OUT}: X_drafts={X_drafts.shape}, X_golds={X_golds.shape}", flush=True)

    STATS_OUT.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    print(f"\nALL 40 LANGUAGE MODELS EXTRACTED & VERIFIED in {(time.time()-t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
