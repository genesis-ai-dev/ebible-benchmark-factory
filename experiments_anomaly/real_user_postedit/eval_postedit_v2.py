"""Extract V2 algorithmic features + (48,8) relational tensors + 10-shot profiles on 7 real internal private projects."""
from __future__ import annotations

import concurrent.futures
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import sacrebleu
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine_v2 import LanguageModelPackV2, fewshot_10_profile_v2

DATA_PATH = Path("experiments_anomaly/real_user_postedit/private_postedit.json.gz")
OUT_NPZ = Path("experiments_anomaly/real_user_postedit/postedit_v2_features.npz")


def chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip() or not (ref or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def process_project(proj: dict):
    tag = proj["tag"]
    t0 = time.time()
    corpus = proj["corpus"]
    eval_rows = proj["eval"]

    pack = LanguageModelPackV2(corpus, fit_cal=True)
    # Build fast source TF-IDF for top-10 example retrieval (for pure 10-shot mode)
    src_corpus = [r["source"] for r in corpus]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1, max_features=25000)
    X_src = vec.fit_transform(src_corpus)

    ai_feats = []
    ai_rels = []
    hum_feats = []
    hum_rels = []
    ai_fs10 = []
    hum_fs10 = []
    was_edited = []
    post_chrf = []
    tags = []
    domains = []
    langs = []

    eval_srcs = [r["source"] for r in eval_rows]
    Q_src = vec.transform(eval_srcs)
    sim_mat = (Q_src @ X_src.T).toarray()

    for i, r in enumerate(eval_rows):
        src = r["source"]
        ai = r["ai_draft"]
        fin = r["human_final"]
        ed = 1 if r["was_edited"] else 0
        c_score = 100.0 if not ed else chrf_pp(ai, fin)

        fa, ra = pack.extract_with_tensor(src, ai)
        ai_feats.append(fa)
        ai_rels.append(ra)
        if ed:
            fh, rh = pack.extract_with_tensor(src, fin)
        else:
            fh, rh = fa, ra
        hum_feats.append(fh)
        hum_rels.append(rh)

        # Top-10 retrieved examples from disjoint corpus for pure 10-shot test
        sims = sim_mat[i]
        k = min(10, len(corpus))
        top10 = np.argpartition(sims, -k)[-k:]
        top10 = top10[np.argsort(sims[top10])[::-1]]
        ex10 = [corpus[int(j)] for j in top10]

        p_ai = fewshot_10_profile_v2(src, ai, ex10)
        p_hum = fewshot_10_profile_v2(src, fin, ex10) if ed else p_ai
        ai_fs10.append(p_ai)
        hum_fs10.append(p_hum)

        was_edited.append(ed)
        post_chrf.append(c_score)
        tags.append(tag)
        domains.append(proj["domain"])
        langs.append(proj["lang"])

    keys = sorted(ai_feats[0].keys())
    fs10_keys = sorted(ai_fs10[0].keys())
    X_ai = np.array([[fd[k] for k in keys] for fd in ai_feats], dtype=np.float32)
    X_hum = np.array([[fd[k] for k in keys] for fd in hum_feats], dtype=np.float32)
    R_ai = np.stack(ai_rels, axis=0).astype(np.float32)
    R_hum = np.stack(hum_rels, axis=0).astype(np.float32)
    F_ai = np.array([[fd[k] for k in fs10_keys] for fd in ai_fs10], dtype=np.float32)
    F_hum = np.array([[fd[k] for k in fs10_keys] for fd in hum_fs10], dtype=np.float32)

    dt = time.time() - t0
    ed_arr = np.array(was_edited, dtype=np.int32)
    ch_arr = np.array(post_chrf, dtype=np.float32)
    ed_mean_chrf = float(np.mean(ch_arr[ed_arr == 1])) if np.any(ed_arr == 1) else 100.0
    print(
        f"  [{tag:10s}] corpus={len(corpus):5d} | eval={len(eval_rows):4d} "
        f"(acc={int(np.sum(ed_arr==0)):3d}, ed={int(np.sum(ed_arr==1)):4d}, mean_ed_chrf={ed_mean_chrf:5.1f}) | {dt:.1f}s",
        flush=True,
    )
    return (
        tag, keys, fs10_keys, X_ai, X_hum, R_ai, R_hum, F_ai, F_hum,
        ed_arr, ch_arr, np.array(tags), np.array(domains), np.array(langs),
    )


def main():
    t0 = time.time()
    data = json.loads(gzip.decompress(DATA_PATH.read_bytes()).decode("utf-8"))
    projs = [data[k] for k in sorted(data.keys())]
    print(f"Extracting V2 features + rel tensors + 10-shot profiles across {len(projs)} real internal projects...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=7) as ex:
        results = list(ex.map(process_project, projs))

    keys = results[0][1]
    fs10_keys = results[0][2]
    np.savez_compressed(
        OUT_NPZ,
        keys=np.array(keys),
        fs10_keys=np.array(fs10_keys),
        X_ai=np.vstack([r[3] for r in results]),
        X_hum=np.vstack([r[4] for r in results]),
        R_ai=np.concatenate([r[5] for r in results], axis=0),
        R_hum=np.concatenate([r[6] for r in results], axis=0),
        F_ai=np.vstack([r[7] for r in results]),
        F_hum=np.vstack([r[8] for r in results]),
        was_edited=np.concatenate([r[9] for r in results]),
        post_chrf=np.concatenate([r[10] for r in results]),
        tags=np.concatenate([r[11] for r in results]),
        domains=np.concatenate([r[12] for r in results]),
        langs=np.concatenate([r[13] for r in results]),
    )
    print(f"Saved {OUT_NPZ} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
