"""Canonical leak-free evaluation harness, QE-SYNTH-37 generator, and experiment ledger."""
from __future__ import annotations

import datetime as dt
import json
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from ebiblebench.corpus import CorpusPair
from ebiblebench.corruptions import word_spans

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
V3_DIR = Path("benchmark-data/gold-corruption-v3")
TRACES_DIR = Path("benchmark-data/low-resource-traces-v1")
EXP_DIR = Path("experiments_anomaly")
LEDGER_PATH = EXP_DIR / "ledger.jsonl"
QE_SYNTH_PATH = EXP_DIR / "qe_synth_37.jsonl"

BREAK_ORDER = ("human", "wrong_verse", "omit", "neighbor_graft", "name_number", "char_edit")
BREAK_TO_ID = {k: i for i, k in enumerate(BREAK_ORDER)}


def load_language_splits() -> dict[str, Any]:
    v3_meta = json.loads((V3_DIR / "data" / "languages.json").read_text())
    v1_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-v1/data/languages.json").read_text())["languages"]}
    confirm_langs = {l["code"] for l in json.loads(Path("benchmark-data/gold-corruption-confirm-v1/data/languages.json").read_text())["languages"]}
    high_langs = {l["code"] for l in v3_meta["languages"] if l["role"] == "high"}
    sparse_langs = {l["code"] for l in v3_meta["languages"] if l["role"] != "high"}
    return {
        "all_meta": v3_meta,
        "v1_18": v1_langs,
        "confirm_19": confirm_langs,
        "high_10": high_langs,
        "sparse_27": sparse_langs,
    }


def chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def evaluate_v3_predictions(
    scores: np.ndarray,
    preds: np.ndarray,
    y: np.ndarray,
    bt: np.ndarray,
    langs: np.ndarray,
) -> dict[str, Any]:
    splits = load_language_splits()

    def _subset(mask: np.ndarray) -> dict[str, Any]:
        accs = {}
        aucs = {}
        h_mask = mask & (bt == "human")
        for k in BREAK_ORDER:
            m = mask & (bt == k)
            if np.any(m):
                accs[k] = float(np.mean(preds[m] == y[m]))
            if k != "human" and np.any(h_mask) and np.any(m):
                hm = h_mask | m
                yk = (bt[hm] == k).astype(np.int32)
                aucs[k] = float(roc_auc_score(yk, scores[hm]))
        fit50 = 0.5 * (accs["human"] + sum(accs[k] for k in BREAK_ORDER[1:]) / 5.0)
        fit6 = sum(accs.values()) / len(accs)
        mean_auc = float(np.mean(list(aucs.values()))) if aucs else 0.0
        return {
            "fit50": fit50,
            "fit6": fit6,
            "mean5_auroc": mean_auc,
            "accs": accs,
            "aurocs": aucs,
        }

    all_m = np.ones(len(y), dtype=bool)
    high_m = np.array([l in splits["high_10"] for l in langs])
    sparse_m = np.array([l in splits["sparse_27"] for l in langs])
    confirm_m = np.array([l in splits["confirm_19"] for l in langs])
    return {
        "all_37": _subset(all_m),
        "high_10": _subset(high_m),
        "sparse_27": _subset(sparse_m),
        "confirm_19": _subset(confirm_m),
    }


def evaluate_traces_scores(
    draft_quality_scores: dict[str, list[dict[str, Any]]],
    gold_quality_scores: dict[str, list[float]] | None = None,
) -> dict[str, Any]:
    """Evaluate reference-free QE correlation, Best-of-4 reranking gain, and Draft-vs-Gold AUROC.

    draft_quality_scores[lang] = list of dicts: {verse_id, keep_fraction, score (higher=better), chrf}
    gold_quality_scores[lang] = list of float (higher=better) for the 40 gold verses
    """
    per_lang = {}
    for code, rows in sorted(draft_quality_scores.items()):
        sc = np.array([r["score"] for r in rows], dtype=np.float64)
        ch = np.array([r["chrf"] for r in rows], dtype=np.float64)
        sp = float(spearmanr(sc, ch).statistic) if np.std(sc) > 1e-12 else 0.0
        pe = float(pearsonr(sc, ch).statistic) if np.std(sc) > 1e-12 else 0.0

        # Best-of-4 reranking per verse
        by_v: dict[str, list[dict]] = {}
        for r in rows:
            by_v.setdefault(r["verse_id"], []).append(r)
        picked = []
        mean_all = []
        oracle = []
        keep100 = []
        pairwise_ok = 0
        pairwise_tot = 0
        for vid, grp in by_v.items():
            best_pred = max(grp, key=lambda x: x["score"])
            picked.append(best_pred["chrf"])
            mean_all.append(float(np.mean([x["chrf"] for x in grp])))
            oracle.append(max(x["chrf"] for x in grp))
            k100 = [x["chrf"] for x in grp if abs(x["keep_fraction"] - 1.0) < 1e-6]
            if k100:
                keep100.append(k100[0])
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    if abs(grp[i]["chrf"] - grp[j]["chrf"]) >= 2.0:
                        pairwise_tot += 1
                        if (grp[i]["score"] - grp[j]["score"]) * (grp[i]["chrf"] - grp[j]["chrf"]) > 0:
                            pairwise_ok += 1

        mean_picked = float(np.mean(picked))
        mean_rand = float(np.mean(mean_all))
        mean_oracle = float(np.mean(oracle))
        headroom = (mean_picked - mean_rand) / max(1e-6, mean_oracle - mean_rand)

        auc_vs_gold = None
        if gold_quality_scores and code in gold_quality_scores:
            gs = np.array(gold_quality_scores[code], dtype=np.float64)
            # Lower quality score = more anomalous (draft)
            auc_vs_gold = float(roc_auc_score(
                np.concatenate([np.zeros(len(gs)), np.ones(len(sc))]),
                np.concatenate([-gs, -sc]),
            ))

        per_lang[code] = {
            "spearman": sp,
            "pearson": pe,
            "pairwise_acc": pairwise_ok / max(1, pairwise_tot),
            "rerank_chrf": mean_picked,
            "random_chrf": mean_rand,
            "keep100_chrf": float(np.mean(keep100)) if keep100 else mean_rand,
            "oracle_chrf": mean_oracle,
            "rerank_gain_over_rand": mean_picked - mean_rand,
            "oracle_headroom_pct": 100.0 * headroom,
            "draft_vs_gold_auroc": auc_vs_gold,
        }

    macro = {
        "spearman": float(np.mean([v["spearman"] for v in per_lang.values()])),
        "pearson": float(np.mean([v["pearson"] for v in per_lang.values()])),
        "pairwise_acc": float(np.mean([v["pairwise_acc"] for v in per_lang.values()])),
        "rerank_gain_over_rand": float(np.mean([v["rerank_gain_over_rand"] for v in per_lang.values()])),
        "oracle_headroom_pct": float(np.mean([v["oracle_headroom_pct"] for v in per_lang.values()])),
    }
    if all(v["draft_vs_gold_auroc"] is not None for v in per_lang.values()):
        macro["draft_vs_gold_auroc"] = float(np.mean([v["draft_vs_gold_auroc"] for v in per_lang.values()]))
    return {"macro": macro, "by_language": per_lang}


def log_experiment(entry: dict[str, Any]) -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    record = {"timestamp": dt.datetime.now(dt.timezone.utc).isoformat(), **entry}
    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_qe_synth_37(force: bool = False) -> Path:
    """Build QE-SYNTH-37: multi-level progressive degradation benchmark across all 37 languages.

    Uses the 80 eval verses per language; donor slices come ONLY from valid_indices - eval_indices.
    Generates 8 quality tiers per verse (~23,680 rows) with exact ground-truth chrF++ (0..100).
    """
    if QE_SYNTH_PATH.exists() and not force:
        n = sum(1 for _ in QE_SYNTH_PATH.open("r", encoding="utf-8"))
        print(f"QE-SYNTH-37 already exists: {QE_SYNTH_PATH} ({n} rows)")
        return QE_SYNTH_PATH

    splits = load_language_splits()
    v3_meta = splits["all_meta"]
    verses = json.loads((V3_DIR / "data" / "verses.json").read_text())["verses"]
    eval_indices = [v["index"] for v in verses]
    eval_set = set(eval_indices)
    src_file = CORPUS_DIR / Path(v3_meta["source"]["file"]).name
    vref = CORPUS_DIR / "vref.txt"

    rng = random.Random(20261127)
    rows_out = []

    for l in v3_meta["languages"]:
        code = l["code"]
        tgt_file = CORPUS_DIR / Path(l["target_file"]).name
        pair = CorpusPair.load(str(src_file), str(tgt_file), vref)
        donor_pool = [idx for idx in pair.valid_indices if idx not in eval_set]

        for v in verses:
            idx = v["index"]
            vid = v["verse_id"]
            src = pair.source_lines[idx]
            gold = pair.target_lines[idx]
            if not src.strip() or not gold.strip():
                continue
            words = gold.split()
            n_w = len(words)
            donor1 = pair.target_lines[rng.choice(donor_pool)]
            donor2 = pair.target_lines[rng.choice(donor_pool)]
            d_words = donor1.split()

            cands = []
            # 1. Clean gold (chrF++ = 100)
            cands.append(("clean", gold))

            # 2. Light drop (~15% words dropped)
            if n_w >= 4:
                keep_n = max(1, int(round(n_w * 0.85)))
                drop_idxs = set(rng.sample(range(n_w), n_w - keep_n))
                cands.append(("drop15", " ".join(w for i, w in enumerate(words) if i not in drop_idxs)))

            # 3. Medium drop (~35% words dropped, contiguous suffix or scattered)
            if n_w >= 4:
                cut = max(1, int(round(n_w * 0.65)))
                cands.append(("trunc35", " ".join(words[:cut])))

            # 4. Word blend (~30% words replaced by donor words)
            if n_w >= 4 and len(d_words) >= 3:
                out_w = list(words)
                n_rep = max(1, int(round(n_w * 0.30)))
                for pos in rng.sample(range(n_w), n_rep):
                    out_w[pos] = rng.choice(d_words)
                cands.append(("blend30", " ".join(out_w)))

            # 5. Half splice (first half gold + second half donor)
            if n_w >= 4 and len(d_words) >= 4:
                h1 = words[: n_w // 2]
                h2 = d_words[len(d_words) // 2 :]
                cands.append(("splice50", " ".join(h1 + h2)))

            # 6. Heavy drop + char noise (~60% dropped + 2 char edits)
            if n_w >= 5:
                sub = words[: max(2, int(round(n_w * 0.4)))]
                txt = " ".join(sub)
                if len(txt) >= 6:
                    p = rng.randrange(1, len(txt) - 1)
                    txt = txt[:p] + txt[p + 1 :]
                cands.append(("heavy60", txt))

            # 7. Repetition hallucination loop (first 3 words repeated)
            if n_w >= 4:
                chunk = " ".join(words[: min(4, n_w)])
                cands.append(("rep_loop", " ".join([chunk] * 3)))

            # 8. Full wrong verse
            cands.append(("wrong_verse", donor2))

            for kind, cand_text in cands:
                rows_out.append({
                    "language": code,
                    "role": l["role"],
                    "index": idx,
                    "verse_id": vid,
                    "kind": kind,
                    "source": src,
                    "candidate": cand_text,
                    "chrf": round(chrf_pp(cand_text, gold), 4),
                })

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    with QE_SYNTH_PATH.open("w", encoding="utf-8") as fh:
        for r in rows_out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Generated QE-SYNTH-37: {len(rows_out)} rows across {len(v3_meta['languages'])} languages -> {QE_SYNTH_PATH}")
    return QE_SYNTH_PATH


if __name__ == "__main__":
    generate_qe_synth_37()
