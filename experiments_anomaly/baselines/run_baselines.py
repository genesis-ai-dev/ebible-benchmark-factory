"""Track 4: External Pretrained QE & Multilingual Baselines on gold-corruption-v3 & low-resource-traces-v1.

Models evaluated on GPU 0 (bf16, batched, deduplicated text encoding):
  1. sentence-transformers/LaBSE        (109-lang bitext alignment encoder)
  2. BAAI/bge-m3                        (100+ lang modern dense multilingual encoder)
  3. cis-lmu/glot500-base               (500-lang low-resource multilingual encoder, mean-pooled)
  4. Unbabel/wmt20-comet-qe-da          (WMT20 COMET-QE ReferencelessRegression, XLM-R-large + scalar mix + FFN)
  5. facebook/nllb-200-distilled-600M   (200-lang NMT encoder, mean-pooled excluding lang token)

Outputs:
  - experiments_anomaly/baselines/v3_baselines.npz
  - experiments_anomaly/baselines/traces_baselines.json
  - experiments_anomaly/baselines/summary_report.json
  - Appends verified entries to experiments_anomaly/ledger.jsonl via harness.log_experiment
"""
from __future__ import annotations

import gc
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from scipy.stats import pearsonr, spearmanr
from sklearn.model_selection import GroupKFold
from transformers import AutoConfig, AutoModel, AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments_anomaly"))

from ebiblebench import corruption_fitness as cf
import harness

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
V3_DIR = ROOT / "benchmark-data" / "gold-corruption-v3"
TRACES_DIR = ROOT / "benchmark-data" / "low-resource-traces-v1"
V3_FEAT_CACHE = ROOT / "experiments_anomaly" / "v3_features.npz"
OUT_DIR = ROOT / "experiments_anomaly" / "baselines"
CAL_GOLD_N = 200
CAL_SEED = 42

# Exact FLORES/NLLB-200 codes for the 10 HIGH-10 languages; None for FLORES-absent languages
NLLB_LANG_MAP = {
    "eng": "eng_Latn",
    "deu": "deu_Latn",
    "spa": "spa_Latn",
    "hin": "hin_Deva",
    "fra": "fra_Latn",
    "ukr": "ukr_Cyrl",
    "guj": "guj_Gujr",
    "tgl": "tgl_Latn",
    "hau": "hau_Latn",
    "ckb": "ckb_Arab",
    "ces": "ces_Latn",
}


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = float(pearsonr(a, b).statistic)
    return 0.0 if np.isnan(v) else v


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    v = float(spearmanr(a, b).statistic)
    return 0.0 if np.isnan(v) else v


def load_v3_dataset() -> dict[str, Any]:
    """Load gold-corruption-v3 in exact v3_features.npz row order + 200 held-out gold pairs/lang."""
    t0 = time.time()
    langs_meta = json.loads((V3_DIR / "data" / "languages.json").read_text())
    verses = json.loads((V3_DIR / "data" / "verses.json").read_text())["verses"]
    eval_indices = {v["index"] for v in verses}
    src_file = CORPUS_DIR / Path(langs_meta["source"]["file"]).name
    vref = CORPUS_DIR / "vref.txt"

    sources, candidates, ys, bts, langs = [], [], [], [], []
    cal_pairs: dict[str, list[tuple[str, str]]] = {}

    rng = random.Random(CAL_SEED)
    for l in langs_meta["languages"]:
        code = l["code"]
        l_local = dict(l, target_file=str(CORPUS_DIR / Path(l["target_file"]).name))
        items = cf._items_for_language(
            l_local,
            source_file=str(src_file),
            vref=vref,
            eval_indices=eval_indices,
            rows_path=V3_DIR / "data" / "corruptions" / f"{code}.jsonl",
        )
        for it in items:
            sources.append(it.source)
            candidates.append(it.text)
            ys.append(1 if it.should_flag else 0)
            bts.append(it.break_type)
            langs.append(code)

        # Deterministic 200 held-out gold pairs strictly from corpus (excludes eval_indices)
        corpus_rows = list(items[0].corpus)
        n_sample = min(CAL_GOLD_N, len(corpus_rows))
        picked = rng.sample(corpus_rows, n_sample)
        cal_pairs[code] = [(r["source"], r["gold"]) for r in picked]

    y_arr = np.array(ys, dtype=np.int32)
    bt_arr = np.array(bts)
    lang_arr = np.array(langs)

    # Verify exact row alignment with v3_features.npz
    ref = np.load(V3_FEAT_CACHE, allow_pickle=True)
    assert np.array_equal(y_arr, ref["y"]), "v3 y mismatch vs v3_features.npz!"
    assert np.array_equal(bt_arr, ref["bt"]), "v3 bt mismatch vs v3_features.npz!"
    assert np.array_equal(lang_arr, ref["langs"]), "v3 langs mismatch vs v3_features.npz!"

    print(f"[DATA] Loaded V3-37: {len(y_arr)} rows (verified exact match to v3_features.npz) + "
          f"{sum(len(v) for v in cal_pairs.values())} cal gold pairs in {time.time()-t0:.1f}s", flush=True)
    return {
        "sources": sources,
        "candidates": candidates,
        "y": y_arr,
        "bt": bt_arr,
        "langs": lang_arr,
        "cal_pairs": cal_pairs,
    }


def load_traces_dataset() -> dict[str, Any]:
    """Load low-resource-traces-v1 (aii, sus, gun): 480 drafts + 120 human golds + 10-shot examples."""
    meta = json.loads((TRACES_DIR / "data" / "languages.json").read_text())
    by_lang: dict[str, dict[str, Any]] = {}
    for l in meta["languages"]:
        code = l["code"]
        rows = [json.loads(line) for line in (TRACES_DIR / "data" / "traces" / f"{code}.jsonl").open("r", encoding="utf-8")]
        drafts = []
        golds = []
        for r in rows:
            src = r["source"]
            gld = r["gold"]
            vid = r["verse_id"]
            # Use keep_fraction=1.0 examples for human gold 10-shot RSA (matches test_traces_v1.py)
            ex_100 = [g for g in r["generations"] if abs(g["keep_fraction"] - 1.0) < 1e-6][0]["examples"]
            golds.append({
                "verse_id": vid,
                "source": src,
                "gold": gld,
                "examples": [(e["source"], e["gold"]) for e in ex_100],
            })
            for g in r["generations"]:
                hyp = g.get("output") or ""
                drafts.append({
                    "verse_id": vid,
                    "keep_fraction": float(g["keep_fraction"]),
                    "source": src,
                    "candidate": hyp,
                    "gold": gld,
                    "chrf": harness.chrf_pp(hyp, gld),
                    "examples": [(e["source"], e["gold"]) for e in g["examples"]],
                })
        by_lang[code] = {"meta": l, "drafts": drafts, "golds": golds}
    print(f"[DATA] Loaded TRACES-3: {sum(len(v['drafts']) for v in by_lang.values())} drafts, "
          f"{sum(len(v['golds']) for v in by_lang.values())} golds", flush=True)
    return by_lang


# ----------------------------- Model Wrappers -----------------------------

def encode_unique_texts(texts: list[str], encode_fn, batch_size: int = 128) -> dict[str, np.ndarray]:
    """Deduplicate texts, sort by length for minimal padding, encode in batches, return dict text -> vec."""
    uniq = sorted(set(texts), key=len)
    vecs = np.empty((len(uniq),), dtype=object)
    out_chunks = []
    for i in range(0, len(uniq), batch_size):
        batch = uniq[i : i + batch_size]
        emb = encode_fn(batch)
        out_chunks.append(emb)
    all_embs = np.vstack(out_chunks).astype(np.float32)
    return {t: all_embs[i] for i, t in enumerate(uniq)}


class SentenceTransformerEncoder:
    def __init__(self, model_name: str, batch_size: int = 128):
        from sentence_transformers import SentenceTransformer
        self.model_name = model_name
        self.batch_size = batch_size
        print(f"\n[LOAD] SentenceTransformer: {model_name}", flush=True)
        self.model = SentenceTransformer(
            model_name,
            device="cuda",
            model_kwargs={"dtype": torch.bfloat16},
        )
        self.model.eval()

    def encode_map(self, texts: list[str]) -> dict[str, np.ndarray]:
        uniq = sorted(set(texts), key=len)
        with torch.no_grad():
            embs = self.model.encode(
                uniq,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            ).astype(np.float32)
        return {t: embs[i] for i, t in enumerate(uniq)}

    def close(self):
        del self.model
        gc.collect()
        torch.cuda.empty_cache()


class MeanPoolHFEcoder:
    """Mean-pooled L2-normalized HuggingFace encoder (e.g. cis-lmu/glot500-base)."""
    def __init__(self, model_name: str, batch_size: int = 128, max_length: int = 256):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        print(f"\n[LOAD] MeanPoolHF: {model_name}", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16).cuda().eval()

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        enc = self.tok(
            batch,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.model(**enc).last_hidden_state.float()
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            emb = F.normalize(emb, dim=-1)
        return emb.cpu().numpy()

    def encode_map(self, texts: list[str]) -> dict[str, np.ndarray]:
        return encode_unique_texts(texts, self._encode_batch, batch_size=self.batch_size)

    def close(self):
        del self.model, self.tok
        gc.collect()
        torch.cuda.empty_cache()


class NLLBEncoder:
    """facebook/nllb-200-distilled-600M encoder, mean-pooled excluding lang prefix token 0."""
    def __init__(self, model_name: str = "facebook/nllb-200-distilled-600M", batch_size: int = 128, max_length: int = 256):
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_length = max_length
        print(f"\n[LOAD] NLLB Encoder: {model_name}", flush=True)
        self.tok = AutoTokenizer.from_pretrained(model_name)
        full = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=torch.bfloat16)
        self.encoder = full.model.encoder.cuda().eval()
        del full
        gc.collect()
        torch.cuda.empty_cache()

    def encode_lang_texts(self, pairs_lang_text: list[tuple[str, str]]) -> dict[tuple[str, str], np.ndarray]:
        """Encode unique (nllb_lang_code, text) pairs cleanly."""
        by_lang: dict[str, list[str]] = {}
        for lc, txt in set(pairs_lang_text):
            by_lang.setdefault(lc, []).append(txt)

        out: dict[tuple[str, str], np.ndarray] = {}
        for lc, txts in by_lang.items():
            txts_sorted = sorted(txts, key=len)
            self.tok.src_lang = lc
            chunks = []
            for i in range(0, len(txts_sorted), self.batch_size):
                batch = txts_sorted[i : i + self.batch_size]
                enc = self.tok(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                ).to("cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = self.encoder(**enc).last_hidden_state.float()
                    mask = enc["attention_mask"].clone().float()
                    # Exclude position 0 (language code token) if sequence has >1 token
                    if mask.shape[1] > 1:
                        has_more = (mask.sum(dim=1) > 1.5)
                        mask[has_more, 0] = 0.0
                    mask = mask.unsqueeze(-1)
                    emb = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                    emb = F.normalize(emb, dim=-1)
                chunks.append(emb.cpu().numpy())
            embs = np.vstack(chunks).astype(np.float32)
            for t, v in zip(txts_sorted, embs):
                out[(lc, t)] = v
        return out

    def close(self):
        del self.encoder, self.tok
        gc.collect()
        torch.cuda.empty_cache()


class CometQEEncoder:
    """Exact pure-PyTorch Unbabel/wmt20-comet-qe-da (ReferencelessRegression).

    Matches official Unbabel/COMET ReferencelessRegression:
      - xlm-roberta-large encoder (25 hidden states)
      - ScalarMix layerwise attention (softmax(scalar_parameters) * gamma)
      - Average pooling over non-padding tokens
      - Feature concat: [mt, src, mt * src, |mt - src|] -> 2-layer Tanh FFN -> scalar DA score
    """
    def __init__(self, batch_size: int = 64, max_length: int = 256):
        self.batch_size = batch_size
        self.max_length = max_length
        print("\n[LOAD] Unbabel/wmt20-comet-qe-da (pure PyTorch ReferencelessRegression)", flush=True)
        ckpt_path = hf_hub_download("Unbabel/wmt20-comet-qe-da", "checkpoints/model.ckpt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = ckpt["state_dict"]

        self.tok = AutoTokenizer.from_pretrained("xlm-roberta-large")
        cfg = AutoConfig.from_pretrained("xlm-roberta-large")
        enc = AutoModel.from_config(cfg)
        enc_sd = {k[len("encoder.model."):]: v for k, v in sd.items() if k.startswith("encoder.model.")}
        enc.load_state_dict(enc_sd, strict=False)
        self.enc = enc.to(dtype=torch.bfloat16, device="cuda").eval()

        scalar_params = torch.cat([sd[f"layerwise_attention.scalar_parameters.{i}"] for i in range(25)]).float().cuda()
        self.gamma = sd["layerwise_attention.gamma"].float().cuda()
        self.normed_w = F.softmax(scalar_params, dim=0)

        self.ff = nn.Sequential(
            nn.Linear(4096, 2048), nn.Tanh(), nn.Identity(),
            nn.Linear(2048, 1024), nn.Tanh(), nn.Identity(),
            nn.Linear(1024, 1),
        )
        ff_sd = {k[len("estimator.ff."):]: v for k, v in sd.items() if k.startswith("estimator.ff.")}
        self.ff.load_state_dict(ff_sd, strict=True)
        self.ff = self.ff.cuda().eval()

    def _encode_batch(self, batch: list[str]) -> np.ndarray:
        enc = self.tok(
            batch,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        ).to("cuda")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = self.enc(**enc, output_hidden_states=True)
            hs = torch.stack(out.hidden_states, dim=0).float()
            mix = self.gamma * torch.einsum("k,kbld->bld", self.normed_w, hs)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            emb = (mix * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        return emb.cpu().numpy()

    def encode_map(self, texts: list[str]) -> dict[str, np.ndarray]:
        return encode_unique_texts(texts, self._encode_batch, batch_size=self.batch_size)

    def score_pairs(self, src_embs: np.ndarray, mt_embs: np.ndarray, batch_size: int = 2048) -> np.ndarray:
        """Run the COMET-QE regression head on (src_embs, mt_embs) in batches."""
        scores = []
        n = len(src_embs)
        with torch.no_grad():
            for i in range(0, n, batch_size):
                es = torch.from_numpy(src_embs[i : i + batch_size]).cuda()
                et = torch.from_numpy(mt_embs[i : i + batch_size]).cuda()
                feat = torch.cat([et, es, et * es, (et - es).abs()], dim=1)
                s = self.ff(feat).squeeze(-1)
                scores.append(s.cpu().numpy())
        return np.concatenate(scores).astype(np.float32)

    def close(self):
        del self.enc, self.ff, self.tok
        gc.collect()
        torch.cuda.empty_cache()


# ----------------------------- Evaluation Helpers -----------------------------

def compute_z_anomaly(raw_quality: np.ndarray, langs: np.ndarray, cal_scores_by_lang: dict[str, np.ndarray]):
    """Per-language z-scored anomaly: -(q - mu_lang) / sigma_lang (higher = more anomalous)."""
    anom_z = np.zeros_like(raw_quality, dtype=np.float32)
    cal_stats = {}
    for code, vals in cal_scores_by_lang.items():
        mu = float(np.mean(vals))
        sd = max(float(np.std(vals)), 1e-4)
        cal_stats[code] = (mu, sd)
        m = (langs == code)
        anom_z[m] = -(raw_quality[m] - mu) / sd
    return anom_z, cal_stats


def eval_v3_groupkfold(anom_scores: np.ndarray, y: np.ndarray, bt: np.ndarray, langs: np.ndarray) -> dict[str, Any]:
    """5-fold GroupKFold threshold calibration optimizing 50/50 strictly on training folds."""
    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y), dtype=np.int32)
    fold_thrs = []

    for tr, va in gkf.split(anom_scores, y, groups=langs):
        s_tr = anom_scores[tr]
        y_tr = y[tr]
        bt_tr = bt[tr]
        # Candidate thresholds over quantiles of training fold
        thrs = np.unique(np.quantile(s_tr, np.linspace(0.01, 0.99, 393)))
        h_mask = (bt_tr == "human")
        b_masks = [bt_tr == k for k in harness.BREAK_ORDER[1:]]

        best_thr = float(thrs[0])
        best_val = -1.0
        for thr in thrs:
            p = (s_tr >= thr).astype(np.int32)
            acc_h = float(np.mean(p[h_mask] == 0))
            acc_b = sum(float(np.mean(p[bm] == 1)) for bm in b_masks) / 5.0
            fit50 = 0.5 * (acc_h + acc_b)
            if fit50 > best_val:
                best_val = fit50
                best_thr = float(thr)
        fold_thrs.append(best_thr)
        oof_preds[va] = (anom_scores[va] >= best_thr).astype(np.int32)

    res = harness.evaluate_v3_predictions(anom_scores, oof_preds, y, bt, langs)
    res["fold_thresholds"] = fold_thrs
    return res


def compute_10shot_rsa_scores(
    e_s: np.ndarray,
    e_t: np.ndarray,
    E_s: np.ndarray,
    E_t: np.ndarray,
) -> dict[str, float]:
    """10-shot Representational Similarity Analysis in L2-normalized embedding space."""
    # Ensure unit norm
    e_s = e_s / (np.linalg.norm(e_s) + 1e-12)
    e_t = e_t / (np.linalg.norm(e_t) + 1e-12)
    E_s = E_s / (np.linalg.norm(E_s, axis=1, keepdims=True) + 1e-12)
    E_t = E_t / (np.linalg.norm(E_t, axis=1, keepdims=True) + 1e-12)

    ps = E_s @ e_s  # (10,)
    pt = E_t @ e_t  # (10,)

    r_p = safe_pearson(ps, pt)
    r_s = safe_spearman(ps, pt)
    mean_tgt = float(np.mean(pt))
    order = np.argsort(ps)
    echo_gap = float(np.mean(pt[order[-3:]]) - np.mean(pt[order[:3]]))
    # Source-weighted target similarity (positive weights)
    w = np.maximum(ps - np.min(ps) + 1e-3, 1e-3)
    w_tgt = float(np.sum(w * pt) / np.sum(w))
    # Simple parameter-free combo of relational alignment + target-space coherence
    combo = 0.5 * r_p + 0.5 * mean_tgt
    return {
        "rsa_pearson": r_p,
        "rsa_spearman": r_s,
        "rsa_mean_tgt": mean_tgt,
        "rsa_echo_gap": echo_gap,
        "rsa_weighted_tgt": w_tgt,
        "rsa_combo": combo,
    }


def eval_traces_for_model(
    traces_data: dict[str, Any],
    get_vec_fn,
    get_raw_pair_score_fn,
) -> dict[str, Any]:
    """Compute raw quality scores AND 10-shot embedding RSA scores on TRACES-3 and run harness eval."""
    variants = ["raw", "rsa_pearson", "rsa_spearman", "rsa_mean_tgt", "rsa_echo_gap", "rsa_weighted_tgt", "rsa_combo"]
    draft_scores = {v: {} for v in variants}
    gold_scores = {v: {} for v in variants}
    raw_items_dump = {}

    for code, bundle in traces_data.items():
        for v in variants:
            draft_scores[v][code] = []
            gold_scores[v][code] = []
        raw_items_dump[code] = {"golds": [], "drafts": []}

        for g in bundle["golds"]:
            raw_q = float(get_raw_pair_score_fn(code, g["source"], g["gold"]))
            e_s = get_vec_fn("eng", g["source"])
            e_t = get_vec_fn(code, g["gold"])
            E_s = np.stack([get_vec_fn("eng", s_ex) for s_ex, _ in g["examples"]], axis=0)
            E_t = np.stack([get_vec_fn(code, t_ex) for _, t_ex in g["examples"]], axis=0)
            rsa = compute_10shot_rsa_scores(e_s, e_t, E_s, E_t)

            gold_scores["raw"][code].append(raw_q)
            for k, val in rsa.items():
                gold_scores[k][code].append(val)
            raw_items_dump[code]["golds"].append({"verse_id": g["verse_id"], "raw": raw_q, **rsa})

        for d in bundle["drafts"]:
            raw_q = float(get_raw_pair_score_fn(code, d["source"], d["candidate"]))
            e_s = get_vec_fn("eng", d["source"])
            e_t = get_vec_fn(code, d["candidate"])
            E_s = np.stack([get_vec_fn("eng", s_ex) for s_ex, _ in d["examples"]], axis=0)
            E_t = np.stack([get_vec_fn(code, t_ex) for _, t_ex in d["examples"]], axis=0)
            rsa = compute_10shot_rsa_scores(e_s, e_t, E_s, E_t)

            base = {"verse_id": d["verse_id"], "keep_fraction": d["keep_fraction"], "chrf": d["chrf"]}
            draft_scores["raw"][code].append({**base, "score": raw_q})
            for k, val in rsa.items():
                draft_scores[k][code].append({**base, "score": val})
            raw_items_dump[code]["drafts"].append({**base, "raw": raw_q, **rsa})

    evals = {}
    for v in variants:
        evals[v] = harness.evaluate_traces_scores(draft_scores[v], gold_scores[v])
    return {"evals": evals, "items": raw_items_dump}


def collect_all_texts(v3: dict[str, Any], traces: dict[str, Any]) -> list[str]:
    texts = list(v3["sources"]) + list(v3["candidates"])
    for pairs in v3["cal_pairs"].values():
        for s, t in pairs:
            texts.append(s)
            texts.append(t)
    for bundle in traces.values():
        for g in bundle["golds"]:
            texts.append(g["source"])
            texts.append(g["gold"])
            for s, t in g["examples"]:
                texts.append(s)
                texts.append(t)
        for d in bundle["drafts"]:
            texts.append(d["source"])
            texts.append(d["candidate"])
            for s, t in d["examples"]:
                texts.append(s)
                texts.append(t)
    return texts


def print_v3_row(label: str, ev: dict[str, Any]):
    a, h, s, c = ev["all_37"], ev["high_10"], ev["sparse_27"], ev["confirm_19"]
    print(
        f"  {label:28s} | ALL37 50/50={a['fit50']:.4f} AUC5={a['mean5_auroc']:.4f} | "
        f"HIGH10 50/50={h['fit50']:.4f} AUC5={h['mean5_auroc']:.4f} | "
        f"SPARSE27 50/50={s['fit50']:.4f} AUC5={s['mean5_auroc']:.4f} | "
        f"CONF19 50/50={c['fit50']:.4f} AUC5={c['mean5_auroc']:.4f}",
        flush=True,
    )
    for split_name, sub in [("HIGH-10", h), ("SPARSE-27", s)]:
        au = sub["aurocs"]
        print(
            f"      {split_name:9s} AUROCs: wrg={au['wrong_verse']:.4f} omt={au['omit']:.4f} "
            f"grf={au['neighbor_graft']:.4f} nam={au['name_number']:.4f} typ={au['char_edit']:.4f}",
            flush=True,
        )


def print_traces_summary(model_key: str, tr_res: dict[str, Any]):
    print(f"  [TRACES-3] {model_key}:", flush=True)
    for v in ["raw", "rsa_pearson", "rsa_spearman", "rsa_mean_tgt", "rsa_echo_gap", "rsa_weighted_tgt", "rsa_combo"]:
        m = tr_res["evals"][v]["macro"]
        bl = tr_res["evals"][v]["by_language"]
        print(
            f"    {v:16s} | Macro Sp={m['spearman']:+.4f} Pe={m['pearson']:+.4f} Pair={m['pairwise_acc']:.4f} "
            f"Bo4={m['rerank_gain_over_rand']:+.2f} ({m['oracle_headroom_pct']:+5.1f}% orac) "
            f"DvG={m['draft_vs_gold_auroc']:.4f} | "
            f"aii={bl['aii']['spearman']:+.3f} sus={bl['sus']['spearman']:+.3f} gun={bl['gun']['spearman']:+.3f}",
            flush=True,
        )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')} | GPU={torch.cuda.get_device_name(0)}", flush=True)

    v3 = load_v3_dataset()
    traces = load_traces_dataset()
    all_texts = collect_all_texts(v3, traces)
    print(f"[DATA] Total texts across V3+Cal+Traces: {len(all_texts)} (unique={len(set(all_texts))})", flush=True)

    npz_payload: dict[str, Any] = {
        "y": v3["y"],
        "bt": v3["bt"],
        "langs": v3["langs"],
    }
    traces_dump: dict[str, Any] = {}
    summary_report: dict[str, Any] = {"v3": {}, "traces": {}}

    # ---------------- 1, 2, 3: Embedding Cosine Models ----------------
    emb_specs = [
        ("labse", "sentence-transformers/LaBSE", "st", 128),
        ("bge_m3", "BAAI/bge-m3", "st", 128),
        ("glot500", "cis-lmu/glot500-base", "mean_hf", 128),
    ]

    for key, repo, kind, bs in emb_specs:
        t0 = time.time()
        enc = SentenceTransformerEncoder(repo, batch_size=bs) if kind == "st" else MeanPoolHFEcoder(repo, batch_size=bs)
        t_load = time.time() - t0
        t1 = time.time()
        vec_map = enc.encode_map(all_texts)
        t_enc = time.time() - t1
        enc.close()
        print(f"[{key}] load={t_load:.1f}s encode={t_enc:.1f}s ({len(vec_map)} unique strings)", flush=True)

        # V3 raw cosine similarity
        src_mat = np.stack([vec_map[s] for s in v3["sources"]], axis=0)
        cand_mat = np.stack([vec_map[c] for c in v3["candidates"]], axis=0)
        v3_raw_q = np.sum(src_mat * cand_mat, axis=1).astype(np.float32)

        cal_by_lang = {}
        for code, pairs in v3["cal_pairs"].items():
            s_m = np.stack([vec_map[s] for s, _ in pairs], axis=0)
            g_m = np.stack([vec_map[g] for _, g in pairs], axis=0)
            cal_by_lang[code] = np.sum(s_m * g_m, axis=1).astype(np.float32)

        v3_anom_raw = -v3_raw_q
        v3_anom_z, cal_stats = compute_z_anomaly(v3_raw_q, v3["langs"], cal_by_lang)

        ev_raw = eval_v3_groupkfold(v3_anom_raw, v3["y"], v3["bt"], v3["langs"])
        ev_z = eval_v3_groupkfold(v3_anom_z, v3["y"], v3["bt"], v3["langs"])
        print_v3_row(f"{key} (raw -cos)", ev_raw)
        print_v3_row(f"{key} (z-scored)", ev_z)

        npz_payload[f"{key}_raw_q"] = v3_raw_q
        npz_payload[f"{key}_anom_raw"] = v3_anom_raw
        npz_payload[f"{key}_anom_z"] = v3_anom_z
        summary_report["v3"][f"{key}_raw"] = ev_raw
        summary_report["v3"][f"{key}_z"] = ev_z

        # TRACES-3 raw + 10-shot embedding RSA
        tr_res = eval_traces_for_model(
            traces,
            get_vec_fn=lambda lang, txt, vm=vec_map: vm[txt],
            get_raw_pair_score_fn=lambda lang, s, c, vm=vec_map: float(np.dot(vm[s], vm[c])),
        )
        print_traces_summary(key, tr_res)
        traces_dump[key] = tr_res
        summary_report["traces"][key] = tr_res["evals"]

    # ---------------- 4: COMET-QE (Unbabel/wmt20-comet-qe-da) ----------------
    t0 = time.time()
    comet = CometQEEncoder(batch_size=64, max_length=256)
    t_load = time.time() - t0
    t1 = time.time()
    c_map = comet.encode_map(all_texts)
    t_enc = time.time() - t1

    # Score V3 pairs + cal pairs via FFN head
    v3_src_e = np.stack([c_map[s] for s in v3["sources"]], axis=0)
    v3_cand_e = np.stack([c_map[c] for c in v3["candidates"]], axis=0)
    v3_raw_q = comet.score_pairs(v3_src_e, v3_cand_e)

    cal_by_lang = {}
    for code, pairs in v3["cal_pairs"].items():
        s_m = np.stack([c_map[s] for s, _ in pairs], axis=0)
        g_m = np.stack([c_map[g] for _, g in pairs], axis=0)
        cal_by_lang[code] = comet.score_pairs(s_m, g_m)

    # Pre-score TRACES pairs while FFN is on GPU
    tr_pair_cache: dict[tuple[str, str], float] = {}
    tr_pairs_list = []
    for code, bundle in traces.items():
        for g in bundle["golds"]:
            tr_pairs_list.append((g["source"], g["gold"]))
        for d in bundle["drafts"]:
            tr_pairs_list.append((d["source"], d["candidate"]))
    uniq_tr_pairs = list(set(tr_pairs_list))
    ts_e = np.stack([c_map[s] for s, _ in uniq_tr_pairs], axis=0)
    tt_e = np.stack([c_map[t] for _, t in uniq_tr_pairs], axis=0)
    t_scores = comet.score_pairs(ts_e, tt_e)
    for pair, sc in zip(uniq_tr_pairs, t_scores.tolist()):
        tr_pair_cache[pair] = sc

    comet.close()
    print(f"[comet_qe] load={t_load:.1f}s encode={t_enc:.1f}s ({len(c_map)} unique strings)", flush=True)

    v3_anom_raw = -v3_raw_q
    v3_anom_z, _ = compute_z_anomaly(v3_raw_q, v3["langs"], cal_by_lang)
    ev_raw = eval_v3_groupkfold(v3_anom_raw, v3["y"], v3["bt"], v3["langs"])
    ev_z = eval_v3_groupkfold(v3_anom_z, v3["y"], v3["bt"], v3["langs"])
    print_v3_row("comet_qe (raw -score)", ev_raw)
    print_v3_row("comet_qe (z-scored)", ev_z)

    npz_payload["comet_qe_raw_q"] = v3_raw_q
    npz_payload["comet_qe_anom_raw"] = v3_anom_raw
    npz_payload["comet_qe_anom_z"] = v3_anom_z
    summary_report["v3"]["comet_qe_raw"] = ev_raw
    summary_report["v3"]["comet_qe_z"] = ev_z

    tr_res = eval_traces_for_model(
        traces,
        get_vec_fn=lambda lang, txt, vm=c_map: vm[txt],
        get_raw_pair_score_fn=lambda lang, s, c, pc=tr_pair_cache: pc[(s, c)],
    )
    print_traces_summary("comet_qe", tr_res)
    traces_dump["comet_qe"] = tr_res
    summary_report["traces"]["comet_qe"] = tr_res["evals"]

    # ---------------- 5: NLLB-200-distilled-600M Encoder ----------------
    t0 = time.time()
    nllb = NLLBEncoder("facebook/nllb-200-distilled-600M", batch_size=128, max_length=256)
    t_load = time.time() - t0

    def map_nllb_code(iso: str) -> str:
        if iso in NLLB_LANG_MAP:
            return NLLB_LANG_MAP[iso]
        # Script-aware fallback for Arabic script (sus) -> arb_Arab, else eng_Latn
        if iso == "sus":
            return "arb_Arab"
        return "eng_Latn"

    nllb_pairs = []
    for s, c, lg in zip(v3["sources"], v3["candidates"], v3["langs"]):
        nllb_pairs.append(("eng_Latn", s))
        nllb_pairs.append((map_nllb_code(str(lg)), c))
    for code, pairs in v3["cal_pairs"].items():
        lc = map_nllb_code(code)
        for s, g in pairs:
            nllb_pairs.append(("eng_Latn", s))
            nllb_pairs.append((lc, g))
    for code, bundle in traces.items():
        lc = map_nllb_code(code)
        for g in bundle["golds"]:
            nllb_pairs.append(("eng_Latn", g["source"]))
            nllb_pairs.append((lc, g["gold"]))
            for s, t in g["examples"]:
                nllb_pairs.append(("eng_Latn", s))
                nllb_pairs.append((lc, t))
        for d in bundle["drafts"]:
            nllb_pairs.append(("eng_Latn", d["source"]))
            nllb_pairs.append((lc, d["candidate"]))
            for s, t in d["examples"]:
                nllb_pairs.append(("eng_Latn", s))
                nllb_pairs.append((lc, t))

    t1 = time.time()
    n_map = nllb.encode_lang_texts(nllb_pairs)
    t_enc = time.time() - t1
    nllb.close()
    print(f"[nllb_enc] load={t_load:.1f}s encode={t_enc:.1f}s ({len(n_map)} unique (lang,text))", flush=True)

    src_mat = np.stack([n_map[("eng_Latn", s)] for s in v3["sources"]], axis=0)
    cand_mat = np.stack([n_map[(map_nllb_code(str(lg)), c)] for c, lg in zip(v3["candidates"], v3["langs"])], axis=0)
    v3_raw_q = np.sum(src_mat * cand_mat, axis=1).astype(np.float32)

    cal_by_lang = {}
    for code, pairs in v3["cal_pairs"].items():
        lc = map_nllb_code(code)
        s_m = np.stack([n_map[("eng_Latn", s)] for s, _ in pairs], axis=0)
        g_m = np.stack([n_map[(lc, g)] for _, g in pairs], axis=0)
        cal_by_lang[code] = np.sum(s_m * g_m, axis=1).astype(np.float32)

    v3_anom_raw = -v3_raw_q
    v3_anom_z, _ = compute_z_anomaly(v3_raw_q, v3["langs"], cal_by_lang)
    ev_raw = eval_v3_groupkfold(v3_anom_raw, v3["y"], v3["bt"], v3["langs"])
    ev_z = eval_v3_groupkfold(v3_anom_z, v3["y"], v3["bt"], v3["langs"])
    print_v3_row("nllb_enc (raw -cos)", ev_raw)
    print_v3_row("nllb_enc (z-scored)", ev_z)

    npz_payload["nllb_enc_raw_q"] = v3_raw_q
    npz_payload["nllb_enc_anom_raw"] = v3_anom_raw
    npz_payload["nllb_enc_anom_z"] = v3_anom_z
    summary_report["v3"]["nllb_enc_raw"] = ev_raw
    summary_report["v3"]["nllb_enc_z"] = ev_z

    tr_res = eval_traces_for_model(
        traces,
        get_vec_fn=lambda lang, txt, nm=n_map: nm[(map_nllb_code(lang), txt)],
        get_raw_pair_score_fn=lambda lang, s, c, nm=n_map: float(np.dot(nm[("eng_Latn", s)], nm[(map_nllb_code(lang), c)])),
    )
    print_traces_summary("nllb_enc", tr_res)
    traces_dump["nllb_enc"] = tr_res
    summary_report["traces"]["nllb_enc"] = tr_res["evals"]

    # ---------------- Save Artifacts & Log to Ledger ----------------
    npz_path = OUT_DIR / "v3_baselines.npz"
    np.savez_compressed(npz_path, **npz_payload)
    print(f"\n[SAVE] Wrote {npz_path} ({npz_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    traces_path = OUT_DIR / "traces_baselines.json"
    traces_path.write_text(json.dumps(traces_dump, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVE] Wrote {traces_path} ({traces_path.stat().st_size / 1e6:.2f} MB)", flush=True)

    report_path = OUT_DIR / "summary_report.json"
    report_path.write_text(json.dumps(summary_report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SAVE] Wrote {report_path}", flush=True)

    # Log every verified baseline cleanly to experiments_anomaly/ledger.jsonl
    model_names = {
        "labse": "sentence-transformers/LaBSE",
        "bge_m3": "BAAI/bge-m3",
        "glot500": "cis-lmu/glot500-base",
        "comet_qe": "Unbabel/wmt20-comet-qe-da",
        "nllb_enc": "facebook/nllb-200-distilled-600M",
    }
    for key, hf_repo in model_names.items():
        for mode in ("raw", "z"):
            ev = summary_report["v3"][f"{key}_{mode}"]
            tr_raw = summary_report["traces"][key]["raw"]
            tr_rsa_p = summary_report["traces"][key]["rsa_pearson"]
            tr_rsa_m = summary_report["traces"][key]["rsa_mean_tgt"]
            tr_rsa_c = summary_report["traces"][key]["rsa_combo"]
            harness.log_experiment({
                "track": "track4_external_baselines",
                "model_key": key,
                "hf_repo": hf_repo,
                "v3_scoring_mode": mode,
                "v3_all37_fit50": round(ev["all_37"]["fit50"], 4),
                "v3_all37_mean5_auroc": round(ev["all_37"]["mean5_auroc"], 4),
                "v3_high10_fit50": round(ev["high_10"]["fit50"], 4),
                "v3_high10_mean5_auroc": round(ev["high_10"]["mean5_auroc"], 4),
                "v3_high10_aurocs": {k: round(v, 4) for k, v in ev["high_10"]["aurocs"].items()},
                "v3_sparse27_fit50": round(ev["sparse_27"]["fit50"], 4),
                "v3_sparse27_mean5_auroc": round(ev["sparse_27"]["mean5_auroc"], 4),
                "v3_sparse27_aurocs": {k: round(v, 4) for k, v in ev["sparse_27"]["aurocs"].items()},
                "v3_confirm19_fit50": round(ev["confirm_19"]["fit50"], 4),
                "v3_confirm19_mean5_auroc": round(ev["confirm_19"]["mean5_auroc"], 4),
                "traces_raw_macro": tr_raw["macro"],
                "traces_raw_by_lang": tr_raw["by_language"],
                "traces_10shot_rsa_pearson_macro": tr_rsa_p["macro"],
                "traces_10shot_rsa_mean_tgt_macro": tr_rsa_m["macro"],
                "traces_10shot_rsa_combo_macro": tr_rsa_c["macro"],
            })
    print(f"[LEDGER] Appended 10 verified entries to {harness.LEDGER_PATH}", flush=True)


if __name__ == "__main__":
    main()
