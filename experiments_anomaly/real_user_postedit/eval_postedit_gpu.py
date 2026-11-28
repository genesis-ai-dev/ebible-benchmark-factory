"""Run GPU external baselines (COMET-QE, LaBSE, BGE-M3, Glot500, NLLB-200) + from-scratch CorpusMLM/CLIP on 7 real internal private projects."""
from __future__ import annotations

import gc
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer, M2M100ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "neural_corpus"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "baselines"))

from models import NeuralCorpusPack

DATA_PATH = Path("experiments_anomaly/real_user_postedit/private_postedit.json.gz")
OUT_BASELINES = Path("experiments_anomaly/real_user_postedit/postedit_baselines.npz")
OUT_NEURAL = Path("experiments_anomaly/real_user_postedit/postedit_neural_corpus.npz")

NLLB_LANG_MAP: dict[str, str] = {}  # Optional; read from private input JSON p.get("nllb_lang")


def encode_st(model_name: str, texts: list[str], batch_size: int = 128) -> np.ndarray:
    model = SentenceTransformer(model_name, device="cuda", model_kwargs={"dtype": torch.bfloat16})
    embs = model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return np.asarray(embs, dtype=np.float32)


@torch.no_grad()
def encode_hf_mean(model_name: str, texts: list[str], batch_size: int = 128, max_len: int = 192) -> np.ndarray:
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name, dtype=torch.bfloat16).to("cuda").eval()
    out = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
        h = model(**enc).last_hidden_state
        mask = enc["attention_mask"].unsqueeze(-1).to(h.dtype)
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
        out.append(pooled.cpu().numpy())
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return np.vstack(out).astype(np.float32)


@torch.no_grad()
def encode_nllb(texts: list[str], langs: list[str], batch_size: int = 128, max_len: int = 192) -> np.ndarray:
    name = "facebook/nllb-200-distilled-600M"
    tok = AutoTokenizer.from_pretrained(name)
    model = M2M100ForConditionalGeneration.from_pretrained(name, dtype=torch.bfloat16).get_encoder().to("cuda").eval()
    out = np.zeros((len(texts), model.config.d_model), dtype=np.float32)
    by_lang: dict[str, list[int]] = {}
    for i, lg in enumerate(langs):
        by_lang.setdefault(lg, []).append(i)
    for lg, idxs in by_lang.items():
        tok.src_lang = lg
        for j in range(0, len(idxs), batch_size):
            b_idx = idxs[j : j + batch_size]
            batch = [texts[k] for k in b_idx]
            enc = tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
            h = model(**enc).last_hidden_state
            mask = enc["attention_mask"].clone()
            mask[:, 0] = 0
            m = mask.unsqueeze(-1).to(h.dtype)
            pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
            pooled = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            out[b_idx] = pooled.cpu().numpy()
    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return out


@torch.no_grad()
def score_comet_qe(srcs: list[str], tgts: list[str], batch_size: int = 96) -> np.ndarray:
    from run_baselines import CometQEEncoder
    scorer = CometQEEncoder(batch_size=batch_size)
    uniq_map = scorer.encode_map(list(dict.fromkeys(srcs + tgts)))
    es = np.stack([uniq_map[s] for s in srcs], axis=0)
    et = np.stack([uniq_map[t] for t in tgts], axis=0)
    scores = scorer.score_pairs(es, et)
    del scorer, uniq_map, es, et
    gc.collect()
    torch.cuda.empty_cache()
    return np.asarray(scores, dtype=np.float32)


def run_baselines(projs: list[dict]):
    if OUT_BASELINES.exists():
        print(f"Baselines already cached at {OUT_BASELINES}")
        return
    t0 = time.time()
    srcs, ais, hums, tags, nllb_langs = [], [], [], [], []
    # Also include 200 corpus calibration pairs per project for z-scoring
    cal_srcs, cal_golds, cal_tags, cal_nllb = [], [], [], []
    for p in projs:
        tag = p["tag"]
        nlg = p.get("nllb_lang") or NLLB_LANG_MAP.get(tag, "eng_Latn")
        for r in p["eval"]:
            srcs.append(r["source"])
            ais.append(r["ai_draft"])
            hums.append(r["human_final"])
            tags.append(tag)
            nllb_langs.append(nlg)
        corp = p["corpus"]
        k = min(200, len(corp))
        step = len(corp) / max(1, k)
        for i in range(k):
            row = corp[int(i * step)]
            cal_srcs.append(row["source"])
            cal_golds.append(row["gold"])
            cal_tags.append(tag)
            cal_nllb.append(nlg)

    n_eval = len(srcs)
    n_cal = len(cal_srcs)
    all_src = srcs + cal_srcs
    all_ai = ais + cal_golds
    all_hum = hums
    tags_arr = np.array(tags)
    cal_tags_arr = np.array(cal_tags)

    out_dict: dict[str, np.ndarray] = {"tags": tags_arr}

    def zscore_by_proj(raw_eval: np.ndarray, raw_cal: np.ndarray) -> np.ndarray:
        z = np.zeros_like(raw_eval, dtype=np.float32)
        for t in sorted(set(tags)):
            mc = cal_tags_arr == t
            me = tags_arr == t
            mu = float(np.mean(raw_cal[mc]))
            sd = float(np.std(raw_cal[mc]))
            z[me] = (raw_eval[me] - mu) / (sd if sd > 1e-6 else 1.0)
        return z

    # 1. LaBSE
    print("  Running LaBSE...", flush=True)
    e_s = encode_st("sentence-transformers/LaBSE", all_src)
    e_a = encode_st("sentence-transformers/LaBSE", all_ai)
    e_h = encode_st("sentence-transformers/LaBSE", all_hum)
    s_ai = np.sum(e_s[:n_eval] * e_a[:n_eval], axis=1)
    s_cal = np.sum(e_s[n_eval:] * e_a[n_eval:], axis=1)
    s_hum = np.sum(e_s[:n_eval] * e_h, axis=1)
    out_dict["labse_ai"] = s_ai
    out_dict["labse_hum"] = s_hum
    out_dict["labse_z_ai"] = zscore_by_proj(s_ai, s_cal)
    out_dict["labse_z_hum"] = zscore_by_proj(s_hum, s_cal)

    # 2. BGE-M3
    print("  Running BGE-M3...", flush=True)
    e_s = encode_st("BAAI/bge-m3", all_src)
    e_a = encode_st("BAAI/bge-m3", all_ai)
    e_h = encode_st("BAAI/bge-m3", all_hum)
    s_ai = np.sum(e_s[:n_eval] * e_a[:n_eval], axis=1)
    s_cal = np.sum(e_s[n_eval:] * e_a[n_eval:], axis=1)
    s_hum = np.sum(e_s[:n_eval] * e_h, axis=1)
    out_dict["bgem3_ai"] = s_ai
    out_dict["bgem3_hum"] = s_hum
    out_dict["bgem3_z_ai"] = zscore_by_proj(s_ai, s_cal)
    out_dict["bgem3_z_hum"] = zscore_by_proj(s_hum, s_cal)

    # 3. Glot500-base
    print("  Running Glot500-base...", flush=True)
    e_s = encode_hf_mean("cis-lmu/glot500-base", all_src)
    e_a = encode_hf_mean("cis-lmu/glot500-base", all_ai)
    e_h = encode_hf_mean("cis-lmu/glot500-base", all_hum)
    s_ai = np.sum(e_s[:n_eval] * e_a[:n_eval], axis=1)
    s_cal = np.sum(e_s[n_eval:] * e_a[n_eval:], axis=1)
    s_hum = np.sum(e_s[:n_eval] * e_h, axis=1)
    out_dict["glot500_ai"] = s_ai
    out_dict["glot500_hum"] = s_hum
    out_dict["glot500_z_ai"] = zscore_by_proj(s_ai, s_cal)
    out_dict["glot500_z_hum"] = zscore_by_proj(s_hum, s_cal)

    # 4. NLLB-200-600M
    print("  Running NLLB-200-600M...", flush=True)
    e_s = encode_nllb(all_src, ["eng_Latn"] * len(all_src))
    e_a = encode_nllb(all_ai, nllb_langs + cal_nllb)
    e_h = encode_nllb(all_hum, nllb_langs)
    s_ai = np.sum(e_s[:n_eval] * e_a[:n_eval], axis=1)
    s_cal = np.sum(e_s[n_eval:] * e_a[n_eval:], axis=1)
    s_hum = np.sum(e_s[:n_eval] * e_h, axis=1)
    out_dict["nllb_ai"] = s_ai
    out_dict["nllb_hum"] = s_hum
    out_dict["nllb_z_ai"] = zscore_by_proj(s_ai, s_cal)
    out_dict["nllb_z_hum"] = zscore_by_proj(s_hum, s_cal)

    # 5. COMET-QE (wmt20)
    print("  Running COMET-QE (wmt20)...", flush=True)
    c_ai_cal = score_comet_qe(all_src, all_ai)
    c_hum = score_comet_qe(srcs, all_hum)
    s_ai, s_cal = c_ai_cal[:n_eval], c_ai_cal[n_eval:]
    out_dict["comet_ai"] = s_ai
    out_dict["comet_hum"] = c_hum
    out_dict["comet_z_ai"] = zscore_by_proj(s_ai, s_cal)
    out_dict["comet_z_hum"] = zscore_by_proj(c_hum, s_cal)

    np.savez_compressed(OUT_BASELINES, **out_dict)
    print(f"Saved {OUT_BASELINES} in {time.time() - t0:.1f}s")


def run_neural_corpus(projs: list[dict]):
    if OUT_NEURAL.exists():
        print(f"Neural corpus features already cached at {OUT_NEURAL}")
        return
    t0 = time.time()
    all_ai, all_hum, all_tags = [], [], []
    n_keys = None
    device = torch.device("cuda")
    for p in projs:
        tag = p["tag"]
        corp = p["corpus"]
        ev = p["eval"]
        srcs = [r["source"] for r in ev]
        ais = [r["ai_draft"] for r in ev]
        hums = [r["human_final"] for r in ev]
        print(f"  Training from-scratch CorpusMLM+CLIP on [{tag}] (corpus={len(corp)}, eval={len(ev)})...", flush=True)
        pack = NeuralCorpusPack(corp, device=device, cal_size=min(200, max(50, len(corp) // 5)))
        X_ai = pack.extract_matrix(srcs, ais)
        X_hum = pack.extract_matrix(srcs, hums)
        print(f"    [{tag}] fit={pack.stats['fit_total_s']:.1f}s | cal_clip_r1={pack.stats['cal_clip_r1_200']:.3f}", flush=True)
        n_keys = pack.all_keys
        all_ai.append(X_ai)
        all_hum.append(X_hum)
        all_tags.append(np.array([tag] * len(ev)))
        del pack
        gc.collect()
        torch.cuda.empty_cache()
    np.savez_compressed(
        OUT_NEURAL,
        keys=np.array(n_keys),
        X_ai=np.vstack(all_ai),
        X_hum=np.vstack(all_hum),
        tags=np.concatenate(all_tags),
    )
    print(f"Saved {OUT_NEURAL} in {time.time() - t0:.1f}s")


def main():
    data = json.loads(gzip.decompress(DATA_PATH.read_bytes()).decode("utf-8"))
    projs = [data[k] for k in sorted(data.keys())]
    run_baselines(projs)
    run_neural_corpus(projs)


if __name__ == "__main__":
    main()
