"""Small-to-Large Local LLM Model Ladder: Unlocking Small Local Models via Ultra-Fast Internal Consistency.

Benchmarks 4 local model sizes on 5 FLORES-absent sparse eBible languages (20 NT verses each = 100 verses):
  - Rung 1: Qwen/Qwen2.5-1.5B-Instruct (1.5B dense, batched N=16 on GPU 0)
  - Rung 2: Qwen/Qwen3-4B              (4B dense, non-thinking, batched N=16 on GPU 0)
  - Rung 3: gemma-4-26b                (Gemma 4 26B / 4B active MoE via llama-swap :8080, N=8)
  - Rung 4: qwen3.8-27b                (27B local powerhouse via llama-swap :8080, N=8)

For every model & verse:
  - Greedy pass@1 (temp=0)
  - N diverse samples (temp=0.8, top_p=0.95)
  - 1-turn Consistency-Guided Critique & Repair using FastIsomorphismScorer diagnostics (<3 ms/cand)
  - Compares: Greedy vs Single-Mean vs MBR-chrF++ vs FastIso vs FastIso-Gated-MBR vs Refine vs Oracle!
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebiblebench.corpus import CorpusPair
from fast_iso_scorer import FastIsomorphismScorer
from harness import log_experiment

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
OUT_DIR = Path("experiments_anomaly/fast_iso/ladder")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = [
    ("aii", "aii-aii.txt", "Assyrian Neo-Aramaic", "Syriac"),
    ("sus", "sus-susa.txt", "Susu", "Arabic"),
    ("gun", "gun-gun.txt", "Mbyá Guaraní", "Latin"),
    ("agr", "agr-agr.txt", "Aguaruna", "Latin"),
    ("kue", "kue-kue.txt", "Kuman", "Latin"),
]
VERSES_PER_LANG = 20

TAG_RE = re.compile(r"<translation>\s*(.*?)\s*</translation>", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip() or not (ref or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def mbr_scores(cands: list[str]) -> np.ndarray:
    k = len(cands)
    out = np.zeros(k, dtype=np.float64)
    for i in range(k):
        if not (cands[i] or "").strip():
            out[i] = -1.0
            continue
        out[i] = sum(chrf_pp(cands[i], cands[j]) for j in range(k) if j != i) / max(1, k - 1)
    return out


def parse_translation(raw: str) -> str:
    txt = THINK_RE.sub("", raw or "").strip()
    m = TAG_RE.search(txt)
    if m:
        return " ".join(m.group(1).split()).strip()
    # Handle unclosed <translation> tag (e.g. if generation hit max_tokens)
    if "<translation>" in txt.lower():
        idx = txt.lower().find("<translation>")
        txt = txt[idx + len("<translation>"):]
        txt = re.sub(r"</translation>.*$", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
        if txt:
            return " ".join(txt.split()).strip()
    # Fallback: strip common prefixes & take first non-empty line
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.lower().startswith(("here is", "translation:", "note:", "sure")):
            continue
        return line.strip('"\' ')
    return " ".join(txt.split()).strip()


def build_panel() -> tuple[list[dict[str, Any]], dict[str, FastIsomorphismScorer]]:
    panel_path = OUT_DIR / "panel_100.json"
    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"

    scorers: dict[str, FastIsomorphismScorer] = {}
    if panel_path.exists():
        units = json.loads(panel_path.read_text(encoding="utf-8"))
        # Rebuild scorers cleanly from disjoint corpora
        by_lang_eval = {}
        for u in units:
            by_lang_eval.setdefault(u["lang"], set()).add(u["index"])
        for code, fname, lname, script in LANGUAGES:
            pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
            excl = by_lang_eval[code]
            corpus = [
                {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
                for idx in pair.valid_indices if idx not in excl
            ]
            scorers[code] = FastIsomorphismScorer(corpus, fit_cal=True)
        return units, scorers

    units = []
    for code, fname, lname, script in LANGUAGES:
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        nt_valid = [idx for idx in pair.valid_indices if idx >= 23145 and 8 <= len(pair.source_lines[idx].split()) <= 30]
        step = len(nt_valid) / float(VERSES_PER_LANG)
        eval_idxs = [nt_valid[int(i * step)] for i in range(VERSES_PER_LANG)]
        eval_set = set(eval_idxs)
        corpus = [
            {"source": pair.source_lines[idx], "gold": pair.target_lines[idx]}
            for idx in pair.valid_indices if idx not in eval_set
        ]
        scorers[code] = FastIsomorphismScorer(corpus, fit_cal=True)

        # Deterministic top-10 char+word TF-IDF retrieval for 10-shot prompts
        src_corp = [r["source"] for r in corpus]
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=25000)
        X_s = vec.fit_transform(src_corp)

        for idx in eval_idxs:
            src = pair.source_lines[idx]
            gold = pair.target_lines[idx]
            sims = (X_s @ vec.transform([src]).T).toarray().ravel()
            top10 = np.argpartition(sims, -10)[-10:]
            top10 = top10[np.argsort(sims[top10])[::-1]]
            examples = [corpus[int(j)] for j in top10]
            units.append({
                "unit_id": f"{code}_{idx}",
                "lang": code,
                "lang_name": lname,
                "script": script,
                "index": idx,
                "verse_id": pair.verse_references[idx],
                "source": src,
                "gold": gold,
                "examples": examples,
            })

    panel_path.write_text(json.dumps(units, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Built & froze {len(units)}-verse 5-language sparse panel -> {panel_path}", flush=True)
    return units, scorers


def make_translation_messages(unit: dict) -> list[dict[str, str]]:
    ex_lines = []
    for i, e in enumerate(unit["examples"], 1):
        ex_lines.append(f"Example {i}:\nEnglish: {e['source']}\n{unit['lang_name']}: {e['gold']}")
    ex_block = "\n\n".join(ex_lines)
    sys_msg = (
        f"You are an expert Bible translator translating from English into {unit['lang_name']} ({unit['script']} script). "
        f"Match the exact orthography, script, terminology, and concise style of the reference examples. "
        f"Output ONLY the translation inside <translation>...</translation> tags, with no commentary."
    )
    user_msg = (
        f"Reference examples from this {unit['lang_name']} translation:\n\n{ex_block}\n\n"
        f"Now translate this English verse into {unit['lang_name']}:\n"
        f"English: {unit['source']}\n"
        f"Respond ONLY with <translation>...</translation>."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def make_refine_messages(unit: dict, best1: str, best2: str, diags1: list[str], worst: str, diags_w: list[str]) -> list[dict[str, str]]:
    base = make_translation_messages(unit)
    d1_txt = "; ".join(diags1) if diags1 else "generally consistent with project patterns"
    dw_txt = "; ".join(diags_w) if diags_w else "lower consistency with project patterns"
    refine_note = (
        f"\n\nHere are two high-consistency draft candidates you generated:\n"
        f"Draft A: {best1}\n  (Project-consistency feedback: {d1_txt})\n"
        f"Draft B: {best2}\n"
        f"Avoid the errors in this low-consistency draft:\n"
        f"Weak draft: {worst}\n  (Issues: {dw_txt})\n\n"
        f"Produce ONE improved final {unit['lang_name']} translation that fixes any consistency issues while accurately translating every part of the English verse. "
        f"Respond ONLY with <translation>...</translation>."
    )
    base[1]["content"] = base[1]["content"] + refine_note
    return base


def run_hf_local_model(
    model_id: str,
    tag: str,
    units: list[dict],
    scorers: dict[str, FastIsomorphismScorer],
    n_samples: int = 16,
    is_qwen3: bool = False,
    batch_size: int = 8,
) -> Path:
    out_path = OUT_DIR / f"gens_{tag}.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["unit_id"]] = r
    if len(done) == len(units):
        print(f"[{tag}] Already complete ({len(done)}/{len(units)} units) -> {out_path}", flush=True)
        return out_path

    print(f"\n=== LOADING HF LOCAL MODEL [{tag}]: {model_id} on GPU 0 (bf16) ===", flush=True)
    t_load = time.time()
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16
    ).to("cuda:0").eval()
    print(f"  Loaded {model_id} in {time.time() - t_load:.1f}s", flush=True)

    def render_prompt(msgs: list[dict[str, str]]) -> str:
        kw = {"tokenize": False, "add_generation_prompt": True}
        if is_qwen3:
            kw["enable_thinking"] = False
        return tok.apply_chat_template(msgs, **kw)

    t0 = time.time()
    with out_path.open("a", encoding="utf-8") as fh:
        for idx_u, u in enumerate(units):
            if u["unit_id"] in done:
                continue
            prompt = render_prompt(make_translation_messages(u))
            enc = tok(prompt, return_tensors="pt").to("cuda:0")
            in_len = enc["input_ids"].shape[1]

            max_tok = 260 if u["script"] != "Latin" else 160
            with torch.no_grad():
                # 1. Greedy pass@1
                g_out = model.generate(
                    **enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id
                )
                greedy_txt = parse_translation(tok.decode(g_out[0, in_len:], skip_special_tokens=True))

                # 2. Batched N diverse samples
                samples = []
                rem = n_samples
                while rem > 0:
                    bs = min(batch_size, rem)
                    s_out = model.generate(
                        **enc,
                        max_new_tokens=max_tok,
                        do_sample=True,
                        temperature=0.8,
                        top_p=0.95,
                        num_return_sequences=bs,
                        pad_token_id=tok.pad_token_id,
                    )
                    for b in range(bs):
                        samples.append(parse_translation(tok.decode(s_out[b, in_len:], skip_special_tokens=True)))
                    rem -= bs

            # 3. Ultra-fast internal-consistency ranking -> 1-turn consistency-guided refinement!
            scorer = scorers[u["lang"]]
            bds = scorer.score_batch(u["source"], samples)
            order = np.argsort([b.total for b in bds])[::-1]
            best1, best2, worst = samples[int(order[0])], samples[int(order[1])], samples[int(order[-1])]
            r_prompt = render_prompt(
                make_refine_messages(u, best1, best2, bds[int(order[0])].diagnostics, worst, bds[int(order[-1])].diagnostics)
            )
            r_enc = tok(r_prompt, return_tensors="pt").to("cuda:0")
            r_in_len = r_enc["input_ids"].shape[1]
            with torch.no_grad():
                r_out = model.generate(
                    **r_enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id
                )
                refine_txt = parse_translation(tok.decode(r_out[0, r_in_len:], skip_special_tokens=True))

            rec = {
                "unit_id": u["unit_id"],
                "lang": u["lang"],
                "model": tag,
                "greedy": greedy_txt,
                "samples": samples,
                "refine": refine_txt,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if (idx_u + 1) % 20 == 0:
                print(f"  [{tag}] {idx_u + 1}/{len(units)} done ({time.time() - t0:.1f}s)", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[{tag}] Finished all {len(units)} units in {time.time() - t0:.1f}s", flush=True)
    return out_path


def call_llama_swap(model_name: str, messages: list[dict[str, str]], temperature: float, max_tokens: int = 180, seed: int | None = None) -> str:
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if temperature > 0:
        payload["top_p"] = 0.95
    if seed is not None:
        payload["seed"] = seed
    # Disable thinking for qwen3.8-27b so it doesn't waste tokens on chain-of-thought
    if "qwen" in model_name.lower():
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(payload).encode("utf-8")
    url = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080/v1/chat/completions")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_err = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            last_err = exc
            if attempt == 3:
                raise
            time.sleep(6)
    else:
        raise last_err
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content"):
        # Fallback if model ignored enable_thinking=False and ran out of tokens in reasoning
        if max_tokens < 600:
            return call_llama_swap(model_name, messages, temperature=temperature, max_tokens=768, seed=seed)
        content = msg.get("reasoning_content") or ""
    return parse_translation(content)


def run_llama_swap_model(
    model_name: str,
    tag: str,
    units: list[dict],
    scorers: dict[str, FastIsomorphismScorer],
    n_samples: int = 8,
) -> Path:
    out_path = OUT_DIR / f"gens_{tag}.jsonl"
    done = {}
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[r["unit_id"]] = r
    if len(done) == len(units):
        print(f"[{tag}] Already complete ({len(done)}/{len(units)} units) -> {out_path}", flush=True)
        return out_path

    print(f"\n=== RUNNING LLAMA-SWAP MODEL [{tag}]: {model_name} (N={n_samples} + greedy + refine) ===", flush=True)
    t0 = time.time()
    # Warm up model load
    _ = call_llama_swap(model_name, [{"role": "user", "content": "Reply with OK"}], temperature=0.0, max_tokens=8)
    print(f"  Model {model_name} loaded in {time.time() - t0:.1f}s", flush=True)

    t_gen = time.time()
    with out_path.open("a", encoding="utf-8") as fh:
        for idx_u, u in enumerate(units):
            if u["unit_id"] in done:
                continue
            max_tok = 280 if u["script"] != "Latin" else 180
            msgs = make_translation_messages(u)
            greedy_txt = call_llama_swap(model_name, msgs, temperature=0.0, max_tokens=max_tok, seed=100)
            samples = [
                call_llama_swap(model_name, msgs, temperature=0.8, max_tokens=max_tok, seed=1000 + s_i)
                for s_i in range(n_samples)
            ]
            scorer = scorers[u["lang"]]
            bds = scorer.score_batch(u["source"], samples)
            order = np.argsort([b.total for b in bds])[::-1]
            best1, best2, worst = samples[int(order[0])], samples[int(order[1])], samples[int(order[-1])]
            r_msgs = make_refine_messages(
                u, best1, best2, bds[int(order[0])].diagnostics, worst, bds[int(order[-1])].diagnostics
            )
            refine_txt = call_llama_swap(model_name, r_msgs, temperature=0.0, max_tokens=max_tok, seed=200)

            rec = {
                "unit_id": u["unit_id"],
                "lang": u["lang"],
                "model": tag,
                "greedy": greedy_txt,
                "samples": samples,
                "refine": refine_txt,
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            if (idx_u + 1) % 20 == 0:
                print(f"  [{tag}] {idx_u + 1}/{len(units)} done ({time.time() - t_gen:.1f}s)", flush=True)

    print(f"[{tag}] Finished all {len(units)} units in {time.time() - t_gen:.1f}s", flush=True)
    return out_path


def evaluate_model_file(path: Path, units: list[dict], scorers: dict[str, FastIsomorphismScorer]) -> dict[str, Any]:
    u_map = {u["unit_id"]: u for u in units}
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    def eval_pool_size(K: int) -> dict[str, Any]:
        metrics_by_lang: dict[str, dict[str, list[float]]] = {}
        lat_ms = []
        keys = [
            "greedy", "single_mean", "mbr", "fast_iso", "fast_iso_gated_mbr",
            "refine_raw", "iso_pick_with_refine", "oracle",
        ]
        for r in rows:
            u = u_map[r["unit_id"]]
            lang = u["lang"]
            ref = u["gold"]
            src = u["source"]
            cands = r["samples"][:K]
            scorer = scorers[lang]

            t0 = time.perf_counter()
            bds = scorer.score_batch(src, cands)
            lat_ms.append((time.perf_counter() - t0) * 1000.0 / len(cands))
            iso = np.array([b.total for b in bds], dtype=np.float64)
            mbr = mbr_scores(cands)

            # FastIso-Gated MBR: keep top half by FastIso, rank survivors by balanced z(FastIso) + z(MBR)
            keep_n = max(2, K // 2)
            top_half = np.argsort(iso)[::-1][:keep_n]
            iz = (iso[top_half] - np.mean(iso[top_half])) / (np.std(iso[top_half]) + 1e-6)
            mz = (mbr[top_half] - np.mean(mbr[top_half])) / (np.std(mbr[top_half]) + 1e-6)
            gated_pick = int(top_half[int(np.argmax(0.45 * iz + 0.55 * mz))])

            # Compare top-1 FastIso candidate vs 1-turn refine candidate using FastIso!
            ref_txt = r["refine"]
            best_iso_txt = cands[int(np.argmax(iso))]
            pair_bds = scorer.score_batch(src, [best_iso_txt, ref_txt])
            iso_pick_ref = best_iso_txt if pair_bds[0].total >= pair_bds[1].total else ref_txt

            chrfs = [chrf_pp(c, ref) for c in cands]
            bucket = metrics_by_lang.setdefault(lang, {k: [] for k in keys})
            bucket["greedy"].append(chrf_pp(r["greedy"], ref))
            bucket["single_mean"].append(float(np.mean(chrfs)))
            bucket["mbr"].append(chrfs[int(np.argmax(mbr))])
            bucket["fast_iso"].append(chrfs[int(np.argmax(iso))])
            bucket["fast_iso_gated_mbr"].append(chrfs[gated_pick])
            bucket["refine_raw"].append(chrf_pp(ref_txt, ref))
            bucket["iso_pick_with_refine"].append(chrf_pp(iso_pick_ref, ref))
            bucket["oracle"].append(float(np.max(chrfs)))

        macro = {k: float(np.mean([np.mean(metrics_by_lang[lg][k]) for lg in metrics_by_lang])) for k in keys}
        per_lang = {lg: {k: float(np.mean(v)) for k, v in d.items()} for lg, d in sorted(metrics_by_lang.items())}
        macro["latency_ms_per_cand"] = float(np.mean(lat_ms))
        return {"K": K, "macro": macro, "per_lang": per_lang}

    n_avail = len(rows[0]["samples"])
    res = {"K8": eval_pool_size(min(8, n_avail))}
    if n_avail >= 16:
        res["K16"] = eval_pool_size(16)
    return res


def main():
    units, scorers = build_panel()

    # 1. Run HF small local models on GPU 0 FIRST (while llama-swap is unloaded!)
    p_15b = run_hf_local_model("Qwen/Qwen2.5-1.5B-Instruct", "qwen2.5-1.5b", units, scorers, n_samples=16, is_qwen3=False, batch_size=16)
    p_4b = run_hf_local_model("Qwen/Qwen3-4B", "qwen3-4b", units, scorers, n_samples=16, is_qwen3=True, batch_size=8)

    # 2. Run llama-swap Gemma-4-26B-A4B (4B active MoE) & Qwen3.8-27B (27B large local!)
    p_gemma4 = run_llama_swap_model("gemma-4-26b", "gemma-4-26b-a4b", units, scorers, n_samples=8)
    p_qwen27 = run_llama_swap_model("qwen3.8-27b", "qwen3.8-27b", units, scorers, n_samples=8)

    all_paths = [
        ("Qwen2.5-1.5B (1.5B)", p_15b),
        ("Qwen3-4B (4B)", p_4b),
        ("Gemma-4-26B-A4B (4B active MoE)", p_gemma4),
        ("Qwen3.8-27B (27B)", p_qwen27),
    ]

    print("\n" + "=" * 126)
    print("LOCAL LLM MODEL-SIZE UNLOCK LADDER — 5 SPARSE FLORES-ABSENT LANGUAGES (aii, sus, gun, agr, kue; n=100 NT verses)")
    print("=" * 126)
    print(f"{'Model & Pool':36s} | {'Greedy':>6s} | {'1-Draw':>6s} | {'MBR':>6s} | {'FastIso':>7s} | {'Iso+MBR':>7s} | {'Refine':>6s} | {'Iso+Ref':>7s} | {'Oracle':>6s} | {'Δ vs Grd':>8s}")
    print("-" * 126)
    full_summary = {}
    for label, path in all_paths:
        ev = evaluate_model_file(path, units, scorers)
        full_summary[label] = ev
        for ktag in ("K8", "K16"):
            if ktag not in ev:
                continue
            m = ev[ktag]["macro"]
            best_auto = max(m["fast_iso"], m["fast_iso_gated_mbr"], m["refine_raw"], m["iso_pick_with_refine"])
            delta = best_auto - m["greedy"]
            row_name = f"{label} [{ktag}]"
            print(
                f"{row_name:36s} | {m['greedy']:6.2f} | {m['single_mean']:6.2f} | {m['mbr']:6.2f} | "
                f"{m['fast_iso']:7.2f} | {m['fast_iso_gated_mbr']:7.2f} | {m['refine_raw']:6.2f} | "
                f"{m['iso_pick_with_refine']:7.2f} | {m['oracle']:6.2f} | {delta:+7.2f}"
            )

    (OUT_DIR / "ladder_summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    log_experiment({
        "track": "track6_small_model_ladder",
        "name": "fast_iso_4model_ladder_5sparse_100verses",
        "summary": {k: {kt: v[kt]["macro"] for kt in v} for k, v in full_summary.items()},
    })
    print(f"\nSaved full ladder summary -> {OUT_DIR / 'ladder_summary.json'} & logged to ledger.jsonl")


if __name__ == "__main__":
    main()
