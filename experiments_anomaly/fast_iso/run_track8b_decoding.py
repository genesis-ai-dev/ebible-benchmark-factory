"""Track 8B: Zero-Training Small-Model Decoding Upgrades (GPU 0).
  Part 1: Safe Doppler-Only + MBR-Anchored Surgical Fill-in-the-Blank on contiguous chapters (LUK 12:2-21)
          (fixes v1.1 OOV-noun masking bug via Source-Conditioned Rarity + FastSubwordIBM1 foreignness!)
  Part 2: Dynamic Project-Glossary Soft Logit Bias Decoding on frozen 100-verse sparse panel (panel_100.json)
          for both Qwen2.5-1.5B-Instruct and Qwen3-4B (bias = 0.0, +1.0, +2.0 + Bo8)!
"""
from __future__ import annotations

import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ebiblebench.corpus import CorpusPair
from fast_iso_scorer import _repetition_stats, _tokenize
from fast_iso_v12 import FastIsomorphismScorerV12
from harness import log_experiment
from span_engine import (
    STOP_EN,
    _reconstruct,
    _split_surface_spans,
    extract_verse_glossary,
    format_glossary_hints,
    scan_passage_drift,
)

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
OUT_DIR = Path("experiments_anomaly/fast_iso/track8")
OUT_DIR.mkdir(parents=True, exist_ok=True)
LADDER_DIR = Path("experiments_anomaly/fast_iso/ladder")
SHUNT_DIR = Path("experiments_anomaly/fast_iso/shunt_chapters")

SPARSE5 = [
    ("aii", "aii-aii.txt", "Assyrian Neo-Aramaic", "Syriac"),
    ("sus", "sus-susa.txt", "Susu", "Arabic"),
    ("gun", "gun-gun.txt", "Mbyá Guaraní", "Latin"),
    ("agr", "agr-agr.txt", "Aguaruna", "Latin"),
    ("kue", "kue-kue.txt", "Kuman", "Latin"),
]

TAG_RE = re.compile(r"<translation>\s*(.*?)\s*</translation>", re.DOTALL | re.IGNORECASE)
INFILL_RE = re.compile(r"<infill>\s*(.*?)\s*</infill>", re.DOTALL | re.IGNORECASE)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip() or not (ref or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


def mbr_scores(cands: list[str]) -> np.ndarray:
    k = len(cands)
    out = np.zeros(k, dtype=np.float64)
    for i in range(k):
        out[i] = sum(chrf_pp(cands[i], cands[j]) for j in range(k) if j != i) / max(1, k - 1) if (cands[i] or "").strip() else -1.0
    return out


def soft_fuse(iso: np.ndarray, mbr: np.ndarray, w_iso: float = 0.45) -> int:
    iz = (iso - np.mean(iso)) / (np.std(iso) + 1e-6)
    mz = (mbr - np.mean(mbr)) / (np.std(mbr) + 1e-6)
    return int(np.argmax(w_iso * iz + (1.0 - w_iso) * mz))


def parse_tag(raw: str, tag: str = "translation") -> str:
    txt = THINK_RE.sub("", raw or "").strip()
    pat = TAG_RE if tag == "translation" else INFILL_RE
    m = pat.search(txt)
    if m:
        return " ".join(m.group(1).split()).strip()
    open_t = f"<{tag}>"
    close_t = f"</{tag}>"
    if open_t in txt.lower():
        idx = txt.lower().find(open_t)
        txt = txt[idx + len(open_t):]
        txt = re.sub(re.escape(close_t) + r".*$", "", txt, flags=re.DOTALL | re.IGNORECASE).strip()
        if txt:
            return " ".join(txt.split()).strip()
    for line in txt.splitlines():
        line = line.strip()
        if not line or line.lower().startswith(("here is", "translation:", "infill:", "note:", "sure")):
            continue
        return line.strip('"\' ')
    return " ".join(txt.split()).strip()


class GlossaryLogitBiasProcessor(LogitsProcessor):
    """Gently biases decoder logits toward verified project glossary subword tokens for the current verse."""

    def __init__(self, token_ids: list[int], bias: float, device: torch.device):
        self.bias = float(bias)
        self.token_tensor = torch.tensor(sorted(set(token_ids)), dtype=torch.long, device=device) if token_ids else None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.token_tensor is not None and self.bias != 0.0 and len(self.token_tensor) > 0:
            scores[:, self.token_tensor] += self.bias
        return scores


def glossary_token_ids(tok: Any, hints: list[dict[str, Any]]) -> list[int]:
    """Convert project glossary target words into safe non-trivial model token IDs."""
    ids: list[int] = []
    # Exclude overly generic single-char ASCII tokens to avoid distorting punctuation/spaces
    for h in hints:
        for t_word, _ in h["tgts"][:2]:
            for variant in (t_word, " " + t_word):
                enc = tok.encode(variant, add_special_tokens=False)
                for tid in enc:
                    piece = tok.decode([tid])
                    if len(piece.strip()) >= 2 or any(ord(ch) > 127 for ch in piece):
                        ids.append(int(tid))
    return sorted(set(ids))


def make_glossary_prompt_msgs(u: dict, glossary_str: str) -> list[dict[str, str]]:
    ex_block = "\n\n".join(
        f"Example {i}:\nEnglish: {e['source']}\n{u['lang_name']}: {e['gold']}"
        for i, e in enumerate(u["examples"], 1)
    )
    g_block = f"\n\nVerified project vocabulary for key terms in this verse:\n{glossary_str}" if glossary_str else ""
    sys_msg = (
        f"You are an expert Bible translator translating from English into {u['lang_name']} ({u['script']} script). "
        f"Match the exact orthography, script, terminology, and concise style of the reference examples and project vocabulary. "
        f"Output ONLY the translation inside <translation>...</translation> tags, with no commentary."
    )
    user_msg = (
        f"Reference examples from this {u['lang_name']} translation:\n\n{ex_block}{g_block}\n\n"
        f"Now translate this English verse into {u['lang_name']}:\n"
        f"English: {u['source']}\n"
        f"Respond ONLY with <translation>...</translation>."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def find_doppler_foreign_span(sc: FastIsomorphismScorerV12, source: str, candidate: str) -> tuple[tuple[int, int] | None, str, str, list[tuple[str, str]]]:
    """SAFE anomaly localizer: ONLY flags verified Doppler-foreign tokens (known wrong meaning in corpus!)
    or explicit trigram repetition loops — NEVER flags rare OOV nouns!
    """
    toks, seps = _split_surface_spans(candidate)
    n = len(toks)
    if n < 4 or sc.ibm1 is None:
        return None, "", candidate, []
    ibm = sc.ibm1
    st = list(dict.fromkeys(_tokenize(source)))
    s_set = set(st)
    w_cf = [t.casefold() for t in toks]
    t_set = set(w_cf)

    # 1. Check explicit trigram repetition loop first!
    _, _, loop_hits = _repetition_stats(st, w_cf)
    if loop_hits > max(0.08, sc.cal_q98.get("loop_hits", 0.08) + 0.04):
        # Find second occurrence of repeated trigram
        seen_tri: dict[tuple[str, str, str], int] = {}
        for i in range(n - 2):
            tri = (w_cf[i], w_cf[i + 1], w_cf[i + 2])
            if tri in seen_tri:
                a, b = i, min(n, i + 3)
                span_txt = _reconstruct(toks[a:b], [""] + seps[a + 1:b] + [""]).strip()
                masked = _reconstruct(toks[:a] + ["[___]"] + toks[b:], seps[:a + 1] + seps[b:])
                return (a, b), span_txt, masked, []
            seen_tri[tri] = i

    # 2. Check verified Doppler-foreign tokens (high corpus df >= 5 AND high confidence for a DIFFERENT source word!)
    best_idx = None
    best_fg = 0.0
    for i, tw in enumerate(w_cf):
        if ibm.tgt_df.get(tw, 0) < 5:
            continue  # NEVER touch rare or OOV words!
        conf = ibm.best_s_conf.get(tw, 0.0)
        if conf < 0.45:
            continue
        smap = ibm.s_given_t.get(tw, {})
        have = max((smap.get(sw, 0.0) for sw in s_set), default=0.0)
        fg = conf - have
        if fg > 0.40 and fg > best_fg:
            best_fg = fg
            best_idx = i

    if best_idx is None:
        return None, "", candidate, []

    # Collect missing high-confidence project terms for hint
    missing = []
    for h in extract_verse_glossary(sc, source, max_terms=6):
        exp_t = h["tgts"][0][0]
        if exp_t not in t_set and all(t not in t_set for t, _ in h["tgts"]):
            pref = exp_t[:4] if len(exp_t) >= 4 else exp_t
            if not any(tw.startswith(pref) for tw in t_set):
                missing.append((h["src"], exp_t))

    a, b = best_idx, best_idx + 1
    span_txt = toks[a]
    masked = _reconstruct(toks[:a] + ["[___]"] + toks[b:], seps[:a + 1] + seps[b:])
    return (a, b), span_txt, masked, missing[:3]


def run_safe_doppler_infill() -> dict[str, Any]:
    """Part 1: Test Safe Doppler-Only + MBR-Anchored Surgical Infill on frozen LUK 12:2-21 Qwen3-4B Micro-A."""
    print("\n=== TRACK 8B.1: SAFE DOPPLER-ONLY + MBR-ANCHORED SURGICAL INFILL (LUK 12:2-21, Qwen3-4B) ===", flush=True)
    chapters = json.loads((SHUNT_DIR / "panel_chapters_5x20.json").read_text(encoding="utf-8"))
    q4 = json.loads((SHUNT_DIR / "qwen3_4b_chapters.json").read_text(encoding="utf-8"))

    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"
    scorers = {}
    for code, fname, _, _ in SPARSE5:
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        idxs = [u["index"] for u in chapters[code]]
        excl = set(range(min(idxs) - 5, max(idxs) + 6))
        corp = [{"source": pair.source_lines[i], "gold": pair.target_lines[i]} for i in pair.valid_indices if i not in excl]
        scorers[code] = FastIsomorphismScorerV12(corp, fit_cal=True, index_cap=1000, lexical_rows=corp)

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16).to("cuda:0").eval()

    def render(msgs: list[dict[str, str]]) -> str:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    base_v, safe_v, base_d, safe_d = [], [], [], []
    triggered = accepted = wins = losses = 0

    for code, _, _, script in SPARSE5:
        units = chapters[code]
        sc = scorers[code]
        drafts = q4["micro_a"][code]
        pools = q4["micro_pools"][code]
        new_drafts = []

        for u, base_txt, pool in zip(units, drafts, pools):
            span_idx, old_span, masked, missing = find_doppler_foreign_span(sc, u["source"], base_txt)
            final_txt = base_txt
            if span_idx is not None:
                triggered += 1
                hints = extract_verse_glossary(sc, u["source"], max_terms=6)
                g_str = format_glossary_hints(hints)
                ex3 = "\n".join(f"  EN: {e['source']}\n  {u['lang_name']}: {e['gold']}" for e in u["examples"][:3])
                miss_txt = f"\nExpected project terms: {', '.join(f'{s}->{t}' for s, t in missing)}" if missing else ""
                msgs = [
                    {
                        "role": "system",
                        "content": (
                            f"You are a surgical {u['lang_name']} ({u['script']} script) translator. "
                            f"Replace ONLY the [___] blank so it matches the English verse and project vocabulary. "
                            f"Output ONLY the 1-4 replacement words inside <infill>...</infill>."
                        ),
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Project examples:\n{ex3}\n\nProject vocabulary:\n{g_str}{miss_txt}\n\n"
                            f"English verse: {u['source']}\nDraft with flagged foreign/repeated span masked:\n{masked}\n"
                            f"(Flagged span: \"{old_span}\")\nRespond ONLY with <infill>...</infill>."
                        ),
                    },
                ]
                enc = tok(render(msgs), return_tensors="pt").to("cuda:0")
                in_l = enc["input_ids"].shape[1]
                inf_tok = 36 if script != "Latin" else 22
                with torch.no_grad():
                    out = model.generate(
                        **enc, max_new_tokens=inf_tok, do_sample=True, temperature=0.7, top_p=0.95,
                        num_return_sequences=6, pad_token_id=tok.pad_token_id,
                    )
                infills = [parse_tag(tok.decode(out[b, in_l:], skip_special_tokens=True), "infill") for b in range(6)]
                spliced = []
                for inf in infills:
                    if not inf or len(inf.split()) > 6:
                        continue
                    sp = " ".join(masked.replace("[___]", inf).split()).strip()
                    if sp and sp != base_txt:
                        spliced.append(sp)

                if spliced:
                    cands = [base_txt] + spliced
                    bds = sc.score_batch(u["source"], cands)
                    iso = np.array([b.total for b in bds], dtype=np.float64)
                    # Anchor semantics against the verse's saved K=8 micro pool (MBR consensus!)
                    pool_mbr = np.array([
                        sum(chrf_pp(c, p) for p in pool if p) / max(1, len(pool)) for c in cands
                    ], dtype=np.float64)
                    # Joint gate: BOTH FastIso improves (+0.15) AND pool-MBR doesn't drop by > 1.5 chrF++!
                    best_j = 0
                    best_joint = -1e9
                    iz = (iso - np.mean(iso)) / (np.std(iso) + 1e-6)
                    mz = (pool_mbr - np.mean(pool_mbr)) / (np.std(pool_mbr) + 1e-6)
                    for j in range(1, len(cands)):
                        if iso[j] > iso[0] + 0.15 and pool_mbr[j] >= pool_mbr[0] - 1.5:
                            jt = 0.50 * iz[j] + 0.50 * mz[j]
                            if jt > best_joint:
                                best_joint = jt
                                best_j = j
                    if best_j > 0:
                        final_txt = cands[best_j]
                        accepted += 1
                        c0, c1 = chrf_pp(base_txt, u["gold"]), chrf_pp(final_txt, u["gold"])
                        if c1 > c0 + 1e-4:
                            wins += 1
                        elif c1 < c0 - 1e-4:
                            losses += 1
            new_drafts.append(final_txt)

        golds = [u["gold"] for u in units]
        bv = float(np.mean([chrf_pp(h, g) for h, g in zip(drafts, golds)]))
        sv = float(np.mean([chrf_pp(h, g) for h, g in zip(new_drafts, golds)]))
        bd = chrf_pp(" ".join(drafts), " ".join(golds))
        sd = chrf_pp(" ".join(new_drafts), " ".join(golds))
        base_v.append(bv); safe_v.append(sv); base_d.append(bd); safe_d.append(sd)
        print(f"  [{code}] Micro-A={bv:5.2f} -> SafeDopplerInfill={sv:5.2f} ({sv-bv:+.2f}) | Doc {bd:5.2f} -> {sd:5.2f}", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "base_verse_chrf": float(np.mean(base_v)),
        "safe_infill_verse_chrf": float(np.mean(safe_v)),
        "delta_verse": float(np.mean(safe_v) - np.mean(base_v)),
        "base_doc_chrf": float(np.mean(base_d)),
        "safe_infill_doc_chrf": float(np.mean(safe_d)),
        "triggered": triggered,
        "accepted": accepted,
        "wins": wins,
        "losses": losses,
    }
    print(f"  MACRO: Micro-A={res['base_verse_chrf']:.2f} -> SafeInfill={res['safe_infill_verse_chrf']:.2f} ({res['delta_verse']:+.2f}) | triggered={triggered}, accepted={accepted}, W/L={wins}/{losses}")
    return res


def run_logit_bias_benchmark() -> dict[str, Any]:
    """Part 2: Dynamic Project-Glossary Soft Logit Bias Decoding on frozen panel_100.json (1.5B & 4B)."""
    print("\n=== TRACK 8B.2: DYNAMIC PROJECT-GLOSSARY SOFT LOGIT BIAS DECODING (panel_100.json, 5 Sparse Langs) ===", flush=True)
    units = json.loads((LADDER_DIR / "panel_100.json").read_text(encoding="utf-8"))
    by_lg: dict[str, set[int]] = {}
    for u in units:
        by_lg.setdefault(u["lang"], set()).add(u["index"])

    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"
    scorers = {}
    for code, fname, _, _ in SPARSE5:
        pair = CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref)
        excl = by_lg[code]
        corp = [{"source": pair.source_lines[i], "gold": pair.target_lines[i]} for i in pair.valid_indices if i not in excl]
        scorers[code] = FastIsomorphismScorerV12(corp, fit_cal=True, index_cap=1000, lexical_rows=corp)

    results = {}
    for model_id, tag, is_q3, base_greedy_ref in [
        ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen2.5-1.5B", False, 32.24),
        ("Qwen/Qwen3-4B", "Qwen3-4B", True, 35.09),
    ]:
        print(f"\n--- Loading {tag} ({model_id}) on GPU 0 ---", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda:0").eval()
        dev = torch.device("cuda:0")

        def render(msgs: list[dict[str, str]]) -> str:
            kw = {"tokenize": False, "add_generation_prompt": True}
            if is_q3:
                kw["enable_thinking"] = False
            return tok.apply_chat_template(msgs, **kw)

        by_cond: dict[str, dict[str, list[float]]] = {
            c: {lg: [] for lg, _, _, _ in SPARSE5}
            for c in ("gloss_b0", "gloss_b1", "gloss_b2", "gloss_b1_bo8_prod")
        }
        t0 = time.time()
        for idx_u, u in enumerate(units):
            lg = u["lang"]
            sc = scorers[lg]
            max_tok = 260 if u["script"] != "Latin" else 160
            hints = extract_verse_glossary(sc, u["source"], max_terms=10)
            g_str = format_glossary_hints(hints)
            tids = glossary_token_ids(tok, hints)

            enc = tok(render(make_glossary_prompt_msgs(u, g_str)), return_tensors="pt").to(dev)
            in_l = enc["input_ids"].shape[1]

            with torch.no_grad():
                # 1. Glossary prompt, bias = 0.0 (Greedy)
                o0 = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id)
                t0_txt = parse_tag(tok.decode(o0[0, in_l:], skip_special_tokens=True))

                # 2. Glossary prompt + Soft Logit Bias (+1.0, Greedy)
                lp1 = LogitsProcessorList([GlossaryLogitBiasProcessor(tids, 1.0, dev)])
                o1 = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, logits_processor=lp1, pad_token_id=tok.pad_token_id)
                t1_txt = parse_tag(tok.decode(o1[0, in_l:], skip_special_tokens=True))

                # 3. Glossary prompt + Soft Logit Bias (+2.0, Greedy)
                lp2 = LogitsProcessorList([GlossaryLogitBiasProcessor(tids, 2.0, dev)])
                o2 = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, logits_processor=lp2, pad_token_id=tok.pad_token_id)
                t2_txt = parse_tag(tok.decode(o2[0, in_l:], skip_special_tokens=True))

                # 4. Glossary prompt + Soft Logit Bias (+1.0, Bo8 + Greedy -> Soft Iso+MBR)
                os8 = model.generate(
                    **enc, max_new_tokens=max_tok, do_sample=True, temperature=0.8, top_p=0.95,
                    num_return_sequences=8, logits_processor=lp1, pad_token_id=tok.pad_token_id,
                )
                s8 = [parse_tag(tok.decode(os8[b, in_l:], skip_special_tokens=True)) for b in range(8)]

            pool = [t1_txt] + s8
            bds = sc.score_batch(u["source"], pool)
            iso = np.array([b.total for b in bds], dtype=np.float64)
            mbr = mbr_scores(pool)
            bo8_txt = pool[soft_fuse(iso, mbr, w_iso=0.45)]

            by_cond["gloss_b0"][lg].append(chrf_pp(t0_txt, u["gold"]))
            by_cond["gloss_b1"][lg].append(chrf_pp(t1_txt, u["gold"]))
            by_cond["gloss_b2"][lg].append(chrf_pp(t2_txt, u["gold"]))
            by_cond["gloss_b1_bo8_prod"][lg].append(chrf_pp(bo8_txt, u["gold"]))
            if (idx_u + 1) % 25 == 0:
                print(f"  [{tag}] {idx_u + 1}/100 done ({time.time() - t0:.1f}s)", flush=True)

        del model, tok
        gc.collect()
        torch.cuda.empty_cache()

        m_res = {
            "base_greedy_no_gloss": base_greedy_ref,
            **{k: float(np.mean([np.mean(v) for v in d.values()])) for k, d in by_cond.items()},
            "per_lang_b1": {lg: float(np.mean(by_cond["gloss_b1"][lg])) for lg, _, _, _ in SPARSE5},
            "per_lang_b1_bo8": {lg: float(np.mean(by_cond["gloss_b1_bo8_prod"][lg])) for lg, _, _, _ in SPARSE5},
        }
        print(
            f"  [{tag}] BaseGreedy={base_greedy_ref:.2f} | Gloss(b=0)={m_res['gloss_b0']:.2f} | "
            f"Gloss+Bias1={m_res['gloss_b1']:.2f} | Gloss+Bias2={m_res['gloss_b2']:.2f} | "
            f"Gloss+Bias1+Bo8={m_res['gloss_b1_bo8_prod']:.2f}",
            flush=True,
        )
        results[tag] = m_res
    return results


def main():
    r_infill = run_safe_doppler_infill()
    r_logit = run_logit_bias_benchmark()
    out = {"safe_doppler_infill": r_infill, "glossary_logit_bias": r_logit}
    (OUT_DIR / "track8b_decoding_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    log_experiment({"track": "track8b_zero_train_decoding", "name": "safe_doppler_infill_and_glossary_logit_bias", "summary": out})
    print(f"\nSaved Track 8B results -> {OUT_DIR / 'track8b_decoding_results.json'}")


if __name__ == "__main__":
    main()
