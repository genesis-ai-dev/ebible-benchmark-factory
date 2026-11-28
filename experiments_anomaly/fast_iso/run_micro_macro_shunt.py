"""Experiment 7B: Contiguous-Chapter Micro <-> Macro Shunting Benchmark.

Evaluates 5 sparse FLORES-absent languages (aii, sus, gun, agr, kue) on 1 complete contiguous
20-verse New Testament passage each (100 contiguous verses, strictly excluded with +-5 verse buffer):

  1. Qwen3-4B Isolated Greedy           (10-shot verse-by-verse baseline)
  2. Qwen3-4B Micro-A                   (FastIBM1 Glossary + Rolling 3-verse context + Bo8 FastIso+MBR)
  3. Qwen3-4B Micro-B                   (Micro-A + CPU Span Stitching + LOSO Surgical Fill-in-the-Blank)
  4. Qwen3-4B Micro -> Macro            (Micro-B + CPU Drift Scan + 1-call Gemma-4-A4B Diff Harmonizer)
  5. Qwen3-4B Micro -> Macro -> Micro   (Round-trip shunt: macro chapter locks re-verify/re-pick micro pool)
  6. Gemma-4-26B-A4B Isolated Greedy    (4B active MoE baseline)
  7. Gemma-4-26B-A4B Full Shunt         (Glossary + Rolling + Bo4 + Stitch + 1-call Macro Harmonizer)
  8. Qwen3.8-27B Isolated Greedy        (27B dense ceiling baseline)

Measures Verse chrF++, Chapter/Doc chrF++, Intra-Chapter Terminology Consistency, Transition Isomorphism,
and wall-clock latency per 20-verse chapter.
"""
from __future__ import annotations

import gc
import json
import os
import re
import sys
import time
import urllib.request
from collections import Counter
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
from fast_iso_scorer import FastIsomorphismScorer, _tokenize
from harness import log_experiment
from span_engine import (
    STOP_EN,
    extract_verse_glossary,
    format_glossary_hints,
    localize_anomalous_spans,
    scan_passage_drift,
    stitch_draft_lattice,
)

CORPUS_DIR = Path.home() / "frontierrnd" / "ebible-corpus"
OUT_DIR = Path("experiments_anomaly/fast_iso/shunt_chapters")
OUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = [
    ("aii", "aii-aii.txt", "Assyrian Neo-Aramaic", "Syriac"),
    ("sus", "sus-susa.txt", "Susu", "Arabic"),
    ("gun", "gun-gun.txt", "Mbyá Guaraní", "Latin"),
    ("agr", "agr-agr.txt", "Aguaruna", "Latin"),
    ("kue", "kue-kue.txt", "Kuman", "Latin"),
]
CHAPTER_LEN = 20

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
        if not (cands[i] or "").strip():
            out[i] = -1.0
            continue
        out[i] = sum(chrf_pp(cands[i], cands[j]) for j in range(k) if j != i) / max(1, k - 1)
    return out


def soft_fuse_idx(iso: np.ndarray, mbr: np.ndarray, w_iso: float = 0.45) -> int:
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


def build_contiguous_chapters() -> tuple[dict[str, list[dict[str, Any]]], dict[str, FastIsomorphismScorer]]:
    panel_path = OUT_DIR / "panel_chapters_5x20.json"
    vref = CORPUS_DIR / "vref.txt"
    src_file = CORPUS_DIR / "eng-engULB.txt"

    pairs = {code: CorpusPair.load(str(src_file), str(CORPUS_DIR / fname), vref) for code, fname, _, _ in LANGUAGES}

    if panel_path.exists():
        chapters = json.loads(panel_path.read_text(encoding="utf-8"))
    else:
        # Find a clean contiguous 20-verse NT passage present in ALL 5 languages!
        # Prefer narrative/epistle passage in John / Luke / Acts / Romans with rich repeated terminology.
        common_valid = set(pairs[LANGUAGES[0][0]].valid_indices)
        for code, _, _, _ in LANGUAGES[1:]:
            common_valid &= set(pairs[code].valid_indices)

        ref_pair = pairs[LANGUAGES[0][0]]
        chosen_block: list[int] | None = None
        for start in range(25500, 29500):  # Luke/John/Acts/Romans range
            block = list(range(start, start + CHAPTER_LEN))
            if all(i in common_valid for i in block):
                # Ensure all 20 verses belong to the SAME book & chapter, decent word lengths
                chap_ids = {ref_pair.verse_references[i].rsplit(":", 1)[0] for i in block}
                lens = [len(ref_pair.source_lines[i].split()) for i in block]
                if len(chap_ids) == 1 and min(lens) >= 7 and max(lens) <= 38 and 14 <= np.mean(lens) <= 26:
                    chosen_block = block
                    break
        assert chosen_block is not None, "Could not find a common 20-verse NT chapter!"
        print(
            f"Selected common contiguous chapter: {ref_pair.verse_references[chosen_block[0]]} .. "
            f"{ref_pair.verse_references[chosen_block[-1]]} ({len(chosen_block)} verses)",
            flush=True,
        )

        chapters = {}
        excl_set = set(range(chosen_block[0] - 5, chosen_block[-1] + 6))
        for code, _, lname, script in LANGUAGES:
            pair = pairs[code]
            corpus = [
                {"source": pair.source_lines[i], "gold": pair.target_lines[i]}
                for i in pair.valid_indices if i not in excl_set
            ]
            vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=25000)
            X_s = vec.fit_transform([r["source"] for r in corpus])
            chap_units = []
            for pos, idx in enumerate(chosen_block):
                src = pair.source_lines[idx]
                gold = pair.target_lines[idx]
                sims = (X_s @ vec.transform([src]).T).toarray().ravel()
                top10 = np.argpartition(sims, -10)[-10:]
                top10 = top10[np.argsort(sims[top10])[::-1]]
                chap_units.append({
                    "unit_id": f"{code}_{idx}",
                    "pos": pos,
                    "lang": code,
                    "lang_name": lname,
                    "script": script,
                    "index": idx,
                    "verse_id": pair.verse_references[idx],
                    "source": src,
                    "gold": gold,
                    "examples": [corpus[int(j)] for j in top10],
                })
            chapters[code] = chap_units
        panel_path.write_text(json.dumps(chapters, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build M=1000 sub-millisecond FastIsomorphismScorer for each language (strictly excluding chapter +-5)
    scorers: dict[str, FastIsomorphismScorer] = {}
    for code, _, _, _ in LANGUAGES:
        pair = pairs[code]
        idxs = [u["index"] for u in chapters[code]]
        excl_set = set(range(min(idxs) - 5, max(idxs) + 6))
        corp = [{"source": pair.source_lines[i], "gold": pair.target_lines[i]} for i in pair.valid_indices if i not in excl_set]
        step = len(corp) / 1000.0 if len(corp) > 1000 else 1.0
        sub = [corp[int(i * step)] for i in range(min(1000, len(corp)))]
        scorers[code] = FastIsomorphismScorer(sub, fit_cal=True)
    return chapters, scorers


def make_isolated_msgs(u: dict) -> list[dict[str, str]]:
    ex_block = "\n\n".join(
        f"Example {i}:\nEnglish: {e['source']}\n{u['lang_name']}: {e['gold']}"
        for i, e in enumerate(u["examples"], 1)
    )
    sys_msg = (
        f"You are an expert Bible translator translating from English into {u['lang_name']} ({u['script']} script). "
        f"Match the exact orthography, script, terminology, and concise style of the reference examples. "
        f"Output ONLY the translation inside <translation>...</translation> tags, with no commentary."
    )
    user_msg = (
        f"Reference examples from this {u['lang_name']} translation:\n\n{ex_block}\n\n"
        f"Now translate this English verse into {u['lang_name']}:\n"
        f"English: {u['source']}\n"
        f"Respond ONLY with <translation>...</translation>."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def make_micro_msgs(
    u: dict,
    glossary_str: str,
    prev_context: list[tuple[str, str, str]],
) -> list[dict[str, str]]:
    """Glossary-hinted + rolling-passage-context micro prompt."""
    ex_block = "\n\n".join(
        f"Example {i}:\nEnglish: {e['source']}\n{u['lang_name']}: {e['gold']}"
        for i, e in enumerate(u["examples"][:8], 1)
    )
    ctx_block = ""
    if prev_context:
        lines = [f"  [{vid}] EN: {es}\n        {u['lang_name']}: {ts}" for vid, es, ts in prev_context[-3:]]
        ctx_block = "\n\nImmediately preceding verses in this chapter (maintain consistent terminology, tense, and discourse flow):\n" + "\n".join(lines)
    gloss_block = ""
    if glossary_str:
        gloss_block = f"\n\nVerified project vocabulary for key terms in this verse:\n{glossary_str}"

    sys_msg = (
        f"You are an expert Bible translator translating from English into {u['lang_name']} ({u['script']} script). "
        f"Match the exact orthography, script, terminology, and flow of the project examples and preceding chapter verses. "
        f"Output ONLY the translation inside <translation>...</translation> tags, with no commentary."
    )
    user_msg = (
        f"Reference examples from this {u['lang_name']} translation:\n\n{ex_block}"
        f"{ctx_block}{gloss_block}\n\n"
        f"Now translate verse {u['verse_id']} into {u['lang_name']}:\n"
        f"English: {u['source']}\n"
        f"Respond ONLY with <translation>...</translation>."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def make_infill_msgs(
    u: dict,
    masked_template: str,
    old_span: str,
    missing_terms: list[tuple[str, str]],
    glossary_str: str,
) -> list[dict[str, str]]:
    miss_str = ""
    if missing_terms:
        miss_str = "\nPossibly missing project term(s): " + ", ".join(f"{s} -> {t}" for s, t in missing_terms[:3])
    gloss_str = f"\nProject vocabulary hints:\n{glossary_str}" if glossary_str else ""
    sys_msg = (
        f"You are a surgical {u['lang_name']} ({u['script']} script) translation editor. "
        f"Fill ONLY the [___] blank in the draft translation so it accurately matches the English verse and project vocabulary. "
        f"Output ONLY the replacement words for [___] inside <infill>...</infill> tags (1 to 5 words, nothing else)."
    )
    user_msg = (
        f"English verse: {u['source']}\n"
        f"Current {u['lang_name']} draft with anomalous span masked:\n{masked_template}\n"
        f"(Previous span was: \"{old_span}\"){miss_str}{gloss_str}\n\n"
        f"Output ONLY the improved replacement phrase for [___] inside <infill>...</infill>."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def make_macro_harmonize_msgs(
    units: list[dict],
    drafts: list[str],
    drift: dict[str, Any],
    chapter_glossary: list[tuple[str, str]],
) -> list[dict[str, str]]:
    lname = units[0]["lang_name"]
    script = units[0]["script"]
    verse_lines = []
    for i, (u, d) in enumerate(zip(units, drafts)):
        flag = "  <-- [FLAGGED]" if i in drift["flagged_verses"] else ""
        verse_lines.append(f"V{i} ({u['verse_id']}){flag}\n  EN: {u['source']}\n  {lname}: {d}")

    split_lines = []
    for ts in drift["term_splits"][:6]:
        split_lines.append(
            f"  - English '{ts['src_word']}' in verses {ts['verse_indices']}: forms={ts['forms']}, missing_in={ts['missing_indices']} (preferred project form: '{ts['dominant']}')"
        )
    split_block = "\n".join(split_lines) if split_lines else "  (no major lexical splits flagged)"
    gloss_block = ", ".join(f"{s}={t}" for s, t in chapter_glossary[:12])

    sys_msg = (
        f"You are a senior {lname} ({script} script) passage-level translation harmonizer. "
        f"Review the full 20-verse passage for cross-verse terminology consistency, pronoun/tense continuity, and natural discourse flow. "
        f"DO NOT rewrite verses that are already accurate and consistent. "
        f"Output ONLY a strict JSON object mapping verse numbers (strings like \"3\", \"14\") to improved {lname} translations "
        f"for ONLY the 2 to 6 verses that genuinely need harmonization. No markdown fences or commentary."
    )
    user_msg = (
        f"Passage-level consistency audit:\n{split_block}\n"
        f"Key project glossary terms: {gloss_block}\n\n"
        f"Full 20-verse draft passage:\n\n" + "\n".join(verse_lines) + "\n\n"
        f"Return ONLY a JSON object with minimal surgical patches for the 2 to 6 verses needing harmonization (keep all other verses untouched)."
    )
    return [{"role": "system", "content": sys_msg}, {"role": "user", "content": user_msg}]


def update_passage_locks(
    locks: dict[str, str],
    scorer: FastIsomorphismScorer,
    source: str,
    finalized_tgt: str,
) -> None:
    """Lock high-confidence content terms once rendered cleanly in the chapter."""
    if scorer.ibm1 is None:
        return
    ibm = scorer.ibm1
    t_set = set(_tokenize(finalized_tgt))
    for sw in set(_tokenize(source)):
        if len(sw) < 4 or sw in STOP_EN or sw in locks or ibm.src_df.get(sw, 0) < 3:
            continue
        tmap = ibm.t_given_s.get(sw, {})
        matched = [(t, p) for t, p in tmap.items() if t in t_set and p >= 0.15]
        if matched:
            matched.sort(key=lambda x: x[1], reverse=True)
            locks[sw] = matched[0][0]


def call_openai_local(
    url: str,
    model_name: str,
    messages: list[dict[str, str]],
    temperature: float,
    max_tokens: int = 240,
    seed: int | None = None,
) -> str:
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
    if "qwen" in model_name.lower():
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(5)
    msg = body["choices"][0]["message"]
    content = (msg.get("content") or "").strip()
    if not content and msg.get("reasoning_content") and max_tokens < 600:
        return call_openai_local(url, model_name, messages, temperature, max_tokens=768, seed=seed)
    return content


def parse_json_patches(raw: str, n_verses: int) -> dict[int, str]:
    txt = THINK_RE.sub("", raw or "").strip()
    # Strip markdown fences if present
    txt = re.sub(r"^```(?:json)?\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)
    m = re.search(r"\{.*\}", txt, flags=re.DOTALL)
    if not m:
        return {}
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return {}
    if not isinstance(obj, dict):
        return {}
    patches: dict[int, str] = {}
    for k, v in obj.items():
        if not isinstance(v, str) or not v.strip():
            continue
        km = re.search(r"\d+", str(k))
        if km:
            vi = int(km.group(0))
            if 0 <= vi < n_verses:
                patches[vi] = " ".join(v.split()).strip()
    return patches


def apply_dual_gated_macro_patches(
    scorer: FastIsomorphismScorer,
    sources: list[str],
    drafts: list[str],
    patches: dict[int, str],
) -> tuple[list[str], int, int]:
    """Accept each macro patch ONLY if it does not degrade local FastIso > 0.35 AND improves/holds 3-verse window."""
    cur = list(drafts)
    accepted = 0
    proposed = len(patches)
    for vi, cand in sorted(patches.items()):
        if not cand or cand == cur[vi]:
            continue
        b_old, b_new = scorer.score_batch(sources[vi], [cur[vi], cand])
        # Check 3-verse window centered on vi
        lo = max(0, vi - 1)
        hi = min(len(sources), vi + 2)
        ws = " ".join(sources[lo:hi])
        wt_old = " ".join(cur[lo:hi])
        cur_try = list(cur)
        cur_try[vi] = cand
        wt_new = " ".join(cur_try[lo:hi])
        w_old, w_new = scorer.score_batch(ws, [wt_old, wt_new])
        # Dual gate: macro window improves (or holds with better local) AND local doesn't collapse!
        if (w_new.total >= w_old.total - 0.15 and b_new.total >= b_old.total - 0.35) or (b_new.total > b_old.total + 0.20):
            cur[vi] = cand
            accepted += 1
    return cur, accepted, proposed


def round_trip_macro_to_micro(
    scorer: FastIsomorphismScorer,
    units: list[dict],
    macro_drafts: list[str],
    micro_pools: list[list[str]],
) -> tuple[list[str], int]:
    """Macro -> Micro back-propagation (zero LLM calls!):
    Extract harmonized chapter terminology from Macro pass, then check if any verse's saved micro pool
    has a draft that BETTER aligns with BOTH the harmonized chapter vocabulary AND 3-verse macro window!
    """
    sources = [u["source"] for u in units]
    # Extract dominant chapter terms from harmonized macro passage
    term_counts: dict[str, Counter[str]] = {}
    if scorer.ibm1 is not None:
        ibm = scorer.ibm1
        for s, t in zip(sources, macro_drafts):
            t_set = set(_tokenize(t))
            for sw in set(_tokenize(s)):
                if len(sw) < 4 or sw in STOP_EN or ibm.src_df.get(sw, 0) < 3:
                    continue
                tmap = ibm.t_given_s.get(sw, {})
                matched = [(tw, p) for tw, p in tmap.items() if tw in t_set and p >= 0.12]
                if matched:
                    matched.sort(key=lambda x: x[1], reverse=True)
                    term_counts.setdefault(sw, Counter())[matched[0][0]] += 1
    chapter_dom = {sw: cnt.most_common(1)[0][0] for sw, cnt in term_counts.items() if cnt.most_common(1)[0][1] >= 2}

    cur = list(macro_drafts)
    swaps = 0
    for vi, (u, pool) in enumerate(zip(units, micro_pools)):
        cands = list(dict.fromkeys([cur[vi]] + [c for c in pool if (c or "").strip()]))
        if len(cands) < 2:
            continue
        # Score all candidates on local FastIso + 3-verse macro window + chapter terminology bonus!
        b_loc = scorer.score_batch(u["source"], cands)
        lo, hi = max(0, vi - 1), min(len(sources), vi + 2)
        ws = " ".join(sources[lo:hi])
        win_cands = []
        for c in cands:
            tmp = list(cur)
            tmp[vi] = c
            win_cands.append(" ".join(tmp[lo:hi]))
        b_win = scorer.score_batch(ws, win_cands)

        # Relevant locked chapter terms for this verse
        v_src = set(_tokenize(u["source"]))
        req_terms = [chapter_dom[sw] for sw in v_src if sw in chapter_dom]

        def score_c(idx: int) -> float:
            t_set = set(_tokenize(cands[idx]))
            term_bonus = sum(0.35 for tw in req_terms if tw in t_set)
            return 0.55 * b_loc[idx].total + 0.45 * b_win[idx].total + term_bonus

        base_sc = score_c(0)
        best_i = 0
        best_sc = base_sc
        for j in range(1, len(cands)):
            sc_j = score_c(j)
            if sc_j > best_sc + 0.25:
                best_sc = sc_j
                best_i = j
        if best_i != 0:
            cur[vi] = cands[best_i]
            swaps += 1
    return cur, swaps


def evaluate_chapter_system(
    chapters: dict[str, list[dict]],
    scorers: dict[str, FastIsomorphismScorer],
    preds_by_lang: dict[str, list[str]],
) -> dict[str, Any]:
    v_chrfs, doc_chrfs, t_cons, tr_isos = [], [], [], []
    per_lang = {}
    for code, _, _, _ in LANGUAGES:
        units = chapters[code]
        srcs = [u["source"] for u in units]
        golds = [u["gold"] for u in units]
        hyps = preds_by_lang[code]
        vc = float(np.mean([chrf_pp(h, g) for h, g in zip(hyps, golds)]))
        dc = chrf_pp(" ".join(hyps), " ".join(golds))
        dr = scan_passage_drift(scorers[code], srcs, hyps)
        v_chrfs.append(vc)
        doc_chrfs.append(dc)
        t_cons.append(dr["term_consistency_rate"])
        tr_isos.append(dr["transition_iso"])
        per_lang[code] = {
            "verse_chrf": vc,
            "doc_chrf": dc,
            "term_cons": dr["term_consistency_rate"],
            "trans_iso": dr["transition_iso"],
        }
    return {
        "macro": {
            "verse_chrf": float(np.mean(v_chrfs)),
            "doc_chrf": float(np.mean(doc_chrfs)),
            "term_cons": float(np.mean(t_cons)),
            "trans_iso": float(np.mean(tr_isos)),
        },
        "per_lang": per_lang,
    }


def run_qwen4b_micro(chapters: dict[str, list[dict]], scorers: dict[str, FastIsomorphismScorer]) -> dict[str, Any]:
    cache_path = OUT_DIR / "qwen3_4b_chapters.json"
    if cache_path.exists():
        print(f"[Qwen3-4B] Loaded cached chapter outputs -> {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print("\n=== RUNNING QWEN3-4B MICRO ENGINE (Isolated Greedy + Micro-A Glossary/Rolling/Bo8 + Micro-B Stitch & Surgical Infill) ===", flush=True)
    t_load = time.time()
    model_id = "Qwen/Qwen3-4B"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda:0").eval()
    print(f"  Loaded {model_id} in {time.time() - t_load:.1f}s", flush=True)

    def render(msgs: list[dict[str, str]]) -> str:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)

    res: dict[str, Any] = {
        "isolated_greedy": {},
        "micro_a": {},
        "micro_a_stitched": {},
        "micro_b_infilled": {},
        "micro_pools": {},
        "stats": {"infill_attempted": 0, "infill_accepted": 0, "sec_isolated": 0.0, "sec_micro_a": 0.0, "sec_infill": 0.0},
    }

    for code, _, _, script in LANGUAGES:
        units = chapters[code]
        sc = scorers[code]
        max_tok = 260 if script != "Latin" else 160
        iso_greedys: list[str] = []
        micro_a: list[str] = []
        micro_stitched: list[str] = []
        micro_infilled: list[str] = []
        pools: list[list[str]] = []

        # 1. Isolated Greedy baseline
        t0 = time.time()
        for u in units:
            enc = tok(render(make_isolated_msgs(u)), return_tensors="pt").to("cuda:0")
            in_l = enc["input_ids"].shape[1]
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id)
            iso_greedys.append(parse_tag(tok.decode(out[0, in_l:], skip_special_tokens=True), "translation"))
        res["stats"]["sec_isolated"] += time.time() - t0

        # 2. Micro-A (Glossary + Rolling 3-verse Context + Greedy + 8 samples -> Soft Iso+MBR)
        #    + Micro-B (CPU Span Stitching + LOSO Surgical Fill-in-the-Blank)
        locks: dict[str, str] = {}
        prev_ctx: list[tuple[str, str, str]] = []
        t1 = time.time()
        t_inf_lang = 0.0

        for u in units:
            hints = extract_verse_glossary(sc, u["source"], max_terms=8, passage_locks=locks)
            g_str = format_glossary_hints(hints)
            enc = tok(render(make_micro_msgs(u, g_str, prev_ctx)), return_tensors="pt").to("cuda:0")
            in_l = enc["input_ids"].shape[1]

            with torch.no_grad():
                g_out = model.generate(**enc, max_new_tokens=max_tok, do_sample=False, pad_token_id=tok.pad_token_id)
                g_txt = parse_tag(tok.decode(g_out[0, in_l:], skip_special_tokens=True), "translation")

                s_out = model.generate(
                    **enc,
                    max_new_tokens=max_tok,
                    do_sample=True,
                    temperature=0.8,
                    top_p=0.95,
                    num_return_sequences=8,
                    pad_token_id=tok.pad_token_id,
                )
                samples = [parse_tag(tok.decode(s_out[b, in_l:], skip_special_tokens=True), "translation") for b in range(8)]

            pool = [g_txt] + samples
            pools.append(pool)

            # Soft FastIso + MBR selection
            bds = sc.score_batch(u["source"], pool)
            iso_arr = np.array([b.total for b in bds], dtype=np.float64)
            mbr_arr = mbr_scores(pool)
            ma_txt = pool[soft_fuse_idx(iso_arr, mbr_arr, w_iso=0.45)]
            micro_a.append(ma_txt)

            # CPU Span Stitching + Glossary-Backed Surgical Vocabulary Swaps (proven +0.43 in Exp 7A!)
            st_txt, _ = stitch_draft_lattice(sc, u["source"], pool, w_iso=0.45, max_edits=3, min_support=2, use_glossary_swaps=True)
            micro_stitched.append(st_txt)

            # Surgical Fill-in-the-Blank on flagged anomalous spans ONLY!
            ti0 = time.time()
            rep = localize_anomalous_spans(sc, u["source"], st_txt, max_window=2)
            final_txt = st_txt
            if rep.worst_span_idx is not None and (rep.worst_span_gain > 0.30 or rep.foreign_tokens or rep.missing_terms):
                res["stats"]["infill_attempted"] += 1
                inf_msgs = make_infill_msgs(u, rep.masked_template, rep.worst_span_text, rep.missing_terms, g_str)
                i_enc = tok(render(inf_msgs), return_tensors="pt").to("cuda:0")
                i_in = i_enc["input_ids"].shape[1]
                inf_tok = 40 if script != "Latin" else 24
                with torch.no_grad():
                    i_out = model.generate(
                        **i_enc,
                        max_new_tokens=inf_tok,
                        do_sample=True,
                        temperature=0.75,
                        top_p=0.95,
                        num_return_sequences=6,
                        pad_token_id=tok.pad_token_id,
                    )
                infills = [parse_tag(tok.decode(i_out[b, i_in:], skip_special_tokens=True), "infill") for b in range(6)]
                spliced = []
                for inf in infills:
                    if not inf or len(inf.split()) > 8:
                        continue
                    sp = " ".join(rep.masked_template.replace("[___]", inf).split()).strip()
                    if sp and sp != st_txt:
                        spliced.append(sp)
                if spliced:
                    all_c = [st_txt] + spliced
                    sp_bds = sc.score_batch(u["source"], all_c)
                    best_j = int(np.argmax([b.total for b in sp_bds]))
                    # Strict monotonic gate: ONLY accept surgical infill if FastIso strictly improves by >= +0.18!
                    if best_j > 0 and sp_bds[best_j].total > sp_bds[0].total + 0.18:
                        final_txt = all_c[best_j]
                        res["stats"]["infill_accepted"] += 1
            t_inf_lang += time.time() - ti0

            micro_infilled.append(final_txt)
            update_passage_locks(locks, sc, u["source"], final_txt)
            prev_ctx.append((u["verse_id"], u["source"], final_txt))

        res["stats"]["sec_micro_a"] += (time.time() - t1) - t_inf_lang
        res["stats"]["sec_infill"] += t_inf_lang
        res["isolated_greedy"][code] = iso_greedys
        res["micro_a"][code] = micro_a
        res["micro_a_stitched"][code] = micro_stitched
        res["micro_b_infilled"][code] = micro_infilled
        res["micro_pools"][code] = pools
        print(f"  [Qwen3-4B/{code}] done (infill accepted {res['stats']['infill_accepted']}/{res['stats']['infill_attempted']})", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    cache_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def run_gemma4_macro_and_baseline(
    chapters: dict[str, list[dict]],
    scorers: dict[str, FastIsomorphismScorer],
    q4b_res: dict[str, Any],
) -> dict[str, Any]:
    cache_path = OUT_DIR / "gemma4_shunt_chapters.json"
    if cache_path.exists():
        print(f"[Gemma-4-A4B] Loaded cached outputs -> {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = "http://127.0.0.1:8080/v1/chat/completions"
    print("\n=== RUNNING GEMMA-4-26B-A4B (Macro Harmonizer for Qwen3-4B + Gemma-4 Isolated & Full Shunt) ===", flush=True)
    _ = call_openai_local(url, "gemma-4-26b", [{"role": "user", "content": "OK"}], temperature=0.0, max_tokens=8)

    res: dict[str, Any] = {
        "q4b_macro_harmonized": {},
        "q4b_roundtrip": {},
        "gemma4_isolated_greedy": {},
        "gemma4_micro_shunt": {},
        "gemma4_full_shunt": {},
        "stats": {
            "q4b_macro_sec": 0.0, "q4b_macro_accepted": 0, "q4b_macro_proposed": 0, "q4b_rt_swaps": 0,
            "g4_iso_sec": 0.0, "g4_shunt_sec": 0.0, "g4_macro_accepted": 0, "g4_macro_proposed": 0,
        },
    }

    for code, _, _, script in LANGUAGES:
        units = chapters[code]
        sc = scorers[code]
        srcs = [u["source"] for u in units]
        max_tok = 280 if script != "Latin" else 180

        # A. Tier-2 Macro Harmonization of Qwen3-4B's Micro-B chapter (ONE single call per chapter!)
        q4b_drafts = q4b_res["micro_b_infilled"][code]
        t_m = time.time()
        drift = scan_passage_drift(sc, srcs, q4b_drafts)
        chap_gloss = []
        seen_s = set()
        for u in units:
            for h in extract_verse_glossary(sc, u["source"], max_terms=4):
                if h["src"] not in seen_s:
                    seen_s.add(h["src"])
                    chap_gloss.append((h["src"], h["tgts"][0][0]))
        m_msgs = make_macro_harmonize_msgs(units, q4b_drafts, drift, chap_gloss)
        m_raw = call_openai_local(url, "gemma-4-26b", m_msgs, temperature=0.0, max_tokens=1400, seed=42)
        patches = parse_json_patches(m_raw, len(units))
        harm_drafts, acc, prop = apply_dual_gated_macro_patches(sc, srcs, q4b_drafts, patches)
        res["stats"]["q4b_macro_sec"] += time.time() - t_m
        res["stats"]["q4b_macro_accepted"] += acc
        res["stats"]["q4b_macro_proposed"] += prop
        res["q4b_macro_harmonized"][code] = harm_drafts

        # B. Round-Trip Macro -> Micro back-propagation (zero extra LLM calls!)
        rt_drafts, swaps = round_trip_macro_to_micro(sc, units, harm_drafts, q4b_res["micro_pools"][code])
        res["stats"]["q4b_rt_swaps"] += swaps
        res["q4b_roundtrip"][code] = rt_drafts

        # C. Gemma-4-26B-A4B Isolated Greedy baseline
        t_g0 = time.time()
        g4_iso = [
            parse_tag(call_openai_local(url, "gemma-4-26b", make_isolated_msgs(u), temperature=0.0, max_tokens=max_tok, seed=100), "translation")
            for u in units
        ]
        res["stats"]["g4_iso_sec"] += time.time() - t_g0
        res["gemma4_isolated_greedy"][code] = g4_iso

        # D. Gemma-4-26B-A4B Full Shunt (Glossary + Rolling + Greedy+4 samples + CPU Stitch + 1-call Macro Harmonizer)
        t_g1 = time.time()
        locks: dict[str, str] = {}
        prev_ctx: list[tuple[str, str, str]] = []
        g4_micro = []
        g4_pools = []
        for u in units:
            hints = extract_verse_glossary(sc, u["source"], max_terms=8, passage_locks=locks)
            g_str = format_glossary_hints(hints)
            msgs = make_micro_msgs(u, g_str, prev_ctx)
            g_txt = parse_tag(call_openai_local(url, "gemma-4-26b", msgs, temperature=0.0, max_tokens=max_tok, seed=100), "translation")
            samps = [
                parse_tag(call_openai_local(url, "gemma-4-26b", msgs, temperature=0.8, max_tokens=max_tok, seed=1000 + k), "translation")
                for k in range(4)
            ]
            pool = [g_txt] + samps
            g4_pools.append(pool)
            st_txt, _ = stitch_draft_lattice(sc, u["source"], pool, w_iso=0.45, max_edits=2, min_support=3, use_glossary_swaps=True)
            g4_micro.append(st_txt)
            update_passage_locks(locks, sc, u["source"], st_txt)
            prev_ctx.append((u["verse_id"], u["source"], st_txt))

        # 1-call Macro Self-Harmonizer on Gemma-4's chapter
        drift_g4 = scan_passage_drift(sc, srcs, g4_micro)
        m4_raw = call_openai_local(url, "gemma-4-26b", make_macro_harmonize_msgs(units, g4_micro, drift_g4, chap_gloss), temperature=0.0, max_tokens=1400, seed=42)
        p4 = parse_json_patches(m4_raw, len(units))
        g4_harm, acc4, prop4 = apply_dual_gated_macro_patches(sc, srcs, g4_micro, p4)
        res["stats"]["g4_shunt_sec"] += time.time() - t_g1
        res["stats"]["g4_macro_accepted"] += acc4
        res["stats"]["g4_macro_proposed"] += prop4
        res["gemma4_micro_shunt"][code] = g4_micro
        res["gemma4_full_shunt"][code] = g4_harm
        print(
            f"  [Gemma-4/{code}] Q4B macro patches={acc}/{prop}, rt_swaps={swaps} | G4 macro patches={acc4}/{prop4}",
            flush=True,
        )

    cache_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def run_qwen27b_greedy(chapters: dict[str, list[dict]]) -> dict[str, Any]:
    cache_path = OUT_DIR / "qwen38_27b_greedy_chapters.json"
    if cache_path.exists():
        print(f"[Qwen3.8-27B] Loaded cached outputs -> {cache_path}", flush=True)
        return json.loads(cache_path.read_text(encoding="utf-8"))

    url = os.environ.get("QWEN27_URL", "")
    if not url:
        return {}
    print("\n=== RUNNING QWEN3.8-27B ISOLATED GREEDY CEILING (100 contiguous verses) ===", flush=True)
    res: dict[str, Any] = {"isolated_greedy": {}, "sec_total": 0.0}
    t0 = time.time()
    for code, _, _, script in LANGUAGES:
        max_tok = 280 if script != "Latin" else 180
        res["isolated_greedy"][code] = [
            parse_tag(call_openai_local(url, "qwen3.8-27b", make_isolated_msgs(u), temperature=0.0, max_tokens=max_tok, seed=100), "translation")
            for u in chapters[code]
        ]
        print(f"  [Qwen3.8-27B/{code}] 20/20 done ({time.time() - t0:.1f}s)", flush=True)
    res["sec_total"] = time.time() - t0
    cache_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    chapters, scorers = build_contiguous_chapters()

    if mode in ("all", "q4b"):
        q4b_res = run_qwen4b_micro(chapters, scorers)
    else:
        q4b_res = json.loads((OUT_DIR / "qwen3_4b_chapters.json").read_text(encoding="utf-8"))

    if mode == "q4b":
        return

    if mode in ("all", "gemma4"):
        g4_res = run_gemma4_macro_and_baseline(chapters, scorers, q4b_res)
    else:
        g4_res = json.loads((OUT_DIR / "gemma4_shunt_chapters.json").read_text(encoding="utf-8"))

    if mode == "gemma4":
        return

    q27_res = run_qwen27b_greedy(chapters)

    # Evaluate Gold ceiling metrics (term_cons & trans_iso on human gold chapters!)
    gold_preds = {code: [u["gold"] for u in chapters[code]] for code, _, _, _ in LANGUAGES}
    gold_ev = evaluate_chapter_system(chapters, scorers, gold_preds)

    systems = [
        ("Qwen3-4B Isolated Greedy", q4b_res["isolated_greedy"]),
        ("Qwen3-4B Micro-A (Gloss+Roll+Bo8)", q4b_res["micro_a"]),
        ("Qwen3-4B Micro-A + CPU Stitch", q4b_res["micro_a_stitched"]),
        ("Qwen3-4B Micro-B (+Surgical Infill)", q4b_res["micro_b_infilled"]),
        ("Qwen3-4B Micro -> Macro (1-call G4)", g4_res["q4b_macro_harmonized"]),
        ("Qwen3-4B Micro->Macro->Micro (RT)", g4_res["q4b_roundtrip"]),
        ("Gemma-4-26B-A4B Isolated Greedy", g4_res["gemma4_isolated_greedy"]),
        ("Gemma-4-26B-A4B Micro Shunt (Bo4)", g4_res["gemma4_micro_shunt"]),
        ("Gemma-4-26B-A4B Full Shunt (+Macro)", g4_res["gemma4_full_shunt"]),
    ]
    if q27_res.get("isolated_greedy"):
        systems.append(("Qwen3.8-27B Isolated Greedy (27B)", q27_res["isolated_greedy"]))

    print("\n" + "=" * 118)
    print("EXPERIMENT 7B: CONTIGUOUS-CHAPTER MICRO <-> MACRO SHUNTING (5 Sparse Languages x 20 Contiguous NT Verses = 100)")
    print("=" * 118)
    print(f"{'System':38s} | {'Verse chrF':>10s} | {'Doc chrF':>8s} | {'TermCons':>8s} | {'TransIso':>8s} | {'Δ Verse':>8s} | {'Δ Doc':>8s}")
    print("-" * 118)

    base_v = base_d = None
    summary: dict[str, Any] = {"gold_reference": gold_ev["macro"], "systems": {}, "stats": {"q4b": q4b_res["stats"], "g4": g4_res["stats"]}}
    for name, preds in systems:
        ev = evaluate_chapter_system(chapters, scorers, preds)
        m = ev["macro"]
        if base_v is None:
            base_v, base_d = m["verse_chrf"], m["doc_chrf"]
        print(
            f"{name:38s} | {m['verse_chrf']:10.2f} | {m['doc_chrf']:8.2f} | {m['term_cons']:8.3f} | "
            f"{m['trans_iso']:8.3f} | {m['verse_chrf'] - base_v:+8.2f} | {m['doc_chrf'] - base_d:+8.2f}"
        )
        summary["systems"][name] = ev
    print("-" * 118)
    gm = gold_ev["macro"]
    print(f"{'HUMAN GOLD CHAPTERS (Reference)':38s} | {100.0:10.2f} | {100.0:8.2f} | {gm['term_cons']:8.3f} | {gm['trans_iso']:8.3f} |      --- |      ---")
    print("=" * 118)

    out_path = OUT_DIR / "exp7b_shunt_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log_experiment({
        "track": "track7b_micro_macro_shunt",
        "name": "contiguous_chapter_micro_macro_shunting_5x20",
        "summary": {k: v["macro"] for k, v in summary["systems"].items()},
    })
    print(f"Saved -> {out_path} & logged to ledger.jsonl")


if __name__ == "__main__":
    main()
