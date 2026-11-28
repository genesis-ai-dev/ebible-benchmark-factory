"""Span-Level Anomaly Localization, Project Glossary Extraction, Multi-Draft Lattice Stitching,
and Macro Passage-Level Drift Detection built on FastIsomorphismScorer v1.1.

Zero pretrained weights. Pure CPU (< 5 ms/verse). Script-agnostic via Unicode L|M|N tokenization.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import sacrebleu

from fast_iso_scorer import FastIsomorphismScorer, _tokenize


# Preserves exact surface words & separating punctuation/whitespace for lossless surgical splicing!
def _split_surface_spans(text: str) -> tuple[list[str], list[str]]:
    """Split text into alternating [sep_0, tok_0, sep_1, tok_1, ..., sep_n].
    Returns (tokens, seps) where len(seps) == len(tokens) + 1 and
    ''.join(seps[i] + tokens[i] for i in range(n)) + seps[n] == text.
    """
    t = unicodedata.normalize("NFKC", text or "")
    tokens: list[str] = []
    seps: list[str] = []
    cur_tok: list[str] = []
    cur_sep: list[str] = []
    in_tok = False
    for ch in t:
        cat = unicodedata.category(ch)[0]
        is_word = cat in ("L", "M", "N")
        if is_word:
            if not in_tok:
                seps.append("".join(cur_sep))
                cur_sep = []
                in_tok = True
            cur_tok.append(ch)
        else:
            if in_tok:
                tokens.append("".join(cur_tok))
                cur_tok = []
                in_tok = False
            cur_sep.append(ch)
    if in_tok:
        tokens.append("".join(cur_tok))
        seps.append("")
    else:
        seps.append("".join(cur_sep))
    return tokens, seps


def _reconstruct(tokens: list[str], seps: list[str]) -> str:
    out = []
    for i, tok in enumerate(tokens):
        out.append(seps[i])
        out.append(tok)
    out.append(seps[-1])
    return "".join(out)


def _chrf_pp(hyp: str, ref: str) -> float:
    if not (hyp or "").strip() or not (ref or "").strip():
        return 0.0
    return float(sacrebleu.sentence_chrf(hyp, [ref], word_order=2).score)


# ---------------------------------------------------------------------------
# 1. Project Glossary Hint Extractor (< 0.5 ms/verse)
# ---------------------------------------------------------------------------
STOP_EN = {
    "the", "and", "of", "to", "in", "that", "he", "for", "it", "with", "as", "his",
    "on", "be", "at", "by", "i", "this", "had", "not", "are", "but", "from", "or",
    "have", "an", "they", "which", "one", "you", "were", "her", "all", "she", "there",
    "would", "their", "we", "him", "been", "has", "when", "who", "will", "no", "if",
    "out", "so", "said", "what", "up", "its", "about", "into", "than", "them", "can",
    "only", "other", "new", "some", "could", "these", "two", "may", "then", "do", "my",
    "your", "is", "was", "a", "me", "us", "our", "also", "did", "shall", "unto", "thee",
    "thou", "thy", "ye",
}


def extract_verse_glossary(
    scorer: FastIsomorphismScorer,
    source: str,
    max_terms: int = 8,
    min_df: int = 3,
    min_prob: float = 0.22,
    passage_locks: dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Extract high-confidence project vocabulary equivalents for content words in `source`."""
    if scorer.ibm1 is None:
        return []
    ibm = scorer.ibm1
    st = list(dict.fromkeys(_tokenize(source)))
    hints: list[dict[str, Any]] = []
    for s in st:
        if len(s) < 3 or s in STOP_EN:
            continue
        if passage_locks and s in passage_locks:
            hints.append({"src": s, "tgts": [(passage_locks[s], 0.99)], "idf": 9.9, "locked": True})
            continue
        if ibm.src_df.get(s, 0) < min_df:
            continue
        tmap = ibm.t_given_s.get(s)
        if not tmap:
            continue
        # Rank target equivalents by IBM1 P(t|s) * mutual confidence P(s|t) to suppress stopword sinks!
        scored = []
        for t, p_ts in tmap.items():
            if t == "<NULL>" or p_ts < min_prob:
                continue
            p_st = ibm.s_given_t.get(t, {}).get(s, 0.0)
            mut = (p_ts * max(0.05, p_st)) ** 0.5
            if mut >= 0.18:
                scored.append((t, p_ts, mut))
        if not scored:
            continue
        scored.sort(key=lambda x: x[2], reverse=True)
        top2 = [(t, round(p, 2)) for t, p, _ in scored[:2]]
        hints.append({
            "src": s,
            "tgts": top2,
            "idf": float(ibm.src_idf.get(s, 3.0)),
            "locked": False,
        })
    hints.sort(key=lambda h: (1 if h["locked"] else 0, h["idf"] * h["tgts"][0][1]), reverse=True)
    return hints[:max_terms]


def format_glossary_hints(hints: list[dict[str, Any]]) -> str:
    if not hints:
        return ""
    parts = []
    for h in hints:
        tag = " [chapter lock]" if h["locked"] else ""
        t_str = " / ".join(t for t, _ in h["tgts"])
        parts.append(f"  - {h['src']} -> {t_str}{tag}")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# 2. Span-Level Anomaly Localization (LOSO ΔFastIso + Seam Surprisal + IBM1 Miss)
# ---------------------------------------------------------------------------
@dataclass
class SpanAnomalyReport:
    base_score: float
    worst_span_idx: tuple[int, int] | None  # (start_tok, end_tok) exclusive
    worst_span_text: str
    worst_span_gain: float  # positive = removing/fixing this span raises consistency!
    masked_template: str
    missing_terms: list[tuple[str, str]]  # [(src_word, expected_tgt_word)]
    foreign_tokens: list[tuple[int, str, float]]  # [(tok_idx, tok, foreign_score)]
    seam_spikes: list[tuple[int, str, float]]


def localize_anomalous_spans(
    scorer: FastIsomorphismScorer,
    source: str,
    candidate: str,
    max_window: int = 2,
) -> SpanAnomalyReport:
    """Pinpoint the exact 1-2 word span hurting internal consistency via batched LOSO + LM seams + IBM1."""
    toks, seps = _split_surface_spans(candidate)
    n = len(toks)
    if n < 3:
        bd0 = scorer.score_batch(source, [candidate])[0]
        return SpanAnomalyReport(bd0.total, None, "", 0.0, candidate, [], [], [])

    # Build Leave-One-Span-Out variants (all 1-token and 2-token windows) -> ONE single fast score_batch call!
    windows: list[tuple[int, int]] = []
    variants: list[str] = [candidate]
    for i in range(n):
        windows.append((i, i + 1))
        variants.append(_reconstruct(toks[:i] + toks[i + 1:], seps[:i] + [seps[i] if i > 0 else ""] + seps[i + 2:]))
    if max_window >= 2 and n >= 5:
        for i in range(n - 1):
            windows.append((i, i + 2))
            variants.append(_reconstruct(toks[:i] + toks[i + 2:], seps[:i] + [seps[i] if i > 0 else ""] + seps[i + 3:]))

    bds = scorer.score_batch(source, variants)
    base_score = bds[0].total
    # Removing words drops info_mass slightly for normal spans, so we combine Δiso_bidi_lex + Δfluency + Δtotal!
    w_toks_cf = [t.casefold() for t in toks]
    # Per-token word-LM seam surprisal
    wlm = scorer.tgt_wlm
    seq = ["<BOS>"] + w_toks_cf + ["<EOS>"]
    tok_seam = np.zeros(n, dtype=np.float64)
    for i in range(1, len(seq)):
        p, w = seq[i - 1], seq[i]
        p1 = (wlm.uni.get(w, 0) + 0.1) / wlm._u_denom
        ft = wlm.f_tot.get(p, 0)
        pf = (ft / (ft + wlm.f_u[p] + 1.0)) * (wlm.f_bi[p].get(w, 0) / ft) + (1.0 - ft / (ft + wlm.f_u[p] + 1.0)) * p1 if ft else p1
        p1b = (wlm.uni.get(p, 0) + 0.1) / wlm._u_denom
        bt = wlm.b_tot.get(w, 0)
        pb = (bt / (bt + wlm.b_u[w] + 1.0)) * (wlm.b_bi[w].get(p, 0) / bt) + (1.0 - bt / (bt + wlm.b_u[w] + 1.0)) * p1b if bt else p1b
        s = -0.5 * (np.log2(max(pf, 1e-12)) + np.log2(max(pb, 1e-12)))
        if i - 1 < n:
            tok_seam[i - 1] += 0.5 * s
        if i - 2 >= 0:
            tok_seam[i - 2] += 0.5 * s
    seam_z = (tok_seam - np.mean(tok_seam)) / (np.std(tok_seam) + 1e-6)

    # Foreign token detection & missing source terms via FastIBM1
    st = list(dict.fromkeys(_tokenize(source)))
    foreign_tokens: list[tuple[int, str, float]] = []
    missing_terms: list[tuple[str, str]] = []
    tok_forgn = np.zeros(n, dtype=np.float64)
    if scorer.ibm1 is not None:
        ibm = scorer.ibm1
        t_set = set(w_toks_cf)
        s_set = set(st)
        for i, tw in enumerate(w_toks_cf):
            if ibm.tgt_df.get(tw, 0) >= 4:
                conf = ibm.best_s_conf.get(tw, 0.0)
                smap = ibm.s_given_t.get(tw, {})
                have = max((smap.get(sw, 0.0) for sw in s_set), default=0.0)
                fg = conf - have
                tok_forgn[i] = fg
                if fg > 0.30:
                    foreign_tokens.append((i, toks[i], float(fg)))
        for h in extract_verse_glossary(scorer, source, max_terms=8):
            exp_t = h["tgts"][0][0]
            if exp_t not in t_set and all(t not in t_set for t, _ in h["tgts"]):
                # Also check 4-char prefix match for morphological variants before declaring missing!
                pref = exp_t[:4] if len(exp_t) >= 4 else exp_t
                if not any(tw.startswith(pref) for tw in t_set):
                    missing_terms.append((h["src"], exp_t))

    # Score every window: positive LOSO gain + foreignness + seam z-spike
    best_win = None
    best_anom = -1e9
    for idx_w, (a, b) in enumerate(windows):
        bd = bds[idx_w + 1]
        # Deleting an anomalous span raises non-length channels (iso + echo + lex + fluency + rep)!
        d_core = (
            (bd.iso_profile - bds[0].iso_profile)
            + (bd.bidi_echo - bds[0].bidi_echo)
            + (bd.lexical_cons - bds[0].lexical_cons)
            + (bd.fluency_floor - bds[0].fluency_floor)
            + 0.5 * (bd.rep_penalty - bds[0].rep_penalty)
        )
        fg_mean = float(np.mean(tok_forgn[a:b]))
        sm_mean = float(np.mean(seam_z[a:b]))
        # Slightly prefer tighter 1-word mask unless 2-word mask beats it clearly
        anom = d_core + 1.5 * fg_mean + 0.35 * max(0.0, sm_mean - 0.8) - (0.12 if (b - a) == 2 else 0.0)
        if anom > best_anom:
            best_anom = anom
            best_win = (a, b)

    assert best_win is not None
    a, b = best_win
    span_txt = _reconstruct(toks[a:b], [""] + seps[a + 1:b] + [""]).strip()
    masked_toks = toks[:a] + ["[___]"] + toks[b:]
    masked_seps = seps[:a + 1] + seps[b:]
    masked_tpl = _reconstruct(masked_toks, masked_seps)

    seam_spikes = [(int(i), toks[int(i)], float(seam_z[int(i)])) for i in np.argsort(seam_z)[::-1][:3] if seam_z[int(i)] > 1.0]
    foreign_tokens.sort(key=lambda x: x[2], reverse=True)
    return SpanAnomalyReport(
        base_score=float(base_score),
        worst_span_idx=best_win,
        worst_span_text=span_txt,
        worst_span_gain=float(best_anom),
        masked_template=masked_tpl,
        missing_terms=missing_terms[:4],
        foreign_tokens=foreign_tokens[:3],
        seam_spikes=seam_spikes,
    )


# ---------------------------------------------------------------------------
# 3. Zero-LLM-Call Multi-Draft Span Stitching ("Clause Mix-and-Match")
# ---------------------------------------------------------------------------
def _pool_mbr(cand: str, pool: list[str]) -> float:
    if not pool:
        return 0.0
    return sum(_chrf_pp(cand, p) for p in pool) / len(pool)


def stitch_draft_lattice(
    scorer: FastIsomorphismScorer,
    source: str,
    candidates: list[str],
    w_iso: float = 0.45,
    max_edits: int = 3,
    min_support: int = 2,
    use_glossary_swaps: bool = False,
) -> tuple[str, dict[str, Any]]:
    """Align K drafts to the top backbone draft and greedily apply strictly-improving span transplants
    using a fast CPU decision objective (calibrated FastIso + MBR consensus over the draft pool).
    """
    valid = [c.strip() for c in candidates if (c or "").strip()]
    if len(valid) < 2:
        return (valid[0] if valid else ""), {"edits": 0}

    # 1. Pick backbone via Soft FastIso + MBR
    bds0 = scorer.score_batch(source, valid)
    iso0 = np.array([b.total for b in bds0], dtype=np.float64)
    mbr0 = np.array([
        sum(_chrf_pp(valid[i], valid[j]) for j in range(len(valid)) if j != i) / max(1, len(valid) - 1)
        for i in range(len(valid))
    ], dtype=np.float64)
    iso_mu, iso_sd = float(np.mean(iso0)), float(np.std(iso0)) + 1e-6
    mbr_mu, mbr_sd = float(np.mean(mbr0)), float(np.std(mbr0)) + 1e-6

    def obj(iso_val: float, mbr_val: float) -> float:
        return w_iso * ((iso_val - iso_mu) / iso_sd) + (1.0 - w_iso) * ((mbr_val - mbr_mu) / mbr_sd)

    scores0 = [obj(float(iso0[i]), float(mbr0[i])) for i in range(len(valid))]
    best_idx = int(np.argmax(scores0))
    cur_text = valid[best_idx]
    cur_obj = scores0[best_idx]
    cur_iso = float(iso0[best_idx])

    # Keep top-half high-consistency donor drafts so we don't splice garbage from worst draws
    donor_order = np.argsort(scores0)[::-1]
    donors = [valid[int(i)] for i in donor_order[:max(4, min(10, len(valid)))] if int(i) != best_idx]

    edits_applied = 0
    for _step in range(max_edits):
        b_toks, b_seps = _split_surface_spans(cur_text)
        b_cf = [t.casefold() for t in b_toks]
        if len(b_toks) < 3:
            break

        # Collect aligned span proposals: (i1, i2, replacement_surface_str) -> support_count
        prop_counts: Counter[tuple[int, int, str]] = Counter()
        for donor in donors:
            d_toks, d_seps = _split_surface_spans(donor)
            d_cf = [t.casefold() for t in d_toks]
            sm = difflib.SequenceMatcher(a=b_cf, b=d_cf, autojunk=False)
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    continue
                # Restrict to local surgical spans (up to 4 tokens) to preserve global structure
                if (i2 - i1) > 4 or (j2 - j1) > 4:
                    continue
                if tag == "replace":
                    rep = _reconstruct(d_toks[j1:j2], [""] + d_seps[j1 + 1:j2] + [""])
                    prop_counts[(i1, i2, rep)] += 1
                elif tag == "insert" and (j2 - j1) <= 2:
                    rep = _reconstruct(d_toks[j1:j2], [""] + d_seps[j1 + 1:j2] + [""])
                    prop_counts[(i1, i1, rep)] += 1
                elif tag == "delete" and (i2 - i1) <= 2:
                    prop_counts[(i1, i2, "")] += 1

        # Build concrete candidate strings for all supported proposals
        cand_texts: list[str] = []
        seen = {cur_text}
        for (i1, i2, rep), cnt in prop_counts.most_common(24):
            if cnt < min_support:
                continue
            if i1 == i2:
                # Insert before i1
                new_t = _reconstruct(b_toks[:i1] + [rep] + b_toks[i1:], b_seps[:i1 + 1] + [" "] + b_seps[i1 + 1:])
            elif rep == "":
                # Delete [i1:i2]
                join_sep = b_seps[i1] if i1 > 0 else ""
                new_t = _reconstruct(b_toks[:i1] + b_toks[i2:], b_seps[:i1] + [join_sep] + b_seps[i2 + 1:])
            else:
                new_t = _reconstruct(b_toks[:i1] + [rep] + b_toks[i2:], b_seps[:i1 + 1] + b_seps[i2:])
            new_t = " ".join(new_t.split()).strip()
            if new_t and new_t not in seen:
                seen.add(new_t)
                cand_texts.append(new_t)

        # Optional: glossary-backed single-token swap for flagged foreign tokens
        if use_glossary_swaps and scorer.ibm1 is not None:
            rep_anom = localize_anomalous_spans(scorer, source, cur_text, max_window=1)
            if rep_anom.foreign_tokens and rep_anom.missing_terms:
                f_idx = rep_anom.foreign_tokens[0][0]
                for _, exp_t in rep_anom.missing_terms[:2]:
                    new_t = _reconstruct(b_toks[:f_idx] + [exp_t] + b_toks[f_idx + 1:], b_seps)
                    new_t = " ".join(new_t.split()).strip()
                    if new_t and new_t not in seen:
                        seen.add(new_t)
                        cand_texts.append(new_t)

        if not cand_texts:
            break

        # Batched evaluation in ONE fast pass (< 3 ms!)
        bds = scorer.score_batch(source, cand_texts)
        best_c_obj = cur_obj
        best_c_txt = None
        best_c_iso = cur_iso
        for ct, bd in zip(cand_texts, bds):
            m_val = _pool_mbr(ct, valid)
            c_obj = obj(bd.total, m_val)
            # Require strict margin (+0.04 z-units) so we never churn on noise!
            if c_obj > best_c_obj + 0.04 and bd.total >= cur_iso - 0.15:
                best_c_obj = c_obj
                best_c_txt = ct
                best_c_iso = bd.total

        if best_c_txt is None:
            break
        cur_text = best_c_txt
        cur_obj = best_c_obj
        cur_iso = best_c_iso
        edits_applied += 1

    return cur_text, {"edits": edits_applied, "final_iso": cur_iso, "base_idx": best_idx}


# ---------------------------------------------------------------------------
# 4. Macro Passage-Level Drift & Transition-Isomorphism Scanner (< 5 ms/chapter)
# ---------------------------------------------------------------------------
def scan_passage_drift(
    scorer: FastIsomorphismScorer,
    sources: list[str],
    targets: list[str],
) -> dict[str, Any]:
    """Macro passage-level consistency audit across a contiguous block of verses (e.g., 15-30 verses):
      1. Intra-passage terminology split detector (repeated source terms mapped to conflicting target terms)
      2. Overlapping 3-verse window FastIso scores (macro discourse outliers)
      3. Adjacent-verse Transition Isomorphism: corr(sim(x_t, x_{t+1}), sim(y_t, y_{t+1}))
    """
    n = len(sources)
    assert n == len(targets)

    # 1. Per-verse & 3-verse sliding-window FastIso
    v_scores = [scorer.score_batch(s, [t])[0] for s, t in zip(sources, targets)]
    v_totals = np.array([b.total for b in v_scores], dtype=np.float64)

    win_scores = []
    for i in range(max(1, n - 2)):
        ws = " ".join(sources[i:i + 3])
        wt = " ".join(targets[i:i + 3])
        win_scores.append(scorer.score_batch(ws, [wt])[0].total)
    win_arr = np.array(win_scores, dtype=np.float64)

    # 2. Adjacent-verse Transition Isomorphism
    Vs = scorer.vec_s.transform(sources)
    Vt = scorer.vec_t.transform(targets)
    adj_s = np.array([float((Vs[i] @ Vs[i + 1].T).toarray()[0, 0]) for i in range(n - 1)], dtype=np.float64)
    adj_t = np.array([float((Vt[i] @ Vt[i + 1].T).toarray()[0, 0]) for i in range(n - 1)], dtype=np.float64)
    if len(adj_s) >= 3 and np.std(adj_s) > 1e-8 and np.std(adj_t) > 1e-8:
        trans_iso = float(np.corrcoef(adj_s, adj_t)[0, 1])
    else:
        trans_iso = 0.0
    seam_gaps = np.abs((adj_s - np.mean(adj_s)) / (np.std(adj_s) + 1e-6) - (adj_t - np.mean(adj_t)) / (np.std(adj_t) + 1e-6))

    # 3. Intra-passage terminology consistency audit (for repeated content English words)
    src_occ: dict[str, list[int]] = defaultdict(list)
    tgt_tok_sets = [set(_tokenize(t)) for t in targets]
    for idx, s in enumerate(sources):
        for w in set(_tokenize(s)):
            if len(w) >= 4 and w not in STOP_EN:
                src_occ[w].append(idx)

    term_splits = []
    consistent_hits = 0
    total_repeated = 0
    if scorer.ibm1 is not None:
        ibm = scorer.ibm1
        for sw, v_idxs in src_occ.items():
            if len(v_idxs) < 2 or ibm.src_df.get(sw, 0) < 3:
                continue
            tmap = ibm.t_given_s.get(sw)
            if not tmap:
                continue
            # Top-5 project target candidates for this source word
            cand_t = [t for t, p in sorted(tmap.items(), key=lambda x: x[1], reverse=True)[:6] if t != "<NULL>" and p >= 0.08]
            if not cand_t:
                continue
            total_repeated += 1
            chosen_per_v = {}
            for vi in v_idxs:
                matched = [t for t in cand_t if t in tgt_tok_sets[vi]]
                if matched:
                    chosen_per_v[vi] = matched[0]
            uniq_forms = Counter(chosen_per_v.values())
            missing_vs = [vi for vi in v_idxs if vi not in chosen_per_v]
            if len(uniq_forms) == 1 and not missing_vs:
                consistent_hits += 1
            elif len(uniq_forms) >= 2 or (len(uniq_forms) == 1 and missing_vs):
                dominant = uniq_forms.most_common(1)[0][0] if uniq_forms else cand_t[0]
                term_splits.append({
                    "src_word": sw,
                    "dominant": dominant,
                    "forms": dict(uniq_forms),
                    "verse_indices": v_idxs,
                    "missing_indices": missing_vs,
                })

    term_cons_rate = consistent_hits / max(1, total_repeated)

    # Identify top 5 most anomalous verses combining verse score + seam gap + missing/split terms
    v_anom = np.zeros(n, dtype=np.float64)
    vz = (v_totals - np.mean(v_totals)) / (np.std(v_totals) + 1e-6)
    v_anom += -vz
    for i in range(n - 1):
        if seam_gaps[i] > 1.3:
            v_anom[i] += 0.35 * seam_gaps[i]
            v_anom[i + 1] += 0.35 * seam_gaps[i]
    for ts in term_splits:
        dom = ts["dominant"]
        for vi in ts["missing_indices"]:
            v_anom[vi] += 0.5
        for vi in ts["verse_indices"]:
            if dom not in tgt_tok_sets[vi]:
                v_anom[vi] += 0.35

    flagged_verses = [int(i) for i in np.argsort(v_anom)[::-1][:6]]
    return {
        "mean_verse_iso": float(np.mean(v_totals)),
        "mean_win3_iso": float(np.mean(win_arr)),
        "transition_iso": float(trans_iso),
        "term_consistency_rate": float(term_cons_rate),
        "n_term_splits": len(term_splits),
        "term_splits": term_splits[:8],
        "flagged_verses": flagged_verses,
        "verse_iso_scores": [float(x) for x in v_totals],
        "worst_seams": [(int(i), int(i + 1), float(seam_gaps[i])) for i in np.argsort(seam_gaps)[::-1][:3]],
    }
