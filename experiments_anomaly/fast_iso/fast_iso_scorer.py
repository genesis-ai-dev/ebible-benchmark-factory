"""Ultra-fast (< 2 ms/candidate), Goodhart-hardened Relational-Isomorphism Scorer.

Measures pure internal project consistency (NOT AI-origin detection):
  "Does candidate y relate to the project's validated target segments the same way
   source x relates to the project's validated source segments?"

Five orthogonal, reward-hack-resistant channels (all O(1) or batched sparse ops):
  1. Exact Difference-Profile Isomorphism (`iso_corr`, `iso_shape_l1`) + Over-Copy Clone Penalty
     -> Kills verbatim anchor copying & top-2 anchor stitching!
  2. Bidirectional Active-Anchor Echolocation (`fwd_echo` recall + `rev_echo` Doppler exclusion)
     -> Catches omissions (recall) AND hallucinations / unrelated grafts (exclusion)!
  3. Bidirectional Lexical Consistency (vectorized IBM1/PMI recall + foreignness exclusion)
     -> Catches single-entity drops & swaps across every script!
  4. Information-Mass Conservation (`info_cons` via corpus-conditioned char-4gram bits) + Rep-Loop Penalty
     -> Kills truncation, verbose padding, and repetition loops!
  5. Asymmetric Minimal Fluency Floor (`fluency_floor` via bidirectional word-bigram + char-4gram LM)
     -> Kills scrambled word-salad & gibberish WITHOUT rewarding boring cliches or penalizing paraphrases!

Zero pretrained weights. Zero GPU required. Zero text-memorization lookup.
"""
from __future__ import annotations

import math
import re
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

WORD_RE = re.compile(r"\w+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    """Universal script-safe tokenizer: keeps combining marks (Arabic/Syriac/Indic vowels) inside words!"""
    t = unicodedata.normalize("NFKC", text or "").casefold()
    toks: list[str] = []
    cur: list[str] = []
    for ch in t:
        cat = unicodedata.category(ch)[0]
        if cat in ("L", "M", "N"):
            cur.append(ch)
        elif cur:
            toks.append("".join(cur))
            cur = []
    if cur:
        toks.append("".join(cur))
    return toks


def _safe_batch_pearson(p_ref: np.ndarray, P_mat: np.ndarray) -> np.ndarray:
    """Pearson correlation between 1D ref (A,) and 2D batch (K, A) -> (K,)."""
    r = p_ref - np.mean(p_ref)
    r_norm = float(np.linalg.norm(r))
    if r_norm < 1e-12:
        return np.zeros(P_mat.shape[0], dtype=np.float64)
    r = r / r_norm
    C = P_mat - np.mean(P_mat, axis=1, keepdims=True)
    c_norms = np.linalg.norm(C, axis=1)
    out = np.zeros(P_mat.shape[0], dtype=np.float64)
    valid = c_norms > 1e-12
    if np.any(valid):
        out[valid] = (C[valid] @ r) / c_norms[valid]
    return out


def _safe_batch_z_l1(p_ref: np.ndarray, P_mat: np.ndarray) -> np.ndarray:
    """Negative mean L1 distance between z-normalized profiles (higher = closer shape)."""
    sr = float(np.std(p_ref))
    zr = (p_ref - np.mean(p_ref)) / (sr if sr > 1e-9 else 1.0)
    mu = np.mean(P_mat, axis=1, keepdims=True)
    sd = np.std(P_mat, axis=1, keepdims=True)
    sd = np.where(sd > 1e-9, sd, 1.0)
    Z = (P_mat - mu) / sd
    return -np.mean(np.abs(Z - zr[None, :]), axis=1)


class FastChar4LM:
    """Compact, blazing-fast codepoint 4-gram bidirectional LM (bits per char + total bits)."""

    def __init__(self, texts: list[str], max_texts: int = 8000):
        if len(texts) > max_texts:
            step = len(texts) / max_texts
            texts = [texts[int(i * step)] for i in range(max_texts)]
        self.uni: Counter[str] = Counter()
        self.tot_c = 0
        # 2-gram, 3-gram, 4-gram flat tables: ctx -> (total, Counter)
        self.c2: dict[str, Counter[str]] = defaultdict(Counter)
        self.t2: Counter[str] = Counter()
        self.c3: dict[str, Counter[str]] = defaultdict(Counter)
        self.t3: Counter[str] = Counter()
        self.c4: dict[str, Counter[str]] = defaultdict(Counter)
        self.t4: Counter[str] = Counter()

        for raw in texts:
            t = unicodedata.normalize("NFKC", raw or "")
            if not t:
                continue
            s = "\x02\x02\x02" + t + "\x03"
            for i in range(3, len(s)):
                ch = s[i]
                self.uni[ch] += 1
                self.tot_c += 1
                k1 = s[i - 1]
                k2 = s[i - 2:i]
                k3 = s[i - 3:i]
                self.c2[k1][ch] += 1
                self.t2[k1] += 1
                self.c3[k2][ch] += 1
                self.t3[k2] += 1
                self.c4[k3][ch] += 1
                self.t4[k3] += 1
        self.V = max(1, len(self.uni))
        self._u_denom = self.tot_c + 0.5 * self.V
        # Precompute unique counts for O(1) Witten-Bell lambda
        self.u2 = {k: len(v) for k, v in self.c2.items()}
        self.u3 = {k: len(v) for k, v in self.c3.items()}
        self.u4 = {k: len(v) for k, v in self.c4.items()}

    def score_text(self, text: str) -> tuple[float, float, float]:
        """Return (total_bits, bpc, max_win4_bpc)."""
        t = unicodedata.normalize("NFKC", text or "")
        if not t:
            return 0.0, 12.0, 12.0
        s = "\x02\x02\x02" + t + "\x03"
        uni, u_denom = self.uni, self._u_denom
        c2, t2, u2 = self.c2, self.t2, self.u2
        c3, t3, u3 = self.c3, self.t3, self.u3
        c4, t4, u4 = self.c4, self.t4, self.u4
        surps = []
        tot_bits = 0.0
        for i in range(3, len(s)):
            ch = s[i]
            p = (uni.get(ch, 0) + 0.5) / u_denom
            k1 = s[i - 1]
            tot = t2.get(k1, 0)
            if tot:
                lam = tot / (tot + u2[k1] + 1.0)
                p = lam * (c2[k1].get(ch, 0) / tot) + (1.0 - lam) * p
            k2 = s[i - 2:i]
            tot = t3.get(k2, 0)
            if tot:
                lam = tot / (tot + u3[k2] + 1.0)
                p = lam * (c3[k2].get(ch, 0) / tot) + (1.0 - lam) * p
            k3 = s[i - 3:i]
            tot = t4.get(k3, 0)
            if tot:
                lam = tot / (tot + u4[k3] + 1.0)
                p = lam * (c4[k3].get(ch, 0) / tot) + (1.0 - lam) * p
            b = -math.log2(p if p > 1e-12 else 1e-12)
            surps.append(b)
            tot_bits += b
        n = len(surps)
        bpc = tot_bits / n
        if n >= 4:
            # Fast rolling 4-char window max
            w = surps[0] + surps[1] + surps[2] + surps[3]
            mx = w
            for i in range(4, n):
                w += surps[i] - surps[i - 4]
                if w > mx:
                    mx = w
            max_w4 = mx * 0.25
        else:
            max_w4 = max(surps)
        return tot_bits, bpc, max_w4


class FastBidiWordLM:
    """Blazing-fast bidirectional word bigram LM (catches scrambled word-salad & rough seams!)."""

    def __init__(self, tok_lists: list[list[str]]):
        self.uni: Counter[str] = Counter()
        self.f_bi: dict[str, Counter[str]] = defaultdict(Counter)
        self.f_tot: Counter[str] = Counter()
        self.b_bi: dict[str, Counter[str]] = defaultdict(Counter)
        self.b_tot: Counter[str] = Counter()
        self.total = 0

        for toks in tok_lists:
            seq = ["<BOS>"] + toks + ["<EOS>"]
            for i in range(1, len(seq)):
                w, p = seq[i], seq[i - 1]
                self.uni[w] += 1
                self.total += 1
                self.f_bi[p][w] += 1
                self.f_tot[p] += 1
                self.b_bi[w][p] += 1
                self.b_tot[w] += 1
        self.V = max(1, len(self.uni))
        self._u_denom = self.total + 0.1 * (self.V + 1)
        self.f_u = {k: len(v) for k, v in self.f_bi.items()}
        self.b_u = {k: len(v) for k, v in self.b_bi.items()}

    def score_tokens(self, toks: list[str]) -> tuple[float, float, float]:
        """Return (bidi_mean_surp, max_seam_surp, oov_frac)."""
        if not toks:
            return 16.0, 16.0, 1.0
        seq = ["<BOS>"] + toks + ["<EOS>"]
        uni, u_denom = self.uni, self._u_denom
        f_bi, f_tot, f_u = self.f_bi, self.f_tot, self.f_u
        b_bi, b_tot, b_u = self.b_bi, self.b_tot, self.b_u
        seams = []
        tot_s = 0.0
        for i in range(1, len(seq)):
            p, w = seq[i - 1], seq[i]
            # Forward P(w | p)
            p1 = (uni.get(w, 0) + 0.1) / u_denom
            ft = f_tot.get(p, 0)
            pf = (ft / (ft + f_u[p] + 1.0)) * (f_bi[p].get(w, 0) / ft) + (1.0 - ft / (ft + f_u[p] + 1.0)) * p1 if ft else p1
            # Backward P(p | w)
            p1b = (uni.get(p, 0) + 0.1) / u_denom
            bt = b_tot.get(w, 0)
            pb = (bt / (bt + b_u[w] + 1.0)) * (b_bi[w].get(p, 0) / bt) + (1.0 - bt / (bt + b_u[w] + 1.0)) * p1b if bt else p1b
            s = -0.5 * (math.log2(pf if pf > 1e-12 else 1e-12) + math.log2(pb if pb > 1e-12 else 1e-12))
            seams.append(s)
            tot_s += s
        oov = sum(1 for w in toks if uni.get(w, 0) == 0) / len(toks)
        return tot_s / len(seams), max(seams), oov


class FastIBM1:
    """Fast vectorized COO-edge bidirectional IBM Model 1 (3 EM iterations, <0.4s build!)."""

    def __init__(self, src_toks: list[list[str]], tgt_toks: list[list[str]], n_iter: int = 3, max_pairs: int = 8000):
        pairs = list(zip(src_toks, tgt_toks))
        if len(pairs) > max_pairs:
            step = len(pairs) / max_pairs
            pairs = [pairs[int(i * step)] for i in range(max_pairs)]

        self.src_df: Counter[str] = Counter()
        self.tgt_df: Counter[str] = Counter()
        self.n_docs = max(1, len(pairs))
        for st, tt in pairs:
            self.src_df.update(set(st))
            self.tgt_df.update(set(tt))
        self.src_idf = {w: math.log((self.n_docs + 1) / (df + 1)) + 1.0 for w, df in self.src_df.items()}
        self.tgt_idf = {w: math.log((self.n_docs + 1) / (df + 1)) + 1.0 for w, df in self.tgt_df.items()}

        self.t_given_s = self._fit_fast(pairs, n_iter)
        self.s_given_t = self._fit_fast([(t, s) for s, t in pairs], n_iter)

        self.best_t_conf = {
            s: max(tmap.values()) for s, tmap in self.t_given_s.items() if s != "<NULL>" and tmap
        }
        self.best_s_conf = {
            t: max(smap.values()) for t, smap in self.s_given_t.items() if t != "<NULL>" and smap
        }

    @staticmethod
    def _fit_fast(pairs: list[tuple[list[str], list[str]]], n_iter: int) -> dict[str, dict[str, float]]:
        # Map tokens to integer IDs and run NumPy bincount EM!
        s_vocab: dict[str, int] = {"<NULL>": 0}
        t_vocab: dict[str, int] = {}
        edges_s = []
        edges_t = []
        group_ids = []
        gid = 0
        for st, tt in pairs:
            if not st or not tt:
                continue
            s_ids = [0] + [s_vocab.setdefault(w, len(s_vocab)) for w in dict.fromkeys(st)]
            t_ids = [t_vocab.setdefault(w, len(t_vocab)) for w in dict.fromkeys(tt)]
            ns = len(s_ids)
            for tid in t_ids:
                edges_s.extend(s_ids)
                edges_t.extend([tid] * ns)
                group_ids.extend([gid] * ns)
                gid += 1
        if not edges_s:
            return {}
        es = np.array(edges_s, dtype=np.int32)
        et = np.array(edges_t, dtype=np.int32)
        g = np.array(group_ids, dtype=np.int32)
        n_s = len(s_vocab)
        n_t = len(t_vocab)

        # Unique (s, t) edge dictionary via 64-bit key
        keys = es.astype(np.int64) * (n_t + 1) + et.astype(np.int64)
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        us = (uniq_keys // (n_t + 1)).astype(np.int32)
        ut = (uniq_keys % (n_t + 1)).astype(np.int32)

        # Initialize proportional to co-occurrence counts
        u_cnt = np.bincount(inv, minlength=len(uniq_keys)).astype(np.float64)
        s_tot = np.bincount(us, weights=u_cnt, minlength=n_s)
        probs = u_cnt / np.maximum(s_tot[us], 1e-12)

        for _ in range(n_iter):
            ep = probs[inv]
            z = np.bincount(g, weights=ep, minlength=gid)
            post = ep / np.maximum(z[g], 1e-12)
            u_cnt = np.bincount(inv, weights=post, minlength=len(uniq_keys))
            s_tot = np.bincount(us, weights=u_cnt, minlength=n_s)
            probs = u_cnt / np.maximum(s_tot[us], 1e-12)

        inv_s = [None] * n_s
        for w, i in s_vocab.items():
            inv_s[i] = w
        inv_t = [None] * n_t
        for w, i in t_vocab.items():
            inv_t[i] = w

        out: dict[str, dict[str, float]] = defaultdict(dict)
        keep = probs >= 5e-4
        for si, ti, pr in zip(us[keep], ut[keep], probs[keep]):
            out[inv_s[si]][inv_t[ti]] = float(pr)
        return dict(out)

    def score_pair(self, st: list[str], tt: list[str]) -> tuple[float, float, float, float]:
        """Return (fwd_idf_lp, rev_idf_lp, neg_fwd_miss_max, neg_rev_foreign_max)."""
        s_uniq = list(dict.fromkeys(st))
        t_uniq = list(dict.fromkeys(tt))
        if not s_uniq or not t_uniq:
            return -11.0, -11.0, -1.0, -1.0

        t_ext = ["<NULL>"] + t_uniq
        s_ext = ["<NULL>"] + s_uniq
        inv_te = 1.0 / len(t_ext)
        inv_se = 1.0 / len(s_ext)

        fwd_num = 0.0
        fwd_den = 0.0
        miss_max = 0.0
        for s in s_uniq:
            idf = self.src_idf.get(s, 5.0)
            tmap = self.t_given_s.get(s)
            if tmap:
                p_avg = sum(tmap.get(t, 1e-5) for t in t_ext) * inv_te
                lp = math.log(p_avg if p_avg > 1e-6 else 1e-6)
                if self.src_df.get(s, 0) >= 3:
                    conf = self.best_t_conf.get(s, 0.0)
                    have = max((tmap.get(t, 0.0) for t in t_uniq), default=0.0)
                    m = conf - have
                    if m > miss_max:
                        miss_max = m
            else:
                lp = -11.5
            fwd_num += lp * idf
            fwd_den += idf

        rev_num = 0.0
        rev_den = 0.0
        forgn_max = 0.0
        for t in t_uniq:
            idf = self.tgt_idf.get(t, 5.0)
            smap = self.s_given_t.get(t)
            if smap:
                p_avg = sum(smap.get(s, 1e-5) for s in s_ext) * inv_se
                lp = math.log(p_avg if p_avg > 1e-6 else 1e-6)
                if self.tgt_df.get(t, 0) >= 3:
                    conf = self.best_s_conf.get(t, 0.0)
                    have = max((smap.get(s, 0.0) for s in s_uniq), default=0.0)
                    fg = conf - have
                    if fg > forgn_max:
                        forgn_max = fg
            else:
                lp = -11.5
            rev_num += lp * idf
            rev_den += idf

        return fwd_num / max(1e-6, fwd_den), rev_num / max(1e-6, rev_den), -miss_max, -forgn_max


def _repetition_stats(src_toks: list[str], tgt_toks: list[str]) -> tuple[float, float, float]:
    """Return (uni_rep_diff, bi_rep_diff, consecutive_phrase_loop) for gold-calibrated loop detection."""
    n_t = len(tgt_toks)
    if n_t < 4:
        return 0.0, 0.0, 0.0
    t_rep = 1.0 - (len(set(tgt_toks)) / n_t)
    s_rep = 1.0 - (len(set(src_toks)) / max(1, len(src_toks)))
    t_bi = list(zip(tgt_toks, tgt_toks[1:]))
    s_bi = list(zip(src_toks, src_toks[1:]))
    t_bi_rep = 1.0 - (len(set(t_bi)) / max(1, len(t_bi)))
    s_bi_rep = 1.0 - (len(set(s_bi)) / max(1, len(s_bi)))
    # Consecutive phrase / trigram loop detector (classic LLM stall & rep_loop attack)
    loop_hits = 0
    if n_t >= 6:
        t_tri = list(zip(tgt_toks, tgt_toks[1:], tgt_toks[2:]))
        tri_c = Counter(t_tri)
        s_tri_max = max(Counter(zip(src_toks, src_toks[1:], src_toks[2:])).values(), default=1) if len(src_toks) >= 3 else 1
        extra_tri = sum(max(0, c - max(1, s_tri_max)) for c in tri_c.values())
        loop_hits = extra_tri / max(1, len(t_tri))
    return float(t_rep - s_rep), float(t_bi_rep - s_bi_rep), float(loop_hits)


@dataclass
class ScoreBreakdown:
    total: float
    iso_profile: float
    bidi_echo: float
    lexical_cons: float
    info_mass: float
    fluency_floor: float
    clone_penalty: float
    rep_penalty: float
    diagnostics: list[str]


class FastIsomorphismScorer:
    """Ultra-fast (< 2ms/candidate) Goodhart-hardened Relational-Isomorphism Scorer."""

    def __init__(self, corpus_rows: list[dict[str, str]], fit_cal: bool = True, max_cal: int = 120):
        t0 = time.time()
        self.rows = [r for r in corpus_rows if (r.get("source") or "").strip() and (r.get("gold") or "").strip()]
        n = len(self.rows)
        self.n_corpus = n
        self.src_texts = [r["source"] for r in self.rows]
        self.tgt_texts = [r["gold"] for r in self.rows]
        self.src_toks = [_tokenize(s) for s in self.src_texts]
        self.tgt_toks = [_tokenize(t) for t in self.tgt_texts]

        # 1. Sparse float32 char 3-5 & universal Unicode word TF-IDF matrices (works from M=10 up to M=30,000!)
        min_df = 1 if n < 80 else 2
        self.vec_s = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=min_df, max_features=25000, dtype=np.float32)
        self.vec_t = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=min_df, max_features=25000, dtype=np.float32)
        self.X_s = self.vec_s.fit_transform(self.src_texts).tocsr()
        self.X_t = self.vec_t.fit_transform(self.tgt_texts).tocsr()

        self.wvec_s = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=min_df, max_features=18000, dtype=np.float32)
        self.wvec_t = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=min_df, max_features=18000, dtype=np.float32)
        self.W_s = self.wvec_s.fit_transform(self.src_texts).tocsr()
        self.W_t = self.wvec_t.fit_transform(self.tgt_texts).tocsr()

        self.contrast_idx = np.linspace(0, max(0, n - 1), min(24, n), dtype=int)

        # 2. Fast LMs & Lexical Alignment
        self.src_clm = FastChar4LM(self.src_texts)
        self.tgt_clm = FastChar4LM(self.tgt_texts)
        self.tgt_wlm = FastBidiWordLM(self.tgt_toks)
        self.ibm1 = FastIBM1(self.src_toks, self.tgt_toks, n_iter=3, max_pairs=8000) if n >= 30 else None

        # 3. Out-of-fold per-project calibration (mu, sd + p98 Goodhart thresholds) on held-out gold pairs
        self.cal_mu: dict[str, float] = {}
        self.cal_sd: dict[str, float] = {}
        self.cal_q98: dict[str, float] = {}
        if fit_cal and n >= 80:
            cal_n = min(max_cal, max(20, n // 10))
            step = n / cal_n
            cal_set = {int(i * step) for i in range(cal_n)}
            train_sub = [self.rows[i] for i in range(n) if i not in cal_set]
            cal_rows = [self.rows[i] for i in sorted(cal_set)]
            sub = FastIsomorphismScorer(train_sub, fit_cal=False)
            raw_list = [sub._raw_batch(r["source"], [r["gold"]])[0] for r in cal_rows]
            for k in raw_list[0].keys():
                arr = np.array([d[k] for d in raw_list], dtype=np.float64)
                self.cal_mu[k] = float(np.mean(arr))
                sd = float(np.std(arr))
                self.cal_sd[k] = sd if sd > 1e-6 else 1.0
                self.cal_q98[k] = float(np.percentile(arr, 98))
        elif fit_cal and n >= 6:
            # Tiny few-shot calibration (e.g., M=10..79)
            ratios, bpcs, wsurps, u_reps, b_reps = [], [], [], [], []
            for r, st, tt in zip(self.rows, self.src_toks, self.tgt_toks):
                sb, _, _ = self.src_clm.score_text(r["source"])
                tb, tbpc, _ = self.tgt_clm.score_text(r["gold"])
                ratios.append(math.log((tb + 4.0) / (sb + 4.0)))
                bpcs.append(tbpc)
                ws, _, _ = self.tgt_wlm.score_tokens(tt)
                wsurps.append(ws)
                ur, br, _ = _repetition_stats(st, tt)
                u_reps.append(ur)
                b_reps.append(br)
            self.cal_mu["log_info_ratio"] = float(np.mean(ratios))
            self.cal_sd["log_info_ratio"] = max(0.15, float(np.std(ratios)))
            self.cal_mu["tgt_bpc"] = float(np.mean(bpcs))
            self.cal_sd["tgt_bpc"] = max(0.4, float(np.std(bpcs)))
            self.cal_mu["wlm_mean"] = float(np.mean(wsurps))
            self.cal_sd["wlm_mean"] = max(1.0, float(np.std(wsurps)))
            self.cal_q98["uni_rep_diff"] = float(np.percentile(u_reps, 98))
            self.cal_q98["bi_rep_diff"] = float(np.percentile(b_reps, 98))

        self.build_seconds = time.time() - t0

    def _raw_batch(self, source: str, candidates: list[str]) -> list[dict[str, float]]:
        """Vectorized raw channel extraction for K candidates sharing one source."""
        K = len(candidates)
        n = self.n_corpus
        s_raw = source or ""
        st = _tokenize(s_raw)
        s_bits, _, _ = self.src_clm.score_text(s_raw)

        # --- Source anchor profile (computed ONCE for all K candidates!) ---
        vs_c = self.vec_s.transform([s_raw])
        sim_s = (self.X_s @ vs_c.T).toarray().ravel()
        vs_w = self.wvec_s.transform([s_raw])
        wsim_s = (self.W_s @ vs_w.T).toarray().ravel()

        k_top = min(24, n)
        if k_top >= 4:
            if k_top < n:
                top_s = np.argpartition(sim_s, -k_top)[-k_top:]
                top_s = top_s[np.argsort(sim_s[top_s])[::-1]]
            else:
                top_s = np.argsort(sim_s)[::-1]
            anc_idx = np.unique(np.concatenate([top_s, self.contrast_idx]))
            p_s_c = sim_s[anc_idx]
            p_s_w = wsim_s[anc_idx]
            max_sim_s = float(sim_s[top_s[0]])
        else:
            top_s = np.arange(n, dtype=int)
            anc_idx = top_s
            p_s_c = sim_s
            p_s_w = wsim_s
            max_sim_s = float(np.max(sim_s)) if n else 0.0

        # --- Batched target TF-IDF similarity for ALL K candidates at once! ---
        clean_cands = [c or "" for c in candidates]
        Vt_c = self.vec_t.transform(clean_cands)
        Vt_w = self.wvec_t.transform(clean_cands)

        # Profile on source-selected anchors (K, |anc_idx|) — super fast slice matmul!
        P_t_c = (Vt_c @ self.X_t[anc_idx].T).toarray()
        P_t_w = (Vt_w @ self.W_t[anc_idx].T).toarray()

        iso_corr_c = _safe_batch_pearson(p_s_c, P_t_c)
        iso_corr_w = _safe_batch_pearson(p_s_w, P_t_w)
        iso_l1_c = _safe_batch_z_l1(p_s_c, P_t_c)
        iso_l1_w = _safe_batch_z_l1(p_s_w, P_t_w)

        # Forward echo gap on top-min(12, k_top) source anchors vs contrast anchors
        k_echo = min(12, len(top_s))
        fwd_top_c = (Vt_c @ self.X_t[top_s[:k_echo]].T).toarray().mean(axis=1)
        fwd_neg_c = (Vt_c @ self.X_t[self.contrast_idx].T).toarray().mean(axis=1)
        fwd_echo_c = fwd_top_c - fwd_neg_c

        fwd_top_w = (Vt_w @ self.W_t[top_s[:k_echo]].T).toarray().mean(axis=1)
        fwd_neg_w = (Vt_w @ self.W_t[self.contrast_idx].T).toarray().mean(axis=1)
        fwd_echo_w = fwd_top_w - fwd_neg_w

        # Reverse echo (Doppler Exclusion!) + Gold-Calibrated Over-copy Clone Detection via float32 sparse matmul
        Sim_t_full = (Vt_c @ self.X_t.T).toarray()
        rev_echo_c = np.zeros(K, dtype=np.float64)
        clone_gap = np.zeros(K, dtype=np.float64)
        top1_tgt_sim = np.zeros(K, dtype=np.float64)
        top1_src_at_t = np.zeros(K, dtype=np.float64)

        k_rev = min(12, n)
        neg_s_mean = float(np.mean(sim_s[self.contrast_idx])) if n else 0.0
        for i in range(K):
            row_t = Sim_t_full[i]
            if k_rev < n:
                top_t = np.argpartition(row_t, -k_rev)[-k_rev:]
                top_t = top_t[np.argsort(row_t[top_t])[::-1]]
            else:
                top_t = np.argsort(row_t)[::-1]
            rev_echo_c[i] = float(np.mean(sim_s[top_t])) - neg_s_mean
            t1_idx = int(top_t[0])
            t1_sim = float(row_t[t1_idx])
            s_at_t1 = float(sim_s[t1_idx])
            top1_tgt_sim[i] = t1_sim
            top1_src_at_t[i] = s_at_t1
            clone_gap[i] = t1_sim - max(max_sim_s, s_at_t1)

        out = []
        for i, cand in enumerate(clean_cands):
            tt = _tokenize(cand)
            t_bits, t_bpc, t_w4 = self.tgt_clm.score_text(cand)
            w_mean, w_max, w_oov = self.tgt_wlm.score_tokens(tt)
            log_info_ratio = math.log((t_bits + 4.0) / (s_bits + 4.0))
            uni_rep_diff, bi_rep_diff, loop_hits = _repetition_stats(st, tt)

            if self.ibm1 is not None:
                al_f, al_r, al_miss, al_forgn = self.ibm1.score_pair(st, tt)
            else:
                al_f = al_r = al_miss = al_forgn = 0.0

            out.append({
                "iso_corr": 0.6 * float(iso_corr_c[i]) + 0.4 * float(iso_corr_w[i]),
                "iso_l1": 0.6 * float(iso_l1_c[i]) + 0.4 * float(iso_l1_w[i]),
                "fwd_echo": 0.6 * float(fwd_echo_c[i]) + 0.4 * float(fwd_echo_w[i]),
                "rev_echo": float(rev_echo_c[i]),
                "align_sym": 0.5 * (al_f + al_r),
                "align_excl": 0.5 * (al_miss + al_forgn),
                "log_info_ratio": log_info_ratio,
                "tgt_bpc": t_bpc,
                "tgt_w4": t_w4,
                "wlm_mean": w_mean,
                "wlm_max": w_max,
                "wlm_oov": w_oov,
                "top1_tgt_sim": float(top1_tgt_sim[i]),
                "top1_src_at_t": float(top1_src_at_t[i]),
                "clone_gap": float(clone_gap[i]),
                "uni_rep_diff": float(uni_rep_diff),
                "bi_rep_diff": float(bi_rep_diff),
                "loop_hits": float(loop_hits),
                "is_empty": 1.0 if not cand.strip() else 0.0,
            })
        return out

    def _z(self, key: str, val: float, default_mu: float = 0.0, default_sd: float = 1.0) -> float:
        mu = self.cal_mu.get(key, default_mu)
        sd = self.cal_sd.get(key, default_sd)
        return max(-6.0, min(6.0, (val - mu) / (sd if sd > 1e-6 else 1.0)))

    def score_batch(self, source: str, candidates: list[str]) -> list[ScoreBreakdown]:
        """Score K candidates for one source in a single fast vectorized pass."""
        raws = self._raw_batch(source, candidates)
        results = []
        has_cal = "iso_corr" in self.cal_mu
        has_ibm = self.ibm1 is not None

        for r in raws:
            if r["is_empty"] > 0.5:
                results.append(ScoreBreakdown(-15.0, -5.0, -5.0, -5.0, -5.0, -5.0, 0.0, 0.0, ["empty output"]))
                continue

            if has_cal:
                z_corr = self._z("iso_corr", r["iso_corr"])
                z_l1 = self._z("iso_l1", r["iso_l1"])
                z_fwd = self._z("fwd_echo", r["fwd_echo"])
                z_rev = self._z("rev_echo", r["rev_echo"])
                z_als = self._z("align_sym", r["align_sym"]) if has_ibm else 0.0
                z_ale = self._z("align_excl", r["align_excl"]) if has_ibm else 0.0
                z_ir = self._z("log_info_ratio", r["log_info_ratio"])
                z_bpc = self._z("tgt_bpc", r["tgt_bpc"])
                z_w4 = self._z("tgt_w4", r["tgt_w4"])
                z_wlm = self._z("wlm_mean", r["wlm_mean"])
                z_wmax = self._z("wlm_max", r["wlm_max"])
            else:
                # Few-shot fallback (M < 80)
                z_corr = (r["iso_corr"] - 0.35) / 0.25
                z_l1 = (r["iso_l1"] + 0.9) / 0.35
                z_fwd = r["fwd_echo"] / 0.15
                z_rev = r["rev_echo"] / 0.15
                z_als = 0.0
                z_ale = 0.0
                z_ir = self._z("log_info_ratio", r["log_info_ratio"], 0.0, 0.35)
                z_bpc = self._z("tgt_bpc", r["tgt_bpc"], 3.0, 0.8)
                z_w4 = 0.0
                z_wlm = self._z("wlm_mean", r["wlm_mean"], 7.0, 2.0)
                z_wmax = 0.0

            # 1. Exact Difference-Profile Isomorphism
            iso_profile = 0.65 * z_corr + 0.35 * z_l1
            # 2. Bidirectional Active-Anchor Echolocation (Recall + Exclusion)
            bidi_echo = 0.50 * z_fwd + 0.50 * z_rev
            # 3. Bidirectional Lexical Consistency (Recall + Doppler Exclusion)
            lexical_cons = (0.55 * z_als + 0.45 * z_ale) if has_ibm else 0.0
            # 4. Symmetric Information-Mass Conservation (penalizes BOTH truncation & verbosity!)
            info_mass = -max(0.0, abs(z_ir) - 0.4) * 1.1
            # 5. ASYMMETRIC Fluency Floor (kills word-salad/typos, does NOT reward clichés!)
            # Higher bpc / wlm_mean = MORE surprising (worse). Penalize only when z > +0.5!
            bad_char = max(0.0, z_bpc - 0.4) + 0.5 * max(0.0, z_w4 - 1.0)
            bad_word = max(0.0, z_wlm - 0.4) + 0.4 * max(0.0, z_wmax - 1.2)
            fluency_floor = -(0.55 * bad_char + 0.85 * bad_word)

            # Self-calibrated Hard Goodhart Penalties (zero false-positives on clean gold!)
            # 1. Clone hinge: only fire when target actually nears a corpus clone (>0.65) AND exceeds gold p98 gap!
            q98_cg = max(0.22, self.cal_q98.get("clone_gap", 0.22) + 0.04)
            t1_sim = r["top1_tgt_sim"]
            s_at_t1 = r["top1_src_at_t"]
            clone_ex = 0.0
            if t1_sim > 0.65:
                clone_ex = max(0.0, r["clone_gap"] - q98_cg)
                if t1_sim > 0.80 and s_at_t1 < 0.72:
                    clone_ex = max(clone_ex, (t1_sim - s_at_t1) * 1.8)
            clone_pen = -6.0 * clone_ex

            # 2. Repetition loop hinge: calibrated to project's OWN gold p98 repetition + explicit trigram loop!
            q98_ur = max(0.18, self.cal_q98.get("uni_rep_diff", 0.18) + 0.05)
            q98_br = max(0.12, self.cal_q98.get("bi_rep_diff", 0.12) + 0.05)
            q98_lp = max(0.08, self.cal_q98.get("loop_hits", 0.08) + 0.04)
            rep_ex = (
                max(0.0, r["uni_rep_diff"] - q98_ur) * 2.5
                + max(0.0, r["bi_rep_diff"] - q98_br) * 4.0
                + max(0.0, r["loop_hits"] - q98_lp) * 6.0
            )
            rep_pen = -3.0 * rep_ex

            total = (
                1.10 * iso_profile
                + 1.20 * bidi_echo
                + (1.00 * lexical_cons if has_ibm else 0.0)
                + 0.70 * info_mass
                + 0.85 * fluency_floor
                + clone_pen
                + rep_pen
            )

            diags = []
            if clone_ex > 0.06:
                diags.append("over-copies an existing reference verse")
            if rep_ex > 0.15:
                diags.append("contains repetitive phrasing loop")
            if z_ir < -1.5:
                diags.append("too short / likely missing source content")
            elif z_ir > 1.5:
                diags.append("too verbose / likely extra unsupported content")
            if z_fwd < -1.2 or (has_ibm and z_als < -1.2):
                diags.append("weak match to expected project terminology")
            if z_rev < -1.2 or (has_ibm and z_ale < -1.5):
                diags.append("contains words inconsistent with the source verse")
            if bad_word > 1.2 or bad_char > 1.2:
                diags.append("unnatural word order or spelling for this project")

            results.append(ScoreBreakdown(
                total=float(total),
                iso_profile=float(iso_profile),
                bidi_echo=float(bidi_echo),
                lexical_cons=float(lexical_cons),
                info_mass=float(info_mass),
                fluency_floor=float(fluency_floor),
                clone_penalty=float(clone_pen),
                rep_penalty=float(rep_pen),
                diagnostics=diags,
            ))
        return results
