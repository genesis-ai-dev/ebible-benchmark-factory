"""FastIsomorphismScorer v1.2 — Sub-Millisecond (< 1 ms/cand), Goodhart-Hardened,
Subword/Morphology-Aware, Order-Sensitive, Source-Difficulty-Residualized Consistency Scorer.

Key upgrades over v1.1:
  1. Decoupled Index Cap (`index_cap=1000`) + Full-Corpus Subword-Aware Aligner (`FastSubwordIBM1`):
     - Keeps TF-IDF echo & LMs at the M=1000 sweet spot (< 1 ms/cand on CPU!)
     - Trains bidirectional lexical alignment on up to 12,000 full-corpus pairs using:
       (a) exact Unicode L|M|N words,
       (b) diacritic-stripped consonantal skeletons (for Arabic/Syriac/Indic scripts!), and
       (c) 4-char morphological prefix stems (for agglutinative languages!)
     - Sharpens single-entity swap detection (`entity_swap` defense) without slowing down scoring!
  2. Half-Split Directional Order Consistency (`half_order`):
     - Tests whether first/second halves of candidate align to first/second halves of source
       matching the project's calibrated clause-order prior (handles both SVO and SOV!).
  3. Source-Difficulty Residualization (`bd.residual = bd.total - E[total | source]`):
     - Fits a 5-feature Ridge baseline on held-out calibration verses so cross-verse ranking
       (selective model routing & human-review triage) is independent of verse difficulty!
  4. Source-Conditioned Rarity (`bd.source_max_idf`) + Safe Doppler-Only Anomaly Flags:
     - Prevents surgical span repair from ever masking rare *correct* nouns!

Zero pretrained weights. Pure CPU. Zero text-memorization lookup.
"""
from __future__ import annotations

import math
import time
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from fast_iso_scorer import (
    FastBidiWordLM,
    FastChar4LM,
    _repetition_stats,
    _safe_batch_pearson,
    _safe_batch_z_l1,
    _tokenize,
)


def _strip_marks(word: str) -> str:
    """Strip combining diacritics (Mn/Mc) to expose consonantal root/skeleton in Abjad/Abugida scripts."""
    decomposed = unicodedata.normalize("NFD", word)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch)[0] != "M")
    return unicodedata.normalize("NFC", stripped)


def _morph_views(toks: list[str]) -> tuple[list[str], list[str]]:
    """Return (surface_tokens, augmented_stem_tokens) for morphology & diacritic-invariant alignment."""
    aug: list[str] = []
    for w in toks:
        aug.append(w)
        sk = _strip_marks(w)
        if sk and sk != w and len(sk) >= 2:
            aug.append("k:" + sk)
        base = sk if len(sk) >= 4 else w
        if len(base) >= 5:
            aug.append("p:" + base[:4])
            aug.append("s:" + base[-4:])
    return toks, aug


class FastSubwordIBM1:
    """Full-corpus vectorized bidirectional IBM Model 1 over BOTH exact words AND subword/consonantal stems."""

    def __init__(
        self,
        src_toks: list[list[str]],
        tgt_toks: list[list[str]],
        n_iter: int = 3,
        max_pairs: int = 12000,
    ):
        pairs = list(zip(src_toks, tgt_toks))
        if len(pairs) > max_pairs:
            step = len(pairs) / float(max_pairs)
            pairs = [pairs[int(i * step)] for i in range(max_pairs)]

        self.n_docs = max(1, len(pairs))
        # Word-level DF/IDF
        self.src_df: Counter[str] = Counter()
        self.tgt_df: Counter[str] = Counter()
        # Augmented stem-level views for morphology/diacritic-resilient entity matching!
        src_aug_pairs: list[list[str]] = []
        tgt_aug_pairs: list[list[str]] = []
        self.src_aug_df: Counter[str] = Counter()
        self.tgt_aug_df: Counter[str] = Counter()

        for st, tt in pairs:
            self.src_df.update(set(st))
            self.tgt_df.update(set(tt))
            _, sa = _morph_views(st)
            _, ta = _morph_views(tt)
            src_aug_pairs.append(sa)
            tgt_aug_pairs.append(ta)
            self.src_aug_df.update(set(sa))
            self.tgt_aug_df.update(set(ta))

        self.src_idf = {w: math.log((self.n_docs + 1) / (df + 1)) + 1.0 for w, df in self.src_df.items()}
        self.tgt_idf = {w: math.log((self.n_docs + 1) / (df + 1)) + 1.0 for w, df in self.tgt_df.items()}

        # Fit exact word-level bidirectional IBM1 (clean & sharp for exact words)
        self.t_given_s = self._fit_fast(pairs, n_iter)
        self.s_given_t = self._fit_fast([(t, s) for s, t in pairs], n_iter)
        self.best_t_conf = {s: max(m.values()) for s, m in self.t_given_s.items() if s != "<NULL>" and m}
        self.best_s_conf = {t: max(m.values()) for t, m in self.s_given_t.items() if t != "<NULL>" and m}

        # Fit stem/skeleton-level bidirectional PMI+IBM1 for inflected entities & rare content words!
        # Keep only stems with df >= 2 to prevent memory bloat while giving huge morphological recall
        filt_pairs = [
            ([w for w in sa if self.src_aug_df[w] >= 2], [w for w in ta if self.tgt_aug_df[w] >= 2])
            for sa, ta in zip(src_aug_pairs, tgt_aug_pairs)
        ]
        self.st_given_s = self._fit_fast(filt_pairs, n_iter=2)
        self.ss_given_t = self._fit_fast([(t, s) for s, t in filt_pairs], n_iter=2)
        self.best_st_conf = {s: max(m.values()) for s, m in self.st_given_s.items() if s != "<NULL>" and m}
        self.best_ss_conf = {t: max(m.values()) for t, m in self.ss_given_t.items() if t != "<NULL>" and m}

    @staticmethod
    def _fit_fast(pairs: list[tuple[list[str], list[str]]], n_iter: int) -> dict[str, dict[str, float]]:
        s_vocab: dict[str, int] = {"<NULL>": 0}
        t_vocab: dict[str, int] = {}
        edges_s: list[int] = []
        edges_t: list[int] = []
        group_ids: list[int] = []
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

        keys = es.astype(np.int64) * (n_t + 1) + et.astype(np.int64)
        uniq_keys, inv = np.unique(keys, return_inverse=True)
        us = (uniq_keys // (n_t + 1)).astype(np.int32)
        ut = (uniq_keys % (n_t + 1)).astype(np.int32)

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

        inv_s = [""] * n_s
        for w, i in s_vocab.items():
            inv_s[i] = w
        inv_t = [""] * n_t
        for w, i in t_vocab.items():
            inv_t[i] = w

        out: dict[str, dict[str, float]] = defaultdict(dict)
        keep = probs >= 8e-4
        for si, ti, pr in zip(us[keep], ut[keep], probs[keep]):
            out[inv_s[si]][inv_t[ti]] = float(pr)
        return dict(out)

    def score_pair(self, st: list[str], tt: list[str]) -> tuple[float, float, float, float, float, float]:
        """Return (fwd_lp, rev_lp, neg_miss_max, neg_forgn_max, neg_entity_miss, neg_entity_forgn)."""
        s_uniq = list(dict.fromkeys(st))
        t_uniq = list(dict.fromkeys(tt))
        if not s_uniq or not t_uniq:
            return -11.0, -11.0, -1.0, -1.0, -1.0, -1.0

        _, s_aug = _morph_views(s_uniq)
        _, t_aug = _morph_views(t_uniq)
        s_aug_u = list(dict.fromkeys(s_aug))
        t_aug_u = list(dict.fromkeys(t_aug))

        t_ext = ["<NULL>"] + t_uniq
        s_ext = ["<NULL>"] + s_uniq
        inv_te = 1.0 / len(t_ext)
        inv_se = 1.0 / len(s_ext)

        fwd_num = fwd_den = 0.0
        miss_max = ent_miss = 0.0
        for s in s_uniq:
            idf = self.src_idf.get(s, 5.5)
            tmap = self.t_given_s.get(s)
            if tmap:
                p_avg = sum(tmap.get(t, 1e-5) for t in t_ext) * inv_te
                lp = math.log(p_avg if p_avg > 1e-6 else 1e-6)
                df = self.src_df.get(s, 0)
                if df >= 2:
                    conf = self.best_t_conf.get(s, 0.0)
                    have = max((tmap.get(t, 0.0) for t in t_uniq), default=0.0)
                    # Check subword/stem recall too so inflected correct forms aren't penalized!
                    st_map = self.st_given_s.get(s)
                    if st_map:
                        have_st = max((st_map.get(ta, 0.0) for ta in t_aug_u), default=0.0)
                        have = max(have, have_st)
                    m = max(0.0, conf - have)
                    if m > miss_max:
                        miss_max = m
                    # High-IDF entity / rare-content-word miss weighted by IDF!
                    if idf >= 4.2:
                        em = m * (idf / 6.0)
                        if em > ent_miss:
                            ent_miss = em
            else:
                lp = -11.5
            fwd_num += lp * idf
            fwd_den += idf

        rev_num = rev_den = 0.0
        forgn_max = ent_forgn = 0.0
        for t in t_uniq:
            idf = self.tgt_idf.get(t, 5.5)
            smap = self.s_given_t.get(t)
            if smap:
                p_avg = sum(smap.get(s, 1e-5) for s in s_ext) * inv_se
                lp = math.log(p_avg if p_avg > 1e-6 else 1e-6)
                df = self.tgt_df.get(t, 0)
                if df >= 2:
                    conf = self.best_s_conf.get(t, 0.0)
                    have = max((smap.get(s, 0.0) for s in s_uniq), default=0.0)
                    ss_map = self.ss_given_t.get(t)
                    if ss_map:
                        have_ss = max((ss_map.get(sa, 0.0) for sa in s_aug_u), default=0.0)
                        have = max(have, have_ss)
                    fg = max(0.0, conf - have)
                    if fg > forgn_max:
                        forgn_max = fg
                    if idf >= 4.2:
                        ef = fg * (idf / 6.0)
                        if ef > ent_forgn:
                            ent_forgn = ef
            else:
                # Check stem/skeleton foreignness for inflected swapped entities!
                lp = -11.5
                sk = "k:" + _strip_marks(t)
                pref = "p:" + (_strip_marks(t)[:4] if len(_strip_marks(t)) >= 5 else t[:4])
                for stem in (sk, pref):
                    if self.tgt_aug_df.get(stem, 0) >= 3:
                        ss_map = self.ss_given_t.get(stem)
                        if ss_map:
                            conf = self.best_ss_conf.get(stem, 0.0)
                            have = max((ss_map.get(sa, 0.0) for sa in s_aug_u), default=0.0)
                            fg = max(0.0, conf - have) * 0.85
                            if fg > ent_forgn:
                                ent_forgn = fg
            rev_num += lp * idf
            rev_den += idf

        return (
            fwd_num / max(1e-6, fwd_den),
            rev_num / max(1e-6, rev_den),
            -miss_max,
            -forgn_max,
            -ent_miss,
            -ent_forgn,
        )


@dataclass
class ScoreBreakdownV12:
    total: float
    residual: float
    iso_profile: float
    bidi_echo: float
    lexical_cons: float
    entity_guard: float
    half_order: float
    info_mass: float
    fluency_floor: float
    clone_penalty: float
    rep_penalty: float
    source_max_idf: float
    diagnostics: list[str]


class FastIsomorphismScorerV12:
    """Sub-millisecond (< 1 ms/cand at index_cap=1000), Goodhart-hardened,
    subword/stem-aligned, order-sensitive, source-difficulty-residualized scorer.
    """

    def __init__(
        self,
        corpus_rows: list[dict[str, str]],
        fit_cal: bool = True,
        max_cal: int = 120,
        index_cap: int | None = 1000,
        lexical_rows: list[dict[str, str]] | None = None,
    ):
        t0 = time.time()
        all_rows = [r for r in corpus_rows if (r.get("source") or "").strip() and (r.get("gold") or "").strip()]
        lex_all = (
            [r for r in lexical_rows if (r.get("source") or "").strip() and (r.get("gold") or "").strip()]
            if lexical_rows is not None else all_rows
        )

        # Decoupled index cap (M=1000 sweet spot for sub-ms TF-IDF echo & LMs!)
        if index_cap is not None and len(all_rows) > index_cap:
            step = len(all_rows) / float(index_cap)
            idx_rows = [all_rows[int(i * step)] for i in range(index_cap)]
        else:
            idx_rows = all_rows

        self.rows = idx_rows
        self.n_corpus = len(idx_rows)
        self.n_lexical = len(lex_all)
        self.src_texts = [r["source"] for r in idx_rows]
        self.tgt_texts = [r["gold"] for r in idx_rows]
        self.src_toks = [_tokenize(s) for s in self.src_texts]
        self.tgt_toks = [_tokenize(t) for t in self.tgt_texts]

        # 1. Sparse float32 char 3-5 & universal Unicode word TF-IDF matrices
        min_df = 1 if self.n_corpus < 80 else 2
        self.vec_s = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=min_df, max_features=25000, dtype=np.float32)
        self.vec_t = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=min_df, max_features=25000, dtype=np.float32)
        self.X_s = self.vec_s.fit_transform(self.src_texts).tocsr()
        self.X_t = self.vec_t.fit_transform(self.tgt_texts).tocsr()

        self.wvec_s = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=min_df, max_features=18000, dtype=np.float32)
        self.wvec_t = TfidfVectorizer(tokenizer=_tokenize, token_pattern=None, lowercase=False, sublinear_tf=True, min_df=min_df, max_features=18000, dtype=np.float32)
        self.W_s = self.wvec_s.fit_transform(self.src_texts).tocsr()
        self.W_t = self.wvec_t.fit_transform(self.tgt_texts).tocsr()

        self.contrast_idx = np.linspace(0, max(0, self.n_corpus - 1), min(24, self.n_corpus), dtype=int)

        # 2. Fast LMs (on index_rows) + Full-Corpus Subword-Aware Lexical Aligner (up to 12,000 rows!)
        self.src_clm = FastChar4LM(self.src_texts)
        self.tgt_clm = FastChar4LM(self.tgt_texts)
        self.tgt_wlm = FastBidiWordLM(self.tgt_toks)

        if len(lex_all) >= 25:
            lex_src_t = [_tokenize(r["source"]) for r in lex_all]
            lex_tgt_t = [_tokenize(r["gold"]) for r in lex_all]
            self.ibm1: FastSubwordIBM1 | None = FastSubwordIBM1(lex_src_t, lex_tgt_t, n_iter=3, max_pairs=12000)
        else:
            self.ibm1 = None

        # 3. OOF per-project calibration (mu, sd, q98) + 5-feature Source-Difficulty Ridge Residualizer
        self.cal_mu: dict[str, float] = {}
        self.cal_sd: dict[str, float] = {}
        self.cal_q98: dict[str, float] = {}
        self.diff_weights: np.ndarray | None = None  # Ridge weights for E[total | source_feats]
        self.diff_feat_mu: np.ndarray | None = None
        self.diff_feat_sd: np.ndarray | None = None

        if fit_cal and self.n_corpus >= 80:
            cal_n = min(max_cal, max(24, self.n_corpus // 8))
            step = self.n_corpus / float(cal_n)
            cal_set = {int(i * step) for i in range(cal_n)}
            cal_rows = [self.rows[i] for i in sorted(cal_set)]
            cal_src_set = {r["source"] for r in cal_rows}
            train_idx = [self.rows[i] for i in range(self.n_corpus) if i not in cal_set]
            train_lex = [r for r in lex_all if r["source"] not in cal_src_set]

            sub = FastIsomorphismScorerV12(train_idx, fit_cal=False, index_cap=None, lexical_rows=train_lex)
            raw_list = [sub._raw_batch(r["source"], [r["gold"]])[0] for r in cal_rows]
            for k in raw_list[0].keys():
                arr = np.array([d[k] for d in raw_list], dtype=np.float64)
                self.cal_mu[k] = float(np.mean(arr))
                sd = float(np.std(arr))
                self.cal_sd[k] = sd if sd > 1e-6 else 1.0
                self.cal_q98[k] = float(np.percentile(arr, 98))

            # Fit 5-feature Ridge baseline E[total | source_difficulty] on the held-out cal_rows!
            # Compute calibrated totals on cal_rows using these exact cal_mu/cal_sd stats
            cal_totals = np.array([self._combine_raw(d)[0] for d in raw_list], dtype=np.float64)
            X_diff = np.array([self._source_diff_vec(d) for d in raw_list], dtype=np.float64)
            f_mu = np.mean(X_diff, axis=0)
            f_sd = np.where(np.std(X_diff, axis=0) > 1e-6, np.std(X_diff, axis=0), 1.0)
            Xn = (X_diff - f_mu) / f_sd
            # Closed-form Ridge with intercept: (X^T X + lam I)^-1 X^T y
            Xb = np.hstack([np.ones((len(Xn), 1)), Xn])
            reg = np.eye(Xb.shape[1]) * 10.0
            reg[0, 0] = 0.0
            self.diff_weights = np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ cal_totals)
            self.diff_feat_mu = f_mu
            self.diff_feat_sd = f_sd

        elif fit_cal and self.n_corpus >= 6:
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

    @staticmethod
    def _source_diff_vec(r: dict[str, float]) -> list[float]:
        return [
            r["src_log_words"],
            r["src_log_bits"],
            r["src_top1_sim"],
            r["src_top5_sim"],
            r["src_mean_idf"],
        ]

    def _predict_expected_total(self, r: dict[str, float]) -> float:
        if self.diff_weights is None or self.diff_feat_mu is None or self.diff_feat_sd is None:
            return 0.0
        x = np.array(self._source_diff_vec(r), dtype=np.float64)
        xn = (x - self.diff_feat_mu) / self.diff_feat_sd
        return float(self.diff_weights[0] + np.dot(self.diff_weights[1:], xn))

    @staticmethod
    def _split_halves(text: str) -> tuple[str, str]:
        toks = (text or "").split()
        if len(toks) < 4:
            return text or "", text or ""
        mid = len(toks) // 2
        return " ".join(toks[:mid]), " ".join(toks[mid:])

    def _raw_batch(self, source: str, candidates: list[str]) -> list[dict[str, float]]:
        K = len(candidates)
        n = self.n_corpus
        s_raw = source or ""
        st = _tokenize(s_raw)
        s_bits, _, _ = self.src_clm.score_text(s_raw)

        # Source difficulty & rarity stats
        if self.ibm1 is not None and st:
            idfs = [self.ibm1.src_idf.get(w, 6.0) for w in st]
            src_mean_idf = float(np.mean(idfs))
            src_max_idf = float(np.max(idfs))
        else:
            src_mean_idf = 4.0
            src_max_idf = 5.0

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
            top5_sim_s = float(np.mean(sim_s[top_s[:min(5, len(top_s))]]))
        else:
            top_s = np.arange(n, dtype=int)
            anc_idx = top_s
            p_s_c = sim_s
            p_s_w = wsim_s
            max_sim_s = float(np.max(sim_s)) if n else 0.0
            top5_sim_s = max_sim_s

        # Directional Half-Split Source Anchors (order-sensitive relational geometry!)
        sh1, sh2 = self._split_halves(s_raw)
        vs_h = self.vec_s.transform([sh1, sh2])
        sim_sh = (vs_h @ self.X_s.T).toarray()  # (2, n)
        k_h = min(6, n)
        if k_h < n:
            top_h1 = np.argpartition(sim_sh[0], -k_h)[-k_h:]
            top_h2 = np.argpartition(sim_sh[1], -k_h)[-k_h:]
        else:
            top_h1 = top_h2 = np.arange(n, dtype=int)

        clean_cands = [c or "" for c in candidates]
        Vt_c = self.vec_t.transform(clean_cands)
        Vt_w = self.wvec_t.transform(clean_cands)

        # Half-split target vectors (2*K in ONE vectorized transform!)
        half_texts = []
        for c in clean_cands:
            h1, h2 = self._split_halves(c)
            half_texts.append(h1)
            half_texts.append(h2)
        Vt_h = self.vec_t.transform(half_texts)
        Xh1 = self.X_t[top_h1].T
        Xh2 = self.X_t[top_h2].T
        # Compute diagonal (h1->h1 + h2->h2) minus off-diagonal (h1->h2 + h2->h1)
        s_h_to_1 = (Vt_h @ Xh1).toarray().mean(axis=1)  # (2K,)
        s_h_to_2 = (Vt_h @ Xh2).toarray().mean(axis=1)  # (2K,)
        half_order = (s_h_to_1[0::2] + s_h_to_2[1::2]) - (s_h_to_1[1::2] + s_h_to_2[0::2])

        P_t_c = (Vt_c @ self.X_t[anc_idx].T).toarray()
        P_t_w = (Vt_w @ self.W_t[anc_idx].T).toarray()

        iso_corr_c = _safe_batch_pearson(p_s_c, P_t_c)
        iso_corr_w = _safe_batch_pearson(p_s_w, P_t_w)
        iso_l1_c = _safe_batch_z_l1(p_s_c, P_t_c)
        iso_l1_w = _safe_batch_z_l1(p_s_w, P_t_w)

        k_echo = min(12, len(top_s))
        fwd_echo_c = (Vt_c @ self.X_t[top_s[:k_echo]].T).toarray().mean(axis=1) - (Vt_c @ self.X_t[self.contrast_idx].T).toarray().mean(axis=1)
        fwd_echo_w = (Vt_w @ self.W_t[top_s[:k_echo]].T).toarray().mean(axis=1) - (Vt_w @ self.W_t[self.contrast_idx].T).toarray().mean(axis=1)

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

        src_log_words = math.log(len(st) + 1.0)
        src_log_bits = math.log(s_bits + 4.0)

        out = []
        for i, cand in enumerate(clean_cands):
            tt = _tokenize(cand)
            t_bits, t_bpc, t_w4 = self.tgt_clm.score_text(cand)
            w_mean, w_max, w_oov = self.tgt_wlm.score_tokens(tt)
            log_info_ratio = math.log((t_bits + 4.0) / (s_bits + 4.0))
            uni_rep_diff, bi_rep_diff, loop_hits = _repetition_stats(st, tt)

            if self.ibm1 is not None:
                al_f, al_r, al_miss, al_forgn, ent_m, ent_f = self.ibm1.score_pair(st, tt)
            else:
                al_f = al_r = al_miss = al_forgn = ent_m = ent_f = 0.0

            out.append({
                "iso_corr": 0.6 * float(iso_corr_c[i]) + 0.4 * float(iso_corr_w[i]),
                "iso_l1": 0.6 * float(iso_l1_c[i]) + 0.4 * float(iso_l1_w[i]),
                "fwd_echo": 0.6 * float(fwd_echo_c[i]) + 0.4 * float(fwd_echo_w[i]),
                "rev_echo": float(rev_echo_c[i]),
                "align_sym": 0.5 * (al_f + al_r),
                "align_excl": 0.5 * (al_miss + al_forgn),
                "entity_guard": 0.5 * (ent_m + ent_f),
                "half_order": float(half_order[i]),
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
                "src_log_words": src_log_words,
                "src_log_bits": src_log_bits,
                "src_top1_sim": max_sim_s,
                "src_top5_sim": top5_sim_s,
                "src_mean_idf": src_mean_idf,
                "src_max_idf": src_max_idf,
                "is_empty": 1.0 if not cand.strip() else 0.0,
            })
        return out

    def _z(self, key: str, val: float, default_mu: float = 0.0, default_sd: float = 1.0) -> float:
        mu = self.cal_mu.get(key, default_mu)
        sd = self.cal_sd.get(key, default_sd)
        return max(-6.0, min(6.0, (val - mu) / (sd if sd > 1e-6 else 1.0)))

    def _combine_raw(self, r: dict[str, float]) -> tuple[float, dict[str, Any]]:
        has_cal = "iso_corr" in self.cal_mu
        has_ibm = self.ibm1 is not None

        if has_cal:
            z_corr = self._z("iso_corr", r["iso_corr"])
            z_l1 = self._z("iso_l1", r["iso_l1"])
            z_fwd = self._z("fwd_echo", r["fwd_echo"])
            z_rev = self._z("rev_echo", r["rev_echo"])
            z_als = self._z("align_sym", r["align_sym"]) if has_ibm else 0.0
            z_ale = self._z("align_excl", r["align_excl"]) if has_ibm else 0.0
            z_ent = self._z("entity_guard", r["entity_guard"]) if has_ibm else 0.0
            z_ho = self._z("half_order", r["half_order"])
            z_ir = self._z("log_info_ratio", r["log_info_ratio"])
            z_bpc = self._z("tgt_bpc", r["tgt_bpc"])
            z_w4 = self._z("tgt_w4", r["tgt_w4"])
            z_wlm = self._z("wlm_mean", r["wlm_mean"])
            z_wmax = self._z("wlm_max", r["wlm_max"])
        else:
            z_corr = (r["iso_corr"] - 0.35) / 0.25
            z_l1 = (r["iso_l1"] + 0.9) / 0.35
            z_fwd = r["fwd_echo"] / 0.15
            z_rev = r["rev_echo"] / 0.15
            z_als = z_ale = z_ent = z_ho = 0.0
            z_ir = self._z("log_info_ratio", r["log_info_ratio"], 0.0, 0.35)
            z_bpc = self._z("tgt_bpc", r["tgt_bpc"], 3.0, 0.8)
            z_w4 = 0.0
            z_wlm = self._z("wlm_mean", r["wlm_mean"], 7.0, 2.0)
            z_wmax = 0.0

        iso_profile = 0.65 * z_corr + 0.35 * z_l1
        bidi_echo = 0.50 * z_fwd + 0.50 * z_rev
        lexical_cons = (0.55 * z_als + 0.45 * z_ale) if has_ibm else 0.0
        # Asymmetric entity guard: strongly penalize swapped/missing high-IDF entities without rewarding generic words!
        entity_guard = min(0.5, z_ent) if has_ibm else 0.0
        # Mild directional order term (calibrated to each language's own order sign!)
        half_order_term = max(-2.5, min(1.5, z_ho))
        info_mass = -max(0.0, abs(z_ir) - 0.4) * 1.1

        # Source-conditioned fluency tolerance: relax word-LM penalty slightly when source has rare high-IDF words!
        rarity_slack = 0.25 if r["src_max_idf"] >= 5.5 else 0.0
        bad_char = max(0.0, z_bpc - 0.4) + 0.5 * max(0.0, z_w4 - 1.0)
        bad_word = max(0.0, z_wlm - (0.4 + rarity_slack)) + 0.4 * max(0.0, z_wmax - (1.2 + rarity_slack))
        fluency_floor = -(0.55 * bad_char + 0.85 * bad_word)

        q98_cg = max(0.22, self.cal_q98.get("clone_gap", 0.22) + 0.04)
        t1_sim = r["top1_tgt_sim"]
        s_at_t1 = r["top1_src_at_t"]
        clone_ex = 0.0
        if t1_sim > 0.65:
            clone_ex = max(0.0, r["clone_gap"] - q98_cg)
            if t1_sim > 0.80 and s_at_t1 < 0.72:
                clone_ex = max(clone_ex, (t1_sim - s_at_t1) * 1.8)
        clone_pen = -6.0 * clone_ex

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
            1.05 * iso_profile
            + 1.20 * bidi_echo
            + (0.95 * lexical_cons if has_ibm else 0.0)
            + (0.65 * entity_guard if has_ibm else 0.0)
            + 0.25 * half_order_term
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
        if has_ibm and z_ent < -1.3:
            diags.append("key named entity or high-IDF concept missing or swapped")
        if bad_word > 1.2 or bad_char > 1.2:
            diags.append("unnatural word order or spelling for this project")

        return float(total), {
            "iso_profile": float(iso_profile),
            "bidi_echo": float(bidi_echo),
            "lexical_cons": float(lexical_cons),
            "entity_guard": float(entity_guard),
            "half_order": float(half_order_term),
            "info_mass": float(info_mass),
            "fluency_floor": float(fluency_floor),
            "clone_penalty": float(clone_pen),
            "rep_penalty": float(rep_pen),
            "diagnostics": diags,
        }

    def score_batch(self, source: str, candidates: list[str]) -> list[ScoreBreakdownV12]:
        raws = self._raw_batch(source, candidates)
        results = []
        for r in raws:
            if r["is_empty"] > 0.5:
                results.append(
                    ScoreBreakdownV12(-15.0, -15.0, -5.0, -5.0, -5.0, -5.0, -2.0, -5.0, -5.0, 0.0, 0.0, r["src_max_idf"], ["empty output"])
                )
                continue
            total, d = self._combine_raw(r)
            exp_t = self._predict_expected_total(r)
            results.append(
                ScoreBreakdownV12(
                    total=total,
                    residual=float(total - exp_t),
                    iso_profile=d["iso_profile"],
                    bidi_echo=d["bidi_echo"],
                    lexical_cons=d["lexical_cons"],
                    entity_guard=d["entity_guard"],
                    half_order=d["half_order"],
                    info_mass=d["info_mass"],
                    fluency_floor=d["fluency_floor"],
                    clone_penalty=d["clone_penalty"],
                    rep_penalty=d["rep_penalty"],
                    source_max_idf=float(r["src_max_idf"]),
                    diagnostics=d["diagnostics"],
                )
            )
        return results
