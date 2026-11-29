"""Universal multi-channel relational, surprisal, compression & alignment signal engine."""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import zstandard as zstd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer

WORD_RE = re.compile(r"\w+", re.UNICODE)
DIGIT_RE = re.compile(r"\d+")
PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)

NUM_WORDS = frozenset({
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
    "eighteen", "nineteen", "twenty", "thirty", "forty", "fifty", "sixty",
    "seventy", "eighty", "ninety", "hundred", "thousand",
})


def norm_space(text: str) -> str:
    return " ".join((text or "").casefold().split())


def fold_alnum(text: str) -> str:
    return "".join(ch for ch in norm_space(text) if ch.isalnum())


def tokenize(text: str) -> list[str]:
    return [t.casefold() for t in WORD_RE.findall(unicodedata.normalize("NFKC", text or ""))]


def char_ngrams_set(word: str, n: int = 3) -> set[str]:
    w = f"^{word}$"
    if len(w) <= n:
        return {w}
    return {w[i:i + n] for i in range(len(w) - n + 1)}


def char_jaccard(a: str, b: str) -> float:
    if a == b:
        return 1.0
    sa = char_ngrams_set(a, 3)
    sb = char_ngrams_set(b, 3)
    inter = len(sa & sb)
    if inter == 0:
        return 0.0
    return inter / (len(sa) + len(sb) - inter)


def is_damerau_edit1(a: str, b: str) -> bool:
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la == lb:
        diffs = [i for i in range(la) if a[i] != b[i]]
        if len(diffs) == 1:
            return True
        if len(diffs) == 2 and diffs[1] == diffs[0] + 1:
            i, j = diffs
            return a[i] == b[j] and a[j] == b[i]
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    i = j = 0
    skipped = False
    while i < la and j < lb:
        if a[i] != b[j]:
            if skipped:
                return False
            skipped = True
            j += 1
            continue
        i += 1
        j += 1
    return True


def safe_spearman(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    r = spearmanr(a, b).statistic
    return 0.0 if (r is None or not math.isfinite(r)) else float(r)


def safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    sa, sb = np.std(a), np.std(b)
    if len(a) < 3 or sa < 1e-12 or sb < 1e-12:
        return 0.0
    r = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if not math.isfinite(r) else r


class CharLM:
    """Fast codepoint-level interpolated 5-gram LM (Witten-Bell style backoff)."""

    def __init__(self, texts: list[str], order: int = 5):
        self.order = order
        self.counts: list[dict[str, Counter[str]]] = [defaultdict(Counter) for _ in range(order)]
        self.totals: list[dict[str, int]] = [defaultdict(int) for _ in range(order)]
        self.unigram: Counter[str] = Counter()
        self.total_chars = 0
        self.grams3: set[str] = set()
        self.grams4: set[str] = set()

        pad = "\x02" * (order - 1)
        for raw in texts:
            t = unicodedata.normalize("NFKC", raw or "")
            if not t:
                continue
            s = pad + t + "\x03"
            L = len(s)
            for i in range(order - 1, L):
                ch = s[i]
                self.unigram[ch] += 1
                self.total_chars += 1
                for k in range(1, order):
                    ctx = s[i - k:i]
                    self.counts[k][ctx][ch] += 1
                    self.totals[k][ctx] += 1
            if len(t) >= 3:
                for i in range(len(t) - 2):
                    self.grams3.add(t[i:i + 3])
            if len(t) >= 4:
                for i in range(len(t) - 3):
                    self.grams4.add(t[i:i + 4])
        self.vocab_size = max(1, len(self.unigram))

    def char_surprisals(self, text: str) -> list[float]:
        t = unicodedata.normalize("NFKC", text or "")
        if not t:
            return [10.0]
        order = self.order
        s = "\x02" * (order - 1) + t + "\x03"
        out = []
        v_denom = self.total_chars + self.vocab_size
        for i in range(order - 1, len(s)):
            ch = s[i]
            p = (self.unigram.get(ch, 0) + 0.5) / (v_denom + 0.5 * self.vocab_size)
            for k in range(1, order):
                ctx = s[i - k:i]
                tot = self.totals[k].get(ctx, 0)
                if tot > 0:
                    cdict = self.counts[k][ctx]
                    uniq = len(cdict)
                    lam = tot / (tot + uniq + 1.0)
                    c = cdict.get(ch, 0)
                    p = lam * (c / tot) + (1.0 - lam) * p
            out.append(-math.log2(max(p, 1e-12)))
        return out

    def word_surprisal(self, word: str) -> float:
        return sum(self.char_surprisals(f" {word} "))


class WordLM:
    """Fast interpolated word unigram+bigram+trigram LM + SymSpell 1-edit index."""

    def __init__(self, tok_lists: list[list[str]]):
        self.uni: Counter[str] = Counter()
        self.bi: dict[str, Counter[str]] = defaultdict(Counter)
        self.bi_tot: Counter[str] = Counter()
        self.tri: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.tri_tot: Counter[tuple[str, str]] = Counter()
        self.total_toks = 0

        for toks in tok_lists:
            seq = ["<BOS>", "<BOS>"] + toks + ["<EOS>"]
            for i in range(2, len(seq)):
                w = seq[i]
                p1 = seq[i - 1]
                p2 = seq[i - 2]
                self.uni[w] += 1
                self.total_toks += 1
                self.bi[p1][w] += 1
                self.bi_tot[p1] += 1
                self.tri[(p2, p1)][w] += 1
                self.tri_tot[(p2, p1)] += 1

        self.vocab_size = max(1, len(self.uni))
        self.del_index: dict[str, list[str]] = defaultdict(list)
        for w, _c in self.uni.most_common():
            if w in ("<BOS>", "<EOS>") or len(w) < 2:
                continue
            seen_d = set()
            for i in range(len(w)):
                d = w[:i] + w[i + 1:]
                if d not in seen_d:
                    seen_d.add(d)
                    bucket = self.del_index[d]
                    if len(bucket) < 25:
                        bucket.append(w)

    def prob_bi(self, prev: str, curr: str) -> float:
        p1 = (self.uni.get(curr, 0) + 0.1) / (self.total_toks + 0.1 * (self.vocab_size + 1))
        tot = self.bi_tot.get(prev, 0)
        if tot > 0:
            cdict = self.bi[prev]
            uniq = len(cdict)
            lam = tot / (tot + uniq + 1.0)
            p2 = lam * (cdict.get(curr, 0) / tot) + (1.0 - lam) * p1
            return max(p2, 1e-12)
        return max(p1, 1e-12)

    def prob_tri(self, p2: str, p1: str, curr: str) -> float:
        pb = self.prob_bi(p1, curr)
        key = (p2, p1)
        tot = self.tri_tot.get(key, 0)
        if tot > 0:
            cdict = self.tri[key]
            uniq = len(cdict)
            lam = tot / (tot + uniq + 1.0)
            return max(lam * (cdict.get(curr, 0) / tot) + (1.0 - lam) * pb, 1e-12)
        return pb

    def edit1_candidates(self, word: str) -> set[str]:
        cands: set[str] = set()
        for cand in self.del_index.get(word, ()):
            if cand != word:
                cands.add(cand)
        if len(word) >= 2:
            for i in range(len(word)):
                d = word[:i] + word[i + 1:]
                if d in self.uni and d not in ("<BOS>", "<EOS>"):
                    cands.add(d)
                for cand in self.del_index.get(d, ()):
                    if cand != word and is_damerau_edit1(word, cand):
                        cands.add(cand)
        return cands


class BidirectionalIBM1:
    """Fast bidirectional IBM Model 1 (P(t|s) and P(s|t)) with NULL token."""

    def __init__(self, pairs: list[tuple[list[str], list[str]]], n_iter: int = 4, max_pairs: int = 10000):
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

        self.t_given_s = self._fit_direction([(s, t) for s, t in pairs], n_iter)
        self.s_given_t = self._fit_direction([(t, s) for s, t in pairs], n_iter)

        self.best_t_for_s: dict[str, tuple[str, float]] = {}
        for s, tmap in self.t_given_s.items():
            if s == "<NULL>" or not tmap:
                continue
            bt, bp = max(tmap.items(), key=lambda kv: kv[1])
            self.best_t_for_s[s] = (bt, bp)

        self.best_s_for_t: dict[str, tuple[str, float]] = {}
        for t, smap in self.s_given_t.items():
            if t == "<NULL>" or not smap:
                continue
            bs, bp = max(smap.items(), key=lambda kv: kv[1])
            self.best_s_for_t[t] = (bs, bp)

        src_w_sum = defaultdict(float)
        src_c_sum = defaultdict(float)
        src_cnt = defaultdict(int)
        tot_t_w = tot_s_w = tot_t_c = tot_s_c = 0
        for st, tt in pairs:
            if not st or not tt:
                continue
            lw_t, lw_s = len(tt), len(st)
            lc_t = sum(len(w) for w in tt)
            lc_s = sum(len(w) for w in st)
            tot_t_w += lw_t
            tot_s_w += lw_s
            tot_t_c += lc_t
            tot_s_c += lc_s
            rw = lw_t / lw_s
            rc = lc_t / max(1, lc_s)
            for s in st:
                src_w_sum[s] += rw
                src_c_sum[s] += rc * len(s)
                src_cnt[s] += 1
        self.global_w_ratio = tot_t_w / max(1, tot_s_w)
        self.global_c_ratio = tot_t_c / max(1, tot_s_c)
        self.exp_w = {s: (src_w_sum[s] + 3.0 * self.global_w_ratio) / (c + 3.0) for s, c in src_cnt.items()}
        self.exp_c = {s: (src_c_sum[s] + 3.0 * self.global_c_ratio * len(s)) / (c + 3.0) for s, c in src_cnt.items()}

    @staticmethod
    def _fit_direction(pairs: list[tuple[list[str], list[str]]], n_iter: int) -> dict[str, dict[str, float]]:
        cooc: dict[str, Counter[str]] = defaultdict(Counter)
        for src, tgt in pairs:
            if not src or not tgt:
                continue
            s_ext = ["<NULL>"] + list(dict.fromkeys(src))
            t_uniq = list(dict.fromkeys(tgt))
            for s in s_ext:
                row = cooc[s]
                for t in t_uniq:
                    row[t] += 1

        probs: dict[str, dict[str, float]] = {}
        for s, row in cooc.items():
            tot = float(sum(row.values()))
            if tot > 0:
                probs[s] = {t: c / tot for t, c in row.items()}

        for _ in range(n_iter):
            counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
            totals: dict[str, float] = defaultdict(float)
            for src, tgt in pairs:
                if not src or not tgt:
                    continue
                s_ext = ["<NULL>"] + src
                for t in tgt:
                    z = 0.0
                    for s in s_ext:
                        z += probs.get(s, {}).get(t, 1e-6)
                    if z <= 0.0:
                        continue
                    inv_z = 1.0 / z
                    for s in s_ext:
                        p = probs.get(s, {}).get(t, 1e-6)
                        inc = p * inv_z
                        counts[s][t] += inc
                        totals[s] += inc
            new_probs: dict[str, dict[str, float]] = {}
            for s, row in counts.items():
                tot = totals[s]
                if tot > 0:
                    new_probs[s] = {t: c / tot for t, c in row.items() if c / tot >= 1e-4}
            probs = new_probs
        return probs


class LanguageModelPack:
    """All per-language unsupervised corpus models (zero label exposure)."""

    def __init__(self, rows: list[dict[str, str]], fit_cal: bool = True):
        self.rows = [r for r in rows if (r.get("source") or "").strip() and (r.get("gold") or "").strip()]
        self.src_texts = [r["source"] for r in self.rows]
        self.tgt_texts = [r["gold"] for r in self.rows]
        self.src_toks = [tokenize(s) for s in self.src_texts]
        self.tgt_toks = [tokenize(t) for t in self.tgt_texts]

        self.ibm1 = BidirectionalIBM1(list(zip(self.src_toks, self.tgt_toks)), n_iter=4, max_pairs=10000)
        self.tgt_clm = CharLM(self.tgt_texts, order=5)
        self.src_clm = CharLM(self.src_texts, order=5)
        self.tgt_wlm = WordLM(self.tgt_toks)

        src_bytes = [unicodedata.normalize("NFKC", s).encode("utf-8") for s in self.src_texts if len(s) >= 8]
        tgt_bytes = [unicodedata.normalize("NFKC", t).encode("utf-8") for t in self.tgt_texts if len(t) >= 8]
        self.zstd_src = self._build_zstd(src_bytes)
        self.zstd_tgt = self._build_zstd(tgt_bytes)
        self.z0_src = len(self.zstd_src.compress(b""))
        self.z0_tgt = len(self.zstd_tgt.compress(b""))

        self.vec_src = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=30000)
        self.vec_tgt = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=30000)
        self.X_src = self.vec_src.fit_transform(self.src_texts)
        self.X_tgt = self.vec_tgt.fit_transform(self.tgt_texts)

        self.wvec_src = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, min_df=2, max_features=20000)
        self.wvec_tgt = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, min_df=2, max_features=20000)
        self.WX_src = self.wvec_src.fit_transform(self.src_texts)
        self.WX_tgt = self.wvec_tgt.fit_transform(self.tgt_texts)

        n = len(self.rows)
        self.contrast_idx = np.linspace(0, max(0, n - 1), min(32, n), dtype=int)

        digit_keep = digit_seen = 0
        num_keep = num_seen = 0
        self.by_gold: dict[str, set[str]] = defaultdict(set)
        self.by_fold: dict[str, set[str]] = defaultdict(set)
        self.long_folds: list[tuple[str, str]] = []
        for s_raw, t_raw, st, tt in zip(self.src_texts, self.tgt_texts, self.src_toks, self.tgt_toks):
            sn = norm_space(s_raw)
            self.by_gold[norm_space(t_raw)].add(sn)
            fd = fold_alnum(t_raw)
            if fd:
                self.by_fold[fd].add(sn)
                if len(fd) >= 20:
                    self.long_folds.append((fd, sn))
            sd = set(DIGIT_RE.findall(s_raw))
            if sd:
                digit_seen += 1
                if sd <= set(DIGIT_RE.findall(t_raw)):
                    digit_keep += 1
            snum = {w for w in st if w in NUM_WORDS}
            if snum:
                num_seen += 1
                if snum <= set(tt):
                    num_keep += 1
        self.digit_rate = digit_keep / digit_seen if digit_seen >= 5 else 0.0
        self.num_rate = num_keep / num_seen if num_seen >= 5 else 0.0

        # Out-of-fold per-language calibration stats (mu, sigma) on held-out gold verses
        self.cal_mu: dict[str, float] = {}
        self.cal_sd: dict[str, float] = {}
        if fit_cal and len(self.rows) >= 400:
            cal_n = min(200, len(self.rows) // 10)
            step = len(self.rows) / cal_n
            cal_set = {int(i * step) for i in range(cal_n)}
            train_sub = [self.rows[i] for i in range(len(self.rows)) if i not in cal_set]
            cal_rows = [self.rows[i] for i in sorted(cal_set)]
            sub_pack = LanguageModelPack(train_sub, fit_cal=False)
            feats_list = [sub_pack.extract_raw(r["source"], r["gold"]) for r in cal_rows]
            keys = list(feats_list[0].keys())
            for k in keys:
                vals = np.array([f[k] for f in feats_list], dtype=np.float64)
                self.cal_mu[k] = float(np.mean(vals))
                sd = float(np.std(vals))
                self.cal_sd[k] = sd if sd > 1e-6 else 1.0

    @staticmethod
    def _build_zstd(samples: list[bytes]) -> zstd.ZstdCompressor:
        try:
            if len(samples) > 3000:
                step = len(samples) / 3000
                samples = [samples[int(i * step)] for i in range(3000)]
            if sum(len(s) for s in samples) >= 4096:
                d = zstd.train_dictionary(32768, samples)
                return zstd.ZstdCompressor(level=3, dict_data=d)
        except Exception:
            pass
        return zstd.ZstdCompressor(level=3)

    def _c_src(self, text: str) -> int:
        b = unicodedata.normalize("NFKC", text or "").encode("utf-8")
        return max(1, len(self.zstd_src.compress(b)) - self.z0_src)

    def _c_tgt(self, text: str) -> int:
        b = unicodedata.normalize("NFKC", text or "").encode("utf-8")
        return max(1, len(self.zstd_tgt.compress(b)) - self.z0_tgt)

    def extract_raw(self, source: str, candidate: str) -> dict[str, float]:
        s_raw = source or ""
        t_raw = candidate or ""
        st = tokenize(s_raw)
        tt = tokenize(t_raw)
        n_s = max(1, len(st))
        n_t = max(1, len(tt))
        is_empty = 1.0 if not t_raw.strip() else 0.0

        f: dict[str, float] = {"struct_is_empty": is_empty}

        # =====================================================================
        # CHANNEL 1: BIDIRECTIONAL IBM1 + DOPPLER EXCLUSION ALIGNMENT ECHOES
        # =====================================================================
        ibm = self.ibm1
        t_ext = ["<NULL>"] + tt
        s_ext = ["<NULL>"] + st
        t_uniq = list(dict.fromkeys(tt))
        s_uniq = list(dict.fromkeys(st))

        fwd_lps = []
        fwd_idf_w = []
        fwd_miss_scores = []
        fwd_miss_idf = []
        fwd_miss_subword = []
        for s in s_uniq:
            tmap = ibm.t_given_s.get(s)
            idf = ibm.src_idf.get(s, 5.0)
            if not tmap:
                lp = math.log(1e-5)
            else:
                p_avg = sum(tmap.get(t, 1e-5) for t in t_ext) / len(t_ext)
                lp = math.log(max(p_avg, 1e-6))
            fwd_lps.append(lp)
            fwd_idf_w.append(idf)

            df = ibm.src_df.get(s, 0)
            if df >= 3 and s in ibm.best_t_for_s:
                best_t, conf = ibm.best_t_for_s[s]
                have_p = max((tmap.get(t, 0.0) for t in t_uniq), default=0.0) if tmap else 0.0
                miss = max(0.0, conf - have_p)
                fwd_miss_scores.append(miss)
                fwd_miss_idf.append(miss * idf)
                if miss > 0.1 and t_uniq:
                    max_jac = max(char_jaccard(best_t, t) for t in t_uniq)
                    fwd_miss_subword.append(miss * (1.0 - max_jac))
                else:
                    fwd_miss_subword.append(miss)

        f["align_fwd_mean"] = float(np.mean(fwd_lps)) if fwd_lps else -10.0
        f["align_fwd_min"] = float(np.min(fwd_lps)) if fwd_lps else -10.0
        f["align_fwd_idf_mean"] = float(np.average(fwd_lps, weights=fwd_idf_w)) if fwd_lps else -10.0
        fwd_miss_sorted = sorted(fwd_miss_scores, reverse=True)
        f["align_fwd_miss_max"] = fwd_miss_sorted[0] if fwd_miss_sorted else 0.0
        f["align_fwd_miss_top2"] = sum(fwd_miss_sorted[:2]) if fwd_miss_sorted else 0.0
        f["align_fwd_miss_idf_max"] = max(fwd_miss_idf) if fwd_miss_idf else 0.0
        f["align_fwd_miss_subword_max"] = max(fwd_miss_subword) if fwd_miss_subword else 0.0
        f["align_fwd_miss_hard_cnt"] = float(sum(1 for m in fwd_miss_subword if m >= 0.45))

        rev_lps = []
        rev_idf_w = []
        rev_foreign = []
        rev_foreign_idf = []
        rev_foreign_subword = []
        for t in t_uniq:
            smap = ibm.s_given_t.get(t)
            idf = ibm.tgt_idf.get(t, 5.0)
            if not smap:
                lp = math.log(1e-5)
            else:
                p_avg = sum(smap.get(s, 1e-5) for s in s_ext) / len(s_ext)
                lp = math.log(max(p_avg, 1e-6))
            rev_lps.append(lp)
            rev_idf_w.append(idf)

            df = ibm.tgt_df.get(t, 0)
            if df >= 3 and t in ibm.best_s_for_t:
                best_s, conf = ibm.best_s_for_t[t]
                have_p = max((smap.get(s, 0.0) for s in s_uniq), default=0.0) if smap else 0.0
                forgn = max(0.0, conf - have_p)
                rev_foreign.append(forgn)
                rev_foreign_idf.append(forgn * idf)
                if forgn > 0.1 and s_uniq:
                    max_jac = max(char_jaccard(best_s, s) for s in s_uniq)
                    rev_foreign_subword.append(forgn * (1.0 - max_jac))
                else:
                    rev_foreign_subword.append(forgn)

        f["align_rev_mean"] = float(np.mean(rev_lps)) if rev_lps else -10.0
        f["align_rev_min"] = float(np.min(rev_lps)) if rev_lps else -10.0
        f["align_rev_idf_mean"] = float(np.average(rev_lps, weights=rev_idf_w)) if rev_lps else -10.0
        rev_for_sorted = sorted(rev_foreign, reverse=True)
        f["align_rev_foreign_max"] = rev_for_sorted[0] if rev_for_sorted else 0.0
        f["align_rev_foreign_top2"] = sum(rev_for_sorted[:2]) if rev_for_sorted else 0.0
        f["align_rev_foreign_idf_max"] = max(rev_foreign_idf) if rev_foreign_idf else 0.0
        f["align_rev_foreign_subword_max"] = max(rev_foreign_subword) if rev_foreign_subword else 0.0
        f["align_rev_foreign_hard_cnt"] = float(sum(1 for m in rev_foreign_subword if m >= 0.45))

        f["align_sym_sum"] = f["align_fwd_mean"] + f["align_rev_mean"]
        f["align_sym_idf_sum"] = f["align_fwd_idf_mean"] + f["align_rev_idf_mean"]
        f["align_graft_prod"] = f["align_fwd_miss_subword_max"] * f["align_rev_foreign_subword_max"]

        exp_tw = sum(ibm.exp_w.get(s, ibm.global_w_ratio) for s in st)
        exp_tc = sum(ibm.exp_c.get(s, ibm.global_c_ratio * len(s)) for s in st)
        act_tc = sum(len(w) for w in tt)
        f["align_exp_word_resid"] = (len(tt) - exp_tw) / math.sqrt(max(1.0, exp_tw))
        f["align_exp_char_resid"] = (act_tc - exp_tc) / math.sqrt(max(1.0, exp_tc))

        # =====================================================================
        # CHANNEL 2: TARGET WORD LM SEAMS + CHAR 5-GRAM PPM + ZSTD COMPRESSION
        # =====================================================================
        wlm = self.tgt_wlm
        seq = ["<BOS>", "<BOS>"] + tt + ["<EOS>"]
        bi_surps = []
        tri_surps = []
        unseen_bi = 0
        for i in range(2, len(seq)):
            pb = wlm.prob_bi(seq[i - 1], seq[i])
            pt = wlm.prob_tri(seq[i - 2], seq[i - 1], seq[i])
            bi_surps.append(-math.log2(pb))
            tri_surps.append(-math.log2(pt))
            if wlm.bi.get(seq[i - 1], {}).get(seq[i], 0) == 0:
                unseen_bi += 1
        bi_arr = np.array(bi_surps, dtype=np.float64) if bi_surps else np.array([15.0])
        tri_arr = np.array(tri_surps, dtype=np.float64) if tri_surps else np.array([15.0])
        med_bi = float(np.median(bi_arr))
        med_tri = float(np.median(tri_arr))
        f["lm_w_bi_mean"] = float(np.mean(bi_arr))
        f["lm_w_bi_max"] = float(np.max(bi_arr))
        f["lm_w_bi_spike"] = float(np.max(bi_arr) - med_bi)
        f["lm_w_tri_mean"] = float(np.mean(tri_arr))
        f["lm_w_tri_max"] = float(np.max(tri_arr))
        f["lm_w_tri_spike"] = float(np.max(tri_arr) - med_tri)
        f["lm_w_unseen_bi_frac"] = unseen_bi / max(1, len(bi_surps))

        if len(bi_surps) >= 2 and tt:
            word_ctx = [0.5 * (bi_surps[i] + bi_surps[i + 1]) for i in range(len(tt))]
            f["lm_w_ctx_max"] = max(word_ctx)
            f["lm_w_ctx_spike"] = max(word_ctx) - float(np.median(word_ctx))
        else:
            f["lm_w_ctx_max"] = 15.0
            f["lm_w_ctx_spike"] = 0.0

        oov_cnt = sum(1 for w in tt if wlm.uni.get(w, 0) == 0)
        rare_cnt = sum(1 for w in tt if wlm.uni.get(w, 0) <= 1)
        f["lm_w_oov_cnt"] = float(oov_cnt)
        f["lm_w_oov_frac"] = oov_cnt / n_t
        f["lm_w_rare_cnt"] = float(rare_cnt)

        t_cs = self.tgt_clm.char_surprisals(t_raw)
        s_cs = self.src_clm.char_surprisals(s_raw)
        t_arr = np.array(t_cs, dtype=np.float64)
        f["lm_c_bpc"] = float(np.mean(t_arr))
        f["lm_c_total_bits"] = float(np.sum(t_arr))
        f["lm_c_info_ratio"] = float(np.sum(t_arr)) / (float(np.sum(s_cs)) + 1.0)
        if len(t_arr) >= 4:
            win4 = np.convolve(t_arr, np.ones(4) / 4.0, mode="valid")
            f["lm_c_win4_max"] = float(np.max(win4))
            f["lm_c_win4_spike"] = float(np.max(win4) - np.median(win4))
        else:
            f["lm_c_win4_max"] = float(np.max(t_arr))
            f["lm_c_win4_spike"] = 0.0

        t_nfkc = unicodedata.normalize("NFKC", t_raw)
        unseen3 = sum(1 for i in range(max(0, len(t_nfkc) - 2)) if t_nfkc[i:i + 3] not in self.tgt_clm.grams3)
        unseen4 = sum(1 for i in range(max(0, len(t_nfkc) - 3)) if t_nfkc[i:i + 4] not in self.tgt_clm.grams4)
        f["lm_c_unseen3"] = float(unseen3)
        f["lm_c_unseen4"] = float(unseen4)

        c_src = self._c_src(s_raw)
        c_tgt = self._c_tgt(t_raw)
        f["comp_ratio"] = c_tgt / (c_src + 1.0)
        f["comp_bpc"] = c_tgt / (len(t_nfkc) + 1.0)
        f["comp_log_diff"] = math.log(c_tgt + 1.0) - math.log(c_src + 1.0)

        # =====================================================================
        # CHANNEL 2B: BAYESIAN NOISY-CHANNEL EDIT-1 TYPO REPAIR (SYMSPELL)
        # =====================================================================
        best_freq_gain = 0.0
        best_clm_gain = 0.0
        best_ctx_gain = 0.0
        best_align_gain = 0.0
        best_joint = 0.0
        oov_has_edit1 = 0.0
        split_merge_gain = 0.0

        for idx, w in enumerate(tt):
            wf = wlm.uni.get(w, 0)
            if wf > 3:
                continue
            prev_w = tt[idx - 1] if idx > 0 else "<BOS>"
            next_w = tt[idx + 1] if idx + 1 < len(tt) else "<EOS>"
            base_clm = self.tgt_clm.word_surprisal(w)
            base_ctx = math.log2(wlm.prob_bi(prev_w, w)) + math.log2(wlm.prob_bi(w, next_w))
            base_al = max((ibm.s_given_t.get(w, {}).get(s, 0.0) for s in s_uniq), default=0.0)

            cands = wlm.edit1_candidates(w)
            if cands and wf == 0:
                oov_has_edit1 = 1.0
            for cand in cands:
                cfreq = wlm.uni.get(cand, 0)
                if cfreq <= wf:
                    continue
                fg = math.log2(cfreq + 1.0) - math.log2(wf + 1.0)
                cg = base_clm - self.tgt_clm.word_surprisal(cand)
                wg = (math.log2(wlm.prob_bi(prev_w, cand)) + math.log2(wlm.prob_bi(cand, next_w))) - base_ctx
                ag = max((ibm.s_given_t.get(cand, {}).get(s, 0.0) for s in s_uniq), default=0.0) - base_al
                joint = 0.6 * fg + 0.35 * cg + 0.45 * wg + 6.0 * ag
                if fg > best_freq_gain:
                    best_freq_gain = fg
                if cg > best_clm_gain:
                    best_clm_gain = cg
                if wg > best_ctx_gain:
                    best_ctx_gain = wg
                if ag > best_align_gain:
                    best_align_gain = ag
                if joint > best_joint:
                    best_joint = joint

            if wf == 0 and len(w) >= 4:
                for k in range(2, len(w) - 1):
                    a, b = w[:k], w[k:]
                    fa, fb = wlm.uni.get(a, 0), wlm.uni.get(b, 0)
                    if fa >= 3 and fb >= 3:
                        sg = min(math.log2(fa + 1.0), math.log2(fb + 1.0))
                        if sg > split_merge_gain:
                            split_merge_gain = sg

        for idx in range(len(tt) - 1):
            w1, w2 = tt[idx], tt[idx + 1]
            if wlm.uni.get(w1, 0) <= 2 or wlm.uni.get(w2, 0) <= 2:
                merged = w1 + w2
                fm = wlm.uni.get(merged, 0)
                if fm >= 3:
                    mg = math.log2(fm + 1.0) - min(
                        math.log2(wlm.uni.get(w1, 0) + 1.0),
                        math.log2(wlm.uni.get(w2, 0) + 1.0),
                    )
                    if mg > split_merge_gain:
                        split_merge_gain = mg

        f["typo_oov_has_edit1"] = oov_has_edit1
        f["typo_freq_gain"] = best_freq_gain
        f["typo_clm_gain"] = best_clm_gain
        f["typo_ctx_gain"] = best_ctx_gain
        f["typo_align_gain"] = best_align_gain
        f["typo_joint_score"] = best_joint
        f["typo_split_merge_gain"] = split_merge_gain

        # =====================================================================
        # CHANNEL 3: ACTIVE-ANCHOR RELATIONAL PROFILING (RSA + FIXED NCD ECHO)
        # =====================================================================
        vs_c = self.vec_src.transform([s_raw])
        vt_c = self.vec_tgt.transform([t_raw])
        sim_s = (self.X_src @ vs_c.T).toarray().ravel()
        sim_t = (self.X_tgt @ vt_c.T).toarray().ravel()

        vs_w = self.wvec_src.transform([s_raw])
        vt_w = self.wvec_tgt.transform([t_raw])
        wsim_s = (self.WX_src @ vs_w.T).toarray().ravel()
        wsim_t = (self.WX_tgt @ vt_w.T).toarray().ravel()

        k_top = min(32, len(sim_s))
        if k_top >= 8:
            top_s = np.argpartition(sim_s, -k_top)[-k_top:]
            top_s = top_s[np.argsort(sim_s[top_s])[::-1]]
            top_t = np.argpartition(sim_t, -k_top)[-k_top:]
            top_t = top_t[np.argsort(sim_t[top_t])[::-1]]

            fwd_idx = np.concatenate([top_s, self.contrast_idx])
            rev_idx = np.concatenate([top_t, self.contrast_idx])

            f["rsa_fwd_spearman"] = safe_spearman(sim_s[fwd_idx], sim_t[fwd_idx])
            f["rsa_fwd_pearson"] = safe_pearson(sim_s[fwd_idx], sim_t[fwd_idx])
            f["rsa_fwd_echo_gap"] = float(np.mean(sim_t[top_s[:16]]) - np.mean(sim_t[self.contrast_idx]))
            f["rsa_fwd_top5_tgt"] = float(np.mean(sim_t[top_s[:5]]))
            f["rsa_fwd_max_tgt"] = float(np.max(sim_t[top_s[:16]]))

            f["rsa_rev_spearman"] = safe_spearman(sim_t[rev_idx], sim_s[rev_idx])
            f["rsa_rev_pearson"] = safe_pearson(sim_t[rev_idx], sim_s[rev_idx])
            f["rsa_rev_echo_gap"] = float(np.mean(sim_s[top_t[:16]]) - np.mean(sim_s[self.contrast_idx]))
            f["rsa_rev_top1_tgt"] = float(sim_t[top_t[0]])
            f["rsa_rev_top1_src"] = float(sim_s[top_t[0]])
            f["rsa_rev_top1_gap"] = float(sim_t[top_t[0]] - sim_s[top_t[0]])

            wtop_s = np.argpartition(wsim_s, -k_top)[-k_top:]
            wtop_t = np.argpartition(wsim_t, -k_top)[-k_top:]
            wfwd = np.concatenate([wtop_s, self.contrast_idx])
            wrev = np.concatenate([wtop_t, self.contrast_idx])
            f["rsa_w_fwd_pearson"] = safe_pearson(wsim_s[wfwd], wsim_t[wfwd])
            f["rsa_w_rev_pearson"] = safe_pearson(wsim_t[wrev], wsim_s[wrev])
            f["rsa_w_fwd_echo"] = float(np.mean(wsim_t[wtop_s[:16]]) - np.mean(wsim_t[self.contrast_idx]))
            f["rsa_w_rev_echo"] = float(np.mean(wsim_s[wtop_t[:16]]) - np.mean(wsim_s[self.contrast_idx]))

            set_s20 = set(top_s[:20].tolist())
            set_t20 = set(top_t[:20].tolist())
            f["rsa_jaccard20"] = len(set_s20 & set_t20) / max(1, len(set_s20 | set_t20))

            anc_top = top_s[:8]
            anc_neg = self.contrast_idx[:8]
            anc_all = np.concatenate([anc_top, anc_neg])
            ncd_s = []
            ncd_t = []
            for ai in anc_all:
                sa_txt = self.src_texts[int(ai)]
                ta_txt = self.tgt_texts[int(ai)]
                cs_a = self._c_src(sa_txt)
                ct_a = self._c_tgt(ta_txt)
                cs_ab = self._c_src(sa_txt + "\n" + s_raw)
                ct_ab = self._c_tgt(ta_txt + "\n" + t_raw)
                ncd_s.append((cs_a + c_src - cs_ab) / max(1.0, min(cs_a, c_src)))
                ncd_t.append((ct_a + c_tgt - ct_ab) / max(1.0, min(ct_a, c_tgt)))
            ncd_s_arr = np.array(ncd_s, dtype=np.float64)
            ncd_t_arr = np.array(ncd_t, dtype=np.float64)
            f["ncd_spearman"] = safe_spearman(ncd_s_arr, ncd_t_arr)
            f["ncd_pearson"] = safe_pearson(ncd_s_arr, ncd_t_arr)
            f["ncd_echo_gap"] = float(np.mean(ncd_t_arr[:8]) - np.mean(ncd_t_arr[8:]))
        else:
            for k in (
                "rsa_fwd_spearman", "rsa_fwd_pearson", "rsa_fwd_echo_gap", "rsa_fwd_top5_tgt",
                "rsa_fwd_max_tgt", "rsa_rev_spearman", "rsa_rev_pearson", "rsa_rev_echo_gap",
                "rsa_rev_top1_tgt", "rsa_rev_top1_src", "rsa_rev_top1_gap",
                "rsa_w_fwd_pearson", "rsa_w_rev_pearson", "rsa_w_fwd_echo", "rsa_w_rev_echo",
                "rsa_jaccard20", "ncd_spearman", "ncd_pearson", "ncd_echo_gap",
            ):
                f[k] = 0.0

        # =====================================================================
        # CHANNEL 4: STRUCTURAL & NUMERIC INVARIANTS
        # =====================================================================
        f["struct_char_ratio"] = len(t_nfkc) / (len(s_raw) + 1.0)
        f["struct_word_ratio"] = len(tt) / (len(st) + 1.0)
        f["struct_punct_ratio"] = len(PUNCT_RE.findall(t_raw)) / (len(PUNCT_RE.findall(s_raw)) + 1.0)
        rep_s = 1.0 - (len(s_uniq) / n_s)
        rep_t = 1.0 - (len(t_uniq) / n_t)
        f["struct_repeat_diff"] = rep_t - rep_s

        sd = set(DIGIT_RE.findall(s_raw))
        td = set(DIGIT_RE.findall(t_raw))
        f["struct_digit_break"] = (1.0 if (sd ^ td) else 0.0) * self.digit_rate
        snum = {w for w in st if w in NUM_WORDS}
        tnum = {w for w in tt if w in NUM_WORDS}
        f["struct_numword_break"] = (1.0 if (snum and snum != tnum) else 0.0) * self.num_rate

        # =====================================================================
        # CHANNEL 5: OPTIONAL EXACT LOOKUP (SEPARATED FOR PURE-UNIVERSAL ABLATION)
        # =====================================================================
        sn = norm_space(s_raw)
        tn = norm_space(t_raw)
        owners_g = self.by_gold.get(tn)
        is_other_g = 1.0 if (owners_g and any(o != sn for o in owners_g)) else 0.0
        fd = fold_alnum(t_raw)
        owners_f = self.by_fold.get(fd) if fd else None
        is_other_f = 1.0 if (owners_f and any(o != sn for o in owners_f)) else 0.0
        is_graft_20 = 0.0
        if len(fd) >= 24:
            for gf, gs in self.long_folds:
                if gs != sn and gf != fd and gf in fd and len(fd) - len(gf) >= 4:
                    is_graft_20 = 1.0
                    break
        f["lookup_other_gold"] = max(is_other_g, is_other_f)
        f["lookup_graft_20"] = is_graft_20

        return f

    def extract(self, source: str, candidate: str) -> dict[str, float]:
        raw = self.extract_raw(source, candidate)
        out = dict(raw)
        for k, v in raw.items():
            if k.startswith("lookup_") or k == "struct_is_empty":
                continue
            mu = self.cal_mu.get(k)
            sd = self.cal_sd.get(k)
            if mu is not None and sd is not None:
                z = (v - mu) / sd
                out[f"z_{k}"] = max(-15.0, min(15.0, z))
            else:
                out[f"z_{k}"] = 0.0
        return out
