"""Universal multi-channel relational, noisy-channel, subword-alignment & LOTO engine (v2)."""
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


def skip1_char_3grams(text: str) -> list[str]:
    """Gapped/skip-1 character 3-grams: (c0,c2,c3) and (c0,c1,c3) for morphological resonance."""
    s = " " + norm_space(text) + " "
    L = len(s)
    if L < 4:
        return [s]
    out = [s[i] + s[i + 2] + s[i + 3] for i in range(L - 3)]
    out.extend(s[i] + s[i + 1] + s[i + 3] for i in range(L - 3))
    return out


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


def evenly_sample(items: list, max_n: int) -> list:
    if len(items) <= max_n:
        return items
    step = len(items) / max_n
    return [items[int(i * step)] for i in range(max_n)]


class UnsupervisedSubwordSegmenter:
    """Fast language-agnostic morphology segmenter via type-frequency affix discovery + chunking."""

    def __init__(self, tok_lists: list[list[str]], min_types: int = 12, max_affixes: int = 350):
        vocab = set()
        for toks in tok_lists:
            vocab.update(toks)
        pref_types: Counter[str] = Counter()
        suff_types: Counter[str] = Counter()
        for w in vocab:
            lw = len(w)
            if lw >= 5:
                for k in (2, 3, 4):
                    if lw - k >= 3:
                        pref_types[w[:k]] += 1
                        suff_types[w[-k:]] += 1
        eff_min = min_types if len(vocab) >= 1500 else max(4, len(vocab) // 150)
        self.prefixes = {p for p, c in pref_types.most_common(max_affixes) if c >= eff_min}
        self.suffixes = {s for s, c in suff_types.most_common(max_affixes) if c >= eff_min}
        self._cache: dict[str, tuple[str, ...]] = {}

    def segment_word(self, w: str) -> tuple[str, ...]:
        cached = self._cache.get(w)
        if cached is not None:
            return cached
        lw = len(w)
        if lw <= 4:
            res = (w,)
            self._cache[w] = res
            return res

        parts: list[str] = []
        stem = w
        # Strip at most one productive prefix (longest match)
        for k in (4, 3, 2):
            if len(stem) - k >= 3 and stem[:k] in self.prefixes:
                parts.append(f">{stem[:k]}")
                stem = stem[k:]
                break
        # Strip at most one productive suffix (longest match)
        suff = None
        for k in (4, 3, 2):
            if len(stem) - k >= 3 and stem[-k:] in self.suffixes:
                suff = f"<{stem[-k:]}"
                stem = stem[:-k]
                break
        # Chunk long stems into reusable 4-char pieces
        if len(stem) <= 6:
            parts.append(stem)
        else:
            pos = 0
            ls = len(stem)
            while pos < ls:
                rem = ls - pos
                if rem <= 5:
                    parts.append(stem[pos:])
                    break
                parts.append(stem[pos:pos + 4])
                pos += 4
        if suff is not None:
            parts.append(suff)
        res = tuple(parts)
        if len(self._cache) < 100000:
            self._cache[w] = res
        return res

    def segment_tokens(self, toks: list[str]) -> list[str]:
        out: list[str] = []
        seg = self.segment_word
        for w in toks:
            out.extend(seg(w))
        return out


class CharLM:
    """Fast codepoint-level interpolated n-gram LM (Witten-Bell backoff), forward or reversed."""

    def __init__(self, texts: list[str], order: int = 5, reverse: bool = False, max_texts: int = 12000):
        self.order = order
        self.reverse = reverse
        texts = evenly_sample(texts, max_texts)

        # Plain dicts are ~3x faster than defaultdict(Counter) in inner loops
        counts: list[dict[str, dict[str, int]]] = [{} for _ in range(order)]
        unigram: dict[str, int] = {}
        total_chars = 0
        grams3: set[str] = set()
        grams4: set[str] = set()
        collect_grams = not reverse

        pad = "\x02" * (order - 1)
        om1 = order - 1
        for raw in texts:
            t = unicodedata.normalize("NFKC", raw or "")
            if not t:
                continue
            if collect_grams:
                lt = len(t)
                if lt >= 3:
                    for i in range(lt - 2):
                        grams3.add(t[i:i + 3])
                if lt >= 4:
                    for i in range(lt - 3):
                        grams4.add(t[i:i + 4])
            if reverse:
                t = t[::-1]
            s = pad + t + "\x03"
            L = len(s)
            for i in range(om1, L):
                ch = s[i]
                unigram[ch] = unigram.get(ch, 0) + 1
                total_chars += 1
                for k in range(1, order):
                    ctx = s[i - k:i]
                    ck = counts[k]
                    cdict = ck.get(ctx)
                    if cdict is None:
                        ck[ctx] = {ch: 1}
                    else:
                        cdict[ch] = cdict.get(ch, 0) + 1

        self.counts = counts
        self.totals: list[dict[str, int]] = [
            {ctx: sum(cd.values()) for ctx, cd in counts[k].items()}
            for k in range(order)
        ]
        self.unigram = unigram
        self.total_chars = total_chars
        self.vocab_size = max(1, len(unigram))
        self.grams3 = grams3
        self.grams4 = grams4

    def char_surprisals(self, text: str) -> list[float]:
        t = unicodedata.normalize("NFKC", text or "")
        if not t:
            return [10.0]
        if self.reverse:
            t = t[::-1]
        order = self.order
        s = "\x02" * (order - 1) + t + "\x03"
        out: list[float] = []
        uni_get = self.unigram.get
        counts = self.counts
        totals = self.totals
        v_denom = self.total_chars + 1.5 * self.vocab_size
        log2 = math.log2
        for i in range(order - 1, len(s)):
            ch = s[i]
            p = (uni_get(ch, 0) + 0.5) / v_denom
            for k in range(1, order):
                ctx = s[i - k:i]
                tot = totals[k].get(ctx)
                if tot:
                    cdict = counts[k][ctx]
                    uniq = len(cdict)
                    lam = tot / (tot + uniq + 1.0)
                    c = cdict.get(ch, 0)
                    p = lam * (c / tot) + (1.0 - lam) * p
            out.append(-log2(p if p > 1e-12 else 1e-12))
        return out

    def word_surprisal(self, word: str) -> float:
        return sum(self.char_surprisals(f" {word} "))


class BidiWordLM:
    """Fast bidirectional word unigram+bigram+trigram LM + reverse bridge index + SymSpell 1-edit."""

    def __init__(self, tok_lists: list[list[str]]):
        self.uni: Counter[str] = Counter()
        self.bi: dict[str, dict[str, int]] = defaultdict(dict)
        self.bi_tot: dict[str, int] = defaultdict(int)
        self.tri: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
        self.tri_tot: dict[tuple[str, str], int] = defaultdict(int)

        self.rev_bi: dict[str, dict[str, int]] = defaultdict(dict)
        self.rev_bi_tot: dict[str, int] = defaultdict(int)
        self.rev_tri: dict[tuple[str, str], dict[str, int]] = defaultdict(dict)
        self.rev_tri_tot: dict[tuple[str, str], int] = defaultdict(int)

        self.total_toks = 0

        for toks in tok_lists:
            # Forward
            seq = ["<BOS>", "<BOS>"] + toks + ["<EOS>"]
            for i in range(2, len(seq)):
                w = seq[i]
                p1 = seq[i - 1]
                p2 = seq[i - 2]
                self.uni[w] += 1
                self.total_toks += 1
                bd = self.bi[p1]
                bd[w] = bd.get(w, 0) + 1
                self.bi_tot[p1] += 1
                tk = (p2, p1)
                td = self.tri[tk]
                td[w] = td.get(w, 0) + 1
                self.tri_tot[tk] += 1

            # Backward (right-to-left)
            rseq = ["<EOS>", "<EOS>"] + toks[::-1] + ["<BOS>"]
            for i in range(2, len(rseq)):
                w = rseq[i]
                n1 = rseq[i - 1]
                n2 = rseq[i - 2]
                rbd = self.rev_bi[n1]
                rbd[w] = rbd.get(w, 0) + 1
                self.rev_bi_tot[n1] += 1
                rtk = (n2, n1)
                rtd = self.rev_tri[rtk]
                rtd[w] = rtd.get(w, 0) + 1
                self.rev_tri_tot[rtk] += 1

        self.vocab_size = max(1, len(self.uni))
        self._uni_denom = self.total_toks + 0.1 * (self.vocab_size + 1)

        # SymSpell 1-delete index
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
        p1 = (self.uni.get(curr, 0) + 0.1) / self._uni_denom
        tot = self.bi_tot.get(prev, 0)
        if tot > 0:
            cdict = self.bi[prev]
            lam = tot / (tot + len(cdict) + 1.0)
            p2 = lam * (cdict.get(curr, 0) / tot) + (1.0 - lam) * p1
            return p2 if p2 > 1e-12 else 1e-12
        return p1 if p1 > 1e-12 else 1e-12

    def prob_tri(self, p2: str, p1: str, curr: str) -> float:
        pb = self.prob_bi(p1, curr)
        key = (p2, p1)
        tot = self.tri_tot.get(key, 0)
        if tot > 0:
            cdict = self.tri[key]
            lam = tot / (tot + len(cdict) + 1.0)
            p3 = lam * (cdict.get(curr, 0) / tot) + (1.0 - lam) * pb
            return p3 if p3 > 1e-12 else 1e-12
        return pb

    def prob_rev_bi(self, nxt: str, curr: str) -> float:
        p1 = (self.uni.get(curr, 0) + 0.1) / self._uni_denom
        tot = self.rev_bi_tot.get(nxt, 0)
        if tot > 0:
            cdict = self.rev_bi[nxt]
            lam = tot / (tot + len(cdict) + 1.0)
            p2 = lam * (cdict.get(curr, 0) / tot) + (1.0 - lam) * p1
            return p2 if p2 > 1e-12 else 1e-12
        return p1 if p1 > 1e-12 else 1e-12

    def prob_rev_tri(self, n2: str, n1: str, curr: str) -> float:
        pb = self.prob_rev_bi(n1, curr)
        key = (n2, n1)
        tot = self.rev_tri_tot.get(key, 0)
        if tot > 0:
            cdict = self.rev_tri[key]
            lam = tot / (tot + len(cdict) + 1.0)
            p3 = lam * (cdict.get(curr, 0) / tot) + (1.0 - lam) * pb
            return p3 if p3 > 1e-12 else 1e-12
        return pb

    def bridge_candidates(self, left_w: str, right_w: str, top_k: int = 25) -> list[str]:
        """Fast top-K bridge words w* in bi[left_w] ∩ rev_bi[right_w] ranked by c_left * c_right."""
        dl = self.bi.get(left_w)
        dr = self.rev_bi.get(right_w)
        if not dl or not dr:
            return []
        if len(dl) > len(dr):
            small, large = dr, dl
        else:
            small, large = dl, dr
        scored = []
        for w, c1 in small.items():
            if w in ("<BOS>", "<EOS>"):
                continue
            c2 = large.get(w)
            if c2:
                scored.append((c1 * c2, w))
        if not scored:
            return []
        if len(scored) > top_k:
            scored.sort(key=lambda x: x[0], reverse=True)
            scored = scored[:top_k]
        return [w for _, w in scored]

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
    """Fast bidirectional IBM Model 1 (P(t|s) and P(s|t)) with NULL token + top-K expectations."""

    def __init__(self, pairs: list[tuple[list[str], list[str]]], n_iter: int = 4, max_pairs: int = 12000):
        pairs = evenly_sample(pairs, max_pairs)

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
        self.top2_t_for_s: dict[str, list[tuple[str, float]]] = {}
        for s, tmap in self.t_given_s.items():
            if s == "<NULL>" or not tmap:
                continue
            top_items = sorted(tmap.items(), key=lambda kv: kv[1], reverse=True)[:2]
            self.best_t_for_s[s] = top_items[0]
            self.top2_t_for_s[s] = top_items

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
        """Vectorized NumPy COO-edge exact IBM Model 1 EM (~12x faster than Python dicts)."""
        s_vocab: dict[str, int] = {"<NULL>": 0}
        t_vocab: dict[str, int] = {}
        s_idx_list: list[np.ndarray] = []
        t_idx_list: list[np.ndarray] = []
        for src, tgt in pairs:
            if not src or not tgt:
                continue
            sa = [0]
            for w in src:
                i = s_vocab.get(w)
                if i is None:
                    i = len(s_vocab)
                    s_vocab[w] = i
                sa.append(i)
            ta = []
            for w in tgt:
                i = t_vocab.get(w)
                if i is None:
                    i = len(t_vocab)
                    t_vocab[w] = i
                ta.append(i)
            s_idx_list.append(np.array(sa, dtype=np.int32))
            t_idx_list.append(np.array(ta, dtype=np.int32))

        n_s, n_t = len(s_vocab), len(t_vocab)
        if n_t == 0 or not s_idx_list:
            return {}

        s_parts: list[np.ndarray] = []
        t_parts: list[np.ndarray] = []
        occ_parts: list[np.ndarray] = []
        occ_base = 0
        for sa, ta in zip(s_idx_list, t_idx_list):
            ls, lt = len(sa), len(ta)
            s_parts.append(np.repeat(sa, lt))
            t_parts.append(np.tile(ta, ls))
            occ_parts.append(np.tile(np.arange(occ_base, occ_base + lt, dtype=np.int32), ls))
            occ_base += lt

        s_edge = np.concatenate(s_parts)
        t_edge = np.concatenate(t_parts)
        occ = np.concatenate(occ_parts)
        keys = s_edge.astype(np.int64) * n_t + t_edge.astype(np.int64)
        uniq_keys, pair_id = np.unique(keys, return_inverse=True)
        pair_s = (uniq_keys // n_t).astype(np.int32)
        pair_t = (uniq_keys % n_t).astype(np.int32)
        n_pairs = len(uniq_keys)

        # Co-occurrence initialization
        counts = np.bincount(pair_id, minlength=n_pairs).astype(np.float64)
        s_tot = np.bincount(pair_s, weights=counts, minlength=n_s)
        probs = counts / np.maximum(s_tot[pair_s], 1e-12)

        for _ in range(n_iter):
            p_edge = probs[pair_id]
            z = np.bincount(occ, weights=p_edge, minlength=occ_base)
            post = p_edge / np.maximum(z[occ], 1e-12)
            counts = np.bincount(pair_id, weights=post, minlength=n_pairs)
            s_tot = np.bincount(pair_s, weights=counts, minlength=n_s)
            probs = counts / np.maximum(s_tot[pair_s], 1e-12)

        inv_s = [""] * n_s
        for w, i in s_vocab.items():
            inv_s[i] = w
        inv_t = [""] * n_t
        for w, i in t_vocab.items():
            inv_t[i] = w

        keep = np.flatnonzero(probs >= 1e-4)
        out: dict[str, dict[str, float]] = {}
        for idx in keep.tolist():
            sw = inv_s[pair_s[idx]]
            d = out.get(sw)
            if d is None:
                out[sw] = {inv_t[pair_t[idx]]: float(probs[idx])}
            else:
                d[inv_t[pair_t[idx]]] = float(probs[idx])
        return out


class LanguageModelPackV2:
    """All per-language unsupervised corpus models (zero label exposure) + Relational Tensors."""

    def __init__(self, rows: list[dict[str, str]], fit_cal: bool = True):
        self.rows = [r for r in rows if (r.get("source") or "").strip() and (r.get("gold") or "").strip()]
        self.src_texts = [r["source"] for r in self.rows]
        self.tgt_texts = [r["gold"] for r in self.rows]
        self.src_toks = [tokenize(s) for s in self.src_texts]
        self.tgt_toks = [tokenize(t) for t in self.tgt_texts]

        # Word-level bidirectional IBM1 (capped at 10,000 evenly-sampled pairs)
        self.ibm1 = BidirectionalIBM1(list(zip(self.src_toks, self.tgt_toks)), n_iter=4, max_pairs=10000)

        # Unsupervised morphology/subword segmenters + Subword Bidirectional IBM1 (capped at 8,000)
        self.src_subseg = UnsupervisedSubwordSegmenter(self.src_toks)
        self.tgt_subseg = UnsupervisedSubwordSegmenter(self.tgt_toks)
        sub_pairs_idx = evenly_sample(list(range(len(self.rows))), 8000)
        sub_pairs = [
            (self.src_subseg.segment_tokens(self.src_toks[i]), self.tgt_subseg.segment_tokens(self.tgt_toks[i]))
            for i in sub_pairs_idx
        ]
        self.sub_ibm1 = BidirectionalIBM1(sub_pairs, n_iter=4, max_pairs=8000)

        # Bidirectional Char 5-gram LM (capped at 10,000 evenly-sampled verses)
        self.tgt_clm_fwd = CharLM(self.tgt_texts, order=5, reverse=False, max_texts=10000)
        self.tgt_clm_bwd = CharLM(self.tgt_texts, order=5, reverse=True, max_texts=10000)
        self.src_clm_fwd = CharLM(self.src_texts, order=5, reverse=False, max_texts=10000)

        # Bidirectional Word LM + Reverse Bridge Index + SymSpell
        self.tgt_wlm = BidiWordLM(self.tgt_toks)

        # zstd domain compression models
        src_bytes = [unicodedata.normalize("NFKC", s).encode("utf-8") for s in self.src_texts if len(s) >= 8]
        tgt_bytes = [unicodedata.normalize("NFKC", t).encode("utf-8") for t in self.tgt_texts if len(t) >= 8]
        self.zstd_src = self._build_zstd(src_bytes)
        self.zstd_tgt = self._build_zstd(tgt_bytes)
        self.z0_src = len(self.zstd_src.compress(b""))
        self.z0_tgt = len(self.zstd_tgt.compress(b""))

        # Precompute per-anchor scale-free length & compression ratios for Relational Tensors
        self.anc_log_len_ratio = np.array(
            [math.log((len(unicodedata.normalize("NFKC", t)) + 1.0) / (len(s) + 1.0))
             for s, t in zip(self.src_texts, self.tgt_texts)],
            dtype=np.float32,
        )
        self.anc_log_comp_ratio = np.array(
            [math.log((self._c_tgt(t) + 1.0) / (self._c_src(s) + 1.0))
             for s, t in zip(self.src_texts, self.tgt_texts)],
            dtype=np.float32,
        )

        # Multi-granularity TF-IDF RSA indices (CSC float32 for ~95x faster single-query dot!)
        self.vec_src = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32)
        self.vec_tgt = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32)
        self.X_src = self.vec_src.fit_transform(self.src_texts)
        self.X_tgt = self.vec_tgt.fit_transform(self.tgt_texts)
        self.X_src_csc = self.X_src.tocsc()
        self.X_tgt_csc = self.X_tgt.tocsc()

        self.wvec_src = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, min_df=2, max_features=20000, dtype=np.float32)
        self.wvec_tgt = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True, min_df=2, max_features=20000, dtype=np.float32)
        self.WX_src = self.wvec_src.fit_transform(self.src_texts)
        self.WX_tgt = self.wvec_tgt.fit_transform(self.tgt_texts)
        self.WX_src_csc = self.WX_src.tocsc()
        self.WX_tgt_csc = self.WX_tgt.tocsc()

        self.svec_src = TfidfVectorizer(analyzer=skip1_char_3grams, sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32)
        self.svec_tgt = TfidfVectorizer(analyzer=skip1_char_3grams, sublinear_tf=True, min_df=2, max_features=30000, dtype=np.float32)
        self.SX_src = self.svec_src.fit_transform(self.src_texts)
        self.SX_tgt = self.svec_tgt.fit_transform(self.tgt_texts)
        self.SX_src_csc = self.SX_src.tocsc()
        self.SX_tgt_csc = self.SX_tgt.tocsc()

        n = len(self.rows)
        self.contrast_idx = np.linspace(0, max(0, n - 1), min(32, n), dtype=int)

        # Numeric invariants & exact lookup maps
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
            sub_pack = LanguageModelPackV2(train_sub, fit_cal=False)
            feats_list = [sub_pack.extract_raw(r["source"], r["gold"], return_tensor=False)[0] for r in cal_rows]
            keys = list(feats_list[0].keys())
            for k in keys:
                vals = np.array([f[k] for f in feats_list], dtype=np.float64)
                self.cal_mu[k] = float(np.mean(vals))
                sd = float(np.std(vals))
                self.cal_sd[k] = sd if sd > 1e-6 else 1.0

    @staticmethod
    def _build_zstd(samples: list[bytes]) -> zstd.ZstdCompressor:
        try:
            samples = evenly_sample(samples, 3000)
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

    def _subword_alignment_features(self, st: list[str], tt: list[str]) -> dict[str, float]:
        """Subword/morphology-aware bidirectional IBM1 + positional diagonal distortion & coverage."""
        sub = self.sub_ibm1
        ss = self.src_subseg.segment_tokens(st)
        ts = self.tgt_subseg.segment_tokens(tt)
        out: dict[str, float] = {}

        if not ss or not ts:
            for k in (
                "subalign_fwd_mean", "subalign_fwd_idf_mean", "subalign_fwd_miss_max",
                "subalign_fwd_miss_idf_max", "subalign_fwd_miss_top2",
                "subalign_rev_mean", "subalign_rev_idf_mean", "subalign_rev_forgn_max",
                "subalign_rev_forgn_idf_max", "subalign_rev_forgn_top2",
                "subalign_sym_idf_sum", "subalign_graft_prod",
                "subalign_diag_dist_mean", "subalign_diag_dist_max", "subalign_diag_jump_max",
                "subalign_mono_inv_rate", "subalign_post_entropy_mean",
                "subalign_src_cov_frac", "subalign_tgt_cov_frac",
                "subalign_src_unaligned_run_max", "subalign_src_unaligned_run_frac",
                "subalign_tgt_unaligned_run_max", "subalign_tgt_unaligned_run_frac",
                "subalign_exp_subtok_resid",
            ):
                out[k] = -10.0 if ("mean" in k or "sum" in k) and "diag" not in k and "entropy" not in k else 0.0
            return out

        s_ext = ["<NULL>"] + ss
        t_ext = ["<NULL>"] + ts
        s_uniq = list(dict.fromkeys(ss))
        t_uniq = list(dict.fromkeys(ts))

        # Forward subword IBM1
        fwd_lps, fwd_idfs, fwd_miss, fwd_miss_idf = [], [], [], []
        for s in s_uniq:
            tmap = sub.t_given_s.get(s)
            idf = sub.src_idf.get(s, 5.0)
            if not tmap:
                lp = math.log(1e-5)
            else:
                p_avg = sum(tmap.get(t, 1e-5) for t in t_ext) / len(t_ext)
                lp = math.log(max(p_avg, 1e-6))
            fwd_lps.append(lp)
            fwd_idfs.append(idf)
            if sub.src_df.get(s, 0) >= 3 and s in sub.best_t_for_s:
                _, conf = sub.best_t_for_s[s]
                have_p = max((tmap.get(t, 0.0) for t in t_uniq), default=0.0) if tmap else 0.0
                m = max(0.0, conf - have_p)
                fwd_miss.append(m)
                fwd_miss_idf.append(m * idf)

        fwd_miss.sort(reverse=True)
        out["subalign_fwd_mean"] = float(np.mean(fwd_lps))
        out["subalign_fwd_idf_mean"] = float(np.average(fwd_lps, weights=fwd_idfs))
        out["subalign_fwd_miss_max"] = fwd_miss[0] if fwd_miss else 0.0
        out["subalign_fwd_miss_top2"] = sum(fwd_miss[:2]) if fwd_miss else 0.0
        out["subalign_fwd_miss_idf_max"] = max(fwd_miss_idf) if fwd_miss_idf else 0.0

        # Reverse subword IBM1
        rev_lps, rev_idfs, rev_for, rev_for_idf = [], [], [], []
        for t in t_uniq:
            smap = sub.s_given_t.get(t)
            idf = sub.tgt_idf.get(t, 5.0)
            if not smap:
                lp = math.log(1e-5)
            else:
                p_avg = sum(smap.get(s, 1e-5) for s in s_ext) / len(s_ext)
                lp = math.log(max(p_avg, 1e-6))
            rev_lps.append(lp)
            rev_idfs.append(idf)
            if sub.tgt_df.get(t, 0) >= 3 and t in sub.best_s_for_t:
                _, conf = sub.best_s_for_t[t]
                have_p = max((smap.get(s, 0.0) for s in s_uniq), default=0.0) if smap else 0.0
                fg = max(0.0, conf - have_p)
                rev_for.append(fg)
                rev_for_idf.append(fg * idf)

        rev_for.sort(reverse=True)
        out["subalign_rev_mean"] = float(np.mean(rev_lps))
        out["subalign_rev_idf_mean"] = float(np.average(rev_lps, weights=rev_idfs))
        out["subalign_rev_forgn_max"] = rev_for[0] if rev_for else 0.0
        out["subalign_rev_forgn_top2"] = sum(rev_for[:2]) if rev_for else 0.0
        out["subalign_rev_forgn_idf_max"] = max(rev_for_idf) if rev_for_idf else 0.0
        out["subalign_sym_idf_sum"] = out["subalign_fwd_idf_mean"] + out["subalign_rev_idf_mean"]
        out["subalign_graft_prod"] = out["subalign_fwd_miss_max"] * out["subalign_rev_forgn_max"]

        # Symmetrized alignment matrix A[i, j] = sqrt(P(t_j|s_i) * P(s_i|t_j)) for diagonal & coverage
        ns, nt = len(ss), len(ts)
        # Cap matrix dimension for ultra-long malformed strings
        ns_c = min(ns, 120)
        nt_c = min(nt, 120)
        ss_c = ss[:ns_c]
        ts_c = ts[:nt_c]
        A = np.full((ns_c, nt_c), 1e-5, dtype=np.float64)
        for i, s in enumerate(ss_c):
            tmap = sub.t_given_s.get(s)
            if not tmap:
                continue
            for j, t in enumerate(ts_c):
                p_ts = tmap.get(t, 0.0)
                if p_ts > 0.0:
                    smap = sub.s_given_t.get(t)
                    p_st = smap.get(s, 1e-5) if smap else 1e-5
                    A[i, j] = math.sqrt(p_ts * p_st)

        # Posterior over source positions given each target subword j (with small NULL floor)
        null_floor = 0.015
        col_sums = A.sum(axis=0) + null_floor
        P_s_given_t = A / col_sums[None, :]  # (ns_c, nt_c)
        non_null_t = A.sum(axis=0) / col_sums  # (nt_c,)

        s_pos = (np.arange(ns_c, dtype=np.float64) + 0.5) / ns_c
        t_pos = (np.arange(nt_c, dtype=np.float64) + 0.5) / nt_c

        # Expected source position for each target token (normalized over non-null mass)
        P_norm = A / np.maximum(A.sum(axis=0, keepdims=True), 1e-12)
        exp_s_pos = P_norm.T @ s_pos  # (nt_c,)
        diag_dists = np.abs(t_pos - exp_s_pos)
        w_t = np.maximum(non_null_t, 0.05)
        out["subalign_diag_dist_mean"] = float(np.average(diag_dists, weights=w_t))
        out["subalign_diag_dist_max"] = float(np.max(diag_dists * non_null_t))

        # Adjacent diagonal jump & monotonicity inversions among confident alignments
        conf_mask = non_null_t >= 0.35
        conf_pos = exp_s_pos[conf_mask]
        if len(conf_pos) >= 2:
            diffs = np.diff(conf_pos)
            out["subalign_diag_jump_max"] = float(np.max(np.abs(diffs)))
            out["subalign_mono_inv_rate"] = float(np.mean(diffs < -0.20))
        else:
            out["subalign_diag_jump_max"] = 0.0
            out["subalign_mono_inv_rate"] = 0.0

        # Alignment posterior entropy (normalized by log(ns_c))
        ent = -np.sum(P_norm * np.log(np.maximum(P_norm, 1e-12)), axis=0)
        denom_ent = math.log(max(2, ns_c))
        out["subalign_post_entropy_mean"] = float(np.mean(ent) / denom_ent)

        # Source & target coverage + longest contiguous unaligned span
        row_sums = A.sum(axis=1) + null_floor
        non_null_s = A.sum(axis=1) / row_sums  # (ns_c,)
        s_cov = non_null_s >= 0.35
        t_cov = non_null_t >= 0.35
        out["subalign_src_cov_frac"] = float(np.mean(s_cov))
        out["subalign_tgt_cov_frac"] = float(np.mean(t_cov))

        def max_false_run(arr: np.ndarray) -> int:
            best = cur = 0
            for v in arr:
                if not v:
                    cur += 1
                    if cur > best:
                        best = cur
                else:
                    cur = 0
            return best

        s_run = max_false_run(s_cov)
        t_run = max_false_run(t_cov)
        out["subalign_src_unaligned_run_max"] = float(s_run)
        out["subalign_src_unaligned_run_frac"] = s_run / max(1, ns_c)
        out["subalign_tgt_unaligned_run_max"] = float(t_run)
        out["subalign_tgt_unaligned_run_frac"] = t_run / max(1, nt_c)

        exp_ts = sum(sub.exp_w.get(s, sub.global_w_ratio) for s in ss)
        out["subalign_exp_subtok_resid"] = (len(ts) - exp_ts) / math.sqrt(max(1.0, exp_ts))
        return out

    def extract_raw(
        self, source: str, candidate: str, return_tensor: bool = True
    ) -> tuple[dict[str, float], np.ndarray | None]:
        s_raw = source or ""
        t_raw = candidate or ""
        st = tokenize(s_raw)
        tt = tokenize(t_raw)
        n_s = max(1, len(st))
        n_t = max(1, len(tt))
        is_empty = 1.0 if not t_raw.strip() else 0.0
        t_nfkc = unicodedata.normalize("NFKC", t_raw)

        f: dict[str, float] = {"struct_is_empty": is_empty}

        # =====================================================================
        # CHANNEL 1: BIDIRECTIONAL WORD IBM1 + DOPPLER EXCLUSION
        # =====================================================================
        ibm = self.ibm1
        t_ext = ["<NULL>"] + tt
        s_ext = ["<NULL>"] + st
        t_uniq = list(dict.fromkeys(tt))
        s_uniq = list(dict.fromkeys(st))
        t_cnt = Counter(tt)

        fwd_lps: list[float] = []
        fwd_idf_w: list[float] = []
        fwd_miss_scores: list[float] = []
        fwd_miss_idf: list[float] = []
        fwd_miss_subword: list[float] = []
        have_p_by_s: dict[str, float] = {}
        missing_src_ranked: list[tuple[float, str]] = []

        for s in s_uniq:
            tmap = ibm.t_given_s.get(s)
            idf = ibm.src_idf.get(s, 5.0)
            if not tmap:
                lp = math.log(1e-5)
                have_p = 0.0
            else:
                p_avg = sum(tmap.get(t, 1e-5) for t in t_ext) / len(t_ext)
                lp = math.log(max(p_avg, 1e-6))
                have_p = max((tmap.get(t, 0.0) for t in t_uniq), default=0.0)
            have_p_by_s[s] = have_p
            fwd_lps.append(lp)
            fwd_idf_w.append(idf)

            df = ibm.src_df.get(s, 0)
            if df >= 3 and s in ibm.best_t_for_s:
                best_t, conf = ibm.best_t_for_s[s]
                miss = max(0.0, conf - have_p)
                fwd_miss_scores.append(miss)
                fwd_miss_idf.append(miss * idf)
                if miss > 0.08:
                    missing_src_ranked.append((miss * idf, s))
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

        rev_lps: list[float] = []
        rev_idf_w: list[float] = []
        rev_foreign: list[float] = []
        rev_foreign_idf: list[float] = []
        rev_foreign_subword: list[float] = []
        rev_lp_by_t: dict[str, float] = {}
        forgn_by_t: dict[str, float] = {}
        rev_sup_by_t: dict[str, float] = {}

        for t in t_uniq:
            smap = ibm.s_given_t.get(t)
            idf = ibm.tgt_idf.get(t, 5.0)
            if not smap:
                lp = math.log(1e-5)
                have_p = 0.0
            else:
                p_avg = sum(smap.get(s, 1e-5) for s in s_ext) / len(s_ext)
                lp = math.log(max(p_avg, 1e-6))
                have_p = max((smap.get(s, 0.0) for s in s_uniq), default=0.0)
            rev_lp_by_t[t] = lp
            rev_sup_by_t[t] = have_p
            rev_lps.append(lp)
            rev_idf_w.append(idf)

            df = ibm.tgt_df.get(t, 0)
            forgn_sw = 0.0
            if df >= 3 and t in ibm.best_s_for_t:
                best_s, conf = ibm.best_s_for_t[t]
                forgn = max(0.0, conf - have_p)
                rev_foreign.append(forgn)
                rev_foreign_idf.append(forgn * idf)
                if forgn > 0.1 and s_uniq:
                    max_jac = max(char_jaccard(best_s, s) for s in s_uniq)
                    forgn_sw = forgn * (1.0 - max_jac)
                else:
                    forgn_sw = forgn
                rev_foreign_subword.append(forgn_sw)
            forgn_by_t[t] = forgn_sw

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
        # CHANNEL 1B: SUBWORD/MORPHOLOGY IBM1 + DIAGONAL DISTORTION (subalign_*)
        # =====================================================================
        f.update(self._subword_alignment_features(st, tt))

        # =====================================================================
        # CHANNEL 2: BIDIRECTIONAL WORD + CHAR 5-GRAM LM (lm_* + blm_*) + ZSTD
        # =====================================================================
        wlm = self.tgt_wlm
        seq = ["<BOS>", "<BOS>"] + tt + ["<EOS>", "<EOS>"]
        m = len(tt)
        # Forward transitions i = 0..m (from seq[i+1] -> seq[i+2])
        bi_surps = []
        tri_surps = []
        rev_bi_surps = []
        rev_tri_surps = []
        unseen_bi = 0
        log2 = math.log2
        for i in range(m + 1):
            p2 = seq[i]
            p1 = seq[i + 1]
            cur = seq[i + 2]
            n1 = seq[i + 3] if (i + 3) < len(seq) else "<EOS>"
            pb = wlm.prob_bi(p1, cur)
            pt = wlm.prob_tri(p2, p1, cur)
            bi_surps.append(-log2(pb))
            tri_surps.append(-log2(pt))
            if wlm.bi.get(p1, {}).get(cur, 0) == 0:
                unseen_bi += 1
            # Reverse transition predicting p1 from (n1, cur)
            prb = wlm.prob_rev_bi(cur, p1)
            prt = wlm.prob_rev_tri(n1, cur, p1)
            rev_bi_surps.append(-log2(prb))
            rev_tri_surps.append(-log2(prt))

        bi_arr = np.array(bi_surps, dtype=np.float64) if bi_surps else np.array([15.0])
        tri_arr = np.array(tri_surps, dtype=np.float64) if tri_surps else np.array([15.0])
        rbi_arr = np.array(rev_bi_surps, dtype=np.float64) if rev_bi_surps else np.array([15.0])
        rtri_arr = np.array(rev_tri_surps, dtype=np.float64) if rev_tri_surps else np.array([15.0])
        bidi_bi_arr = 0.5 * (bi_arr + rbi_arr)
        bidi_tri_arr = 0.5 * (tri_arr + rtri_arr)

        f["lm_w_bi_mean"] = float(np.mean(bi_arr))
        f["lm_w_bi_max"] = float(np.max(bi_arr))
        f["lm_w_bi_spike"] = float(np.max(bi_arr) - np.median(bi_arr))
        f["lm_w_tri_mean"] = float(np.mean(tri_arr))
        f["lm_w_tri_max"] = float(np.max(tri_arr))
        f["lm_w_tri_spike"] = float(np.max(tri_arr) - np.median(tri_arr))
        f["lm_w_unseen_bi_frac"] = unseen_bi / max(1, len(bi_surps))

        f["blm_w_rev_bi_mean"] = float(np.mean(rbi_arr))
        f["blm_w_rev_bi_max"] = float(np.max(rbi_arr))
        f["blm_w_rev_bi_spike"] = float(np.max(rbi_arr) - np.median(rbi_arr))
        f["blm_w_rev_tri_mean"] = float(np.mean(rtri_arr))
        f["blm_w_rev_tri_max"] = float(np.max(rtri_arr))
        f["blm_w_rev_tri_spike"] = float(np.max(rtri_arr) - np.median(rtri_arr))
        f["blm_w_bidi_bi_mean"] = float(np.mean(bidi_bi_arr))
        f["blm_w_bidi_bi_max"] = float(np.max(bidi_bi_arr))
        f["blm_w_bidi_bi_spike"] = float(np.max(bidi_bi_arr) - np.median(bidi_bi_arr))
        f["blm_w_bidi_tri_mean"] = float(np.mean(bidi_tri_arr))
        f["blm_w_bidi_tri_max"] = float(np.max(bidi_tri_arr))
        f["blm_w_bidi_tri_spike"] = float(np.max(bidi_tri_arr) - np.median(bidi_tri_arr))

        if len(bi_surps) >= 2 and tt:
            word_ctx = [0.5 * (bi_surps[i] + bi_surps[i + 1]) for i in range(m)]
            bidi_ctx = [0.5 * (bidi_tri_arr[i] + bidi_tri_arr[i + 1]) for i in range(m)]
            f["lm_w_ctx_max"] = max(word_ctx)
            f["lm_w_ctx_spike"] = max(word_ctx) - float(np.median(word_ctx))
            f["blm_w_bidi_ctx_max"] = float(max(bidi_ctx))
            f["blm_w_bidi_ctx_spike"] = float(max(bidi_ctx) - float(np.median(bidi_ctx)))
        else:
            f["lm_w_ctx_max"] = 15.0
            f["lm_w_ctx_spike"] = 0.0
            f["blm_w_bidi_ctx_max"] = 15.0
            f["blm_w_bidi_ctx_spike"] = 0.0

        oov_cnt = sum(1 for w in tt if wlm.uni.get(w, 0) == 0)
        rare_cnt = sum(1 for w in tt if wlm.uni.get(w, 0) <= 1)
        f["lm_w_oov_cnt"] = float(oov_cnt)
        f["lm_w_oov_frac"] = oov_cnt / n_t
        f["lm_w_rare_cnt"] = float(rare_cnt)

        # Forward + Backward Char 5-gram LM
        t_cs_fwd = self.tgt_clm_fwd.char_surprisals(t_raw)
        t_cs_bwd = self.tgt_clm_bwd.char_surprisals(t_raw)
        s_cs = self.src_clm_fwd.char_surprisals(s_raw)
        t_arr = np.array(t_cs_fwd, dtype=np.float64)
        tb_arr = np.array(t_cs_bwd, dtype=np.float64)
        f["lm_c_bpc"] = float(np.mean(t_arr))
        f["lm_c_total_bits"] = float(np.sum(t_arr))
        f["lm_c_info_ratio"] = float(np.sum(t_arr)) / (float(np.sum(s_cs)) + 1.0)
        f["blm_c_bwd_bpc"] = float(np.mean(tb_arr))

        # Align character positions (exclude trailing <EOS> symbol)
        Lc = min(len(t_arr), len(tb_arr)) - 1
        if Lc >= 1:
            fwd_ch = t_arr[:Lc]
            bwd_ch = tb_arr[:Lc][::-1]
            bidi_ch = 0.5 * (fwd_ch + bwd_ch)
            asym_ch = np.abs(fwd_ch - bwd_ch)
            f["blm_c_bidi_bpc"] = float(np.mean(bidi_ch))
            f["blm_c_asym_mean"] = float(np.mean(asym_ch))
            f["blm_c_asym_max"] = float(np.max(asym_ch))
        else:
            bidi_ch = t_arr
            f["blm_c_bidi_bpc"] = float(np.mean(t_arr))
            f["blm_c_asym_mean"] = 0.0
            f["blm_c_asym_max"] = 0.0

        for prefix, arr in (("lm_c", t_arr), ("blm_c_bwd", tb_arr), ("blm_c_bidi", bidi_ch)):
            if len(arr) >= 4:
                win4 = np.convolve(arr, np.ones(4) / 4.0, mode="valid")
                f[f"{prefix}_win4_max"] = float(np.max(win4))
                f[f"{prefix}_win4_spike"] = float(np.max(win4) - np.median(win4))
            else:
                f[f"{prefix}_win4_max"] = float(np.max(arr))
                f[f"{prefix}_win4_spike"] = 0.0

        unseen3 = sum(1 for i in range(max(0, len(t_nfkc) - 2)) if t_nfkc[i:i + 3] not in self.tgt_clm_fwd.grams3)
        unseen4 = sum(1 for i in range(max(0, len(t_nfkc) - 3)) if t_nfkc[i:i + 4] not in self.tgt_clm_fwd.grams4)
        f["lm_c_unseen3"] = float(unseen3)
        f["lm_c_unseen4"] = float(unseen4)

        c_src = self._c_src(s_raw)
        c_tgt = self._c_tgt(t_raw)
        f["comp_ratio"] = c_tgt / (c_src + 1.0)
        f["comp_bpc"] = c_tgt / (len(t_nfkc) + 1.0)
        f["comp_log_diff"] = math.log(c_tgt + 1.0) - math.log(c_src + 1.0)

        # =====================================================================
        # CHANNEL 2B: BAYESIAN NOISY-CHANNEL EDIT-1 TYPO REPAIR (SYMSPELL, BIDI)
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
            next_w = tt[idx + 1] if idx + 1 < m else "<EOS>"
            base_clm = 0.5 * (self.tgt_clm_fwd.word_surprisal(w) + self.tgt_clm_bwd.word_surprisal(w))
            base_ctx = 0.5 * (
                log2(wlm.prob_bi(prev_w, w)) + log2(wlm.prob_bi(w, next_w))
                + log2(wlm.prob_rev_bi(next_w, w)) + log2(wlm.prob_rev_bi(w, prev_w))
            )
            base_al = max((ibm.s_given_t.get(w, {}).get(s, 0.0) for s in s_uniq), default=0.0)

            cands = wlm.edit1_candidates(w)
            if cands and wf == 0:
                oov_has_edit1 = 1.0
            for cand in cands:
                cfreq = wlm.uni.get(cand, 0)
                if cfreq <= wf:
                    continue
                fg = log2(cfreq + 1.0) - log2(wf + 1.0)
                cand_clm = 0.5 * (self.tgt_clm_fwd.word_surprisal(cand) + self.tgt_clm_bwd.word_surprisal(cand))
                cg = base_clm - cand_clm
                wg = 0.5 * (
                    log2(wlm.prob_bi(prev_w, cand)) + log2(wlm.prob_bi(cand, next_w))
                    + log2(wlm.prob_rev_bi(next_w, cand)) + log2(wlm.prob_rev_bi(cand, prev_w))
                ) - base_ctx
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
                        sg = min(log2(fa + 1.0), log2(fb + 1.0))
                        if sg > split_merge_gain:
                            split_merge_gain = sg

        for idx in range(m - 1):
            w1, w2 = tt[idx], tt[idx + 1]
            if wlm.uni.get(w1, 0) <= 2 or wlm.uni.get(w2, 0) <= 2:
                merged = w1 + w2
                fm = wlm.uni.get(merged, 0)
                if fm >= 3:
                    mg = log2(fm + 1.0) - min(log2(wlm.uni.get(w1, 0) + 1.0), log2(wlm.uni.get(w2, 0) + 1.0))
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
        # CHANNEL 2C: CROSS-LINGUAL NOISY-CHANNEL INFILL RECOVERY (infill_*)
        # =====================================================================
        missing_src_ranked.sort(key=lambda x: x[0], reverse=True)
        missing_cands_list: list[str] = []
        seen_mc: set[str] = set()
        for _, ms in missing_src_ranked[:6]:
            for cand_t, _p in ibm.top2_t_for_s.get(ms, ()):
                if cand_t not in ("<NULL>", "<BOS>", "<EOS>") and cand_t not in seen_mc:
                    seen_mc.add(cand_t)
                    missing_cands_list.append(cand_t)

        # Cache alignment recovery & reverse support for candidate words
        cand_rec_cache: dict[str, tuple[float, float, float]] = {}

        def cand_align_stats(cand_w: str) -> tuple[float, float, float]:
            hit = cand_rec_cache.get(cand_w)
            if hit is not None:
                return hit
            rec = 0.0
            for s in s_uniq:
                tmap = ibm.t_given_s.get(s)
                if tmap:
                    p_new = tmap.get(cand_w, 0.0)
                    diff = p_new - have_p_by_s[s]
                    if diff > 0.0:
                        rec += ibm.src_idf.get(s, 5.0) * diff
            smap = ibm.s_given_t.get(cand_w)
            rev_sup = max((smap.get(s, 0.0) for s in s_uniq), default=0.0) if smap else 0.0
            rec_sym = rec * (0.25 + rev_sup)
            res = (rec, rev_sup, rec_sym)
            cand_rec_cache[cand_w] = res
            return res

        infill_bi_max = 0.0
        infill_raw_max = -20.0
        infill_tri_max = 0.0
        infill_rec_max = 0.0
        infill_rec_sym_max = 0.0
        infill_rev_sup_max = 0.0
        infill_joint_gaps: list[float] = []
        infill_joint_raw_max = -20.0
        infill_joint_tri_max = 0.0
        infill_witness_cnt = 0
        infill_pure_bridge_joint_max = 0.0
        infill_bridge_freq_ratio_max = 0.0

        if m > 0:
            for g in range(m + 1):
                w_p2 = seq[g]
                w_p1 = seq[g + 1]
                w_n1 = seq[g + 2]
                w_n2 = seq[g + 3] if (g + 3) < len(seq) else "<EOS>"

                bridge_cands = wlm.bridge_candidates(w_p1, w_n1, top_k=18)
                bridge_set = set(bridge_cands)
                cands = list(bridge_cands)
                if missing_cands_list:
                    cset = set(cands)
                    for mc in missing_cands_list:
                        if mc not in cset:
                            cands.append(mc)
                            cset.add(mc)
                if not cands:
                    infill_joint_gaps.append(0.0)
                    continue

                base_bi_f = log2(wlm.prob_bi(w_p1, w_n1))
                base_bi_r = log2(wlm.prob_rev_bi(w_n1, w_p1))
                base_bi_sym = 0.5 * (base_bi_f + base_bi_r)
                direct_cnt = wlm.bi.get(w_p1, {}).get(w_n1, 0)
                dl_p1 = wlm.bi.get(w_p1, {})
                dr_n1 = wlm.rev_bi.get(w_n1, {})

                gap_best_joint = 0.0
                gap_witness = False
                top_for_tri: list[tuple[float, str, float, float]] = []
                for cw in cands:
                    f1 = log2(wlm.prob_bi(w_p1, cw))
                    f2 = log2(wlm.prob_bi(cw, w_n1))
                    r1 = log2(wlm.prob_rev_bi(w_n1, cw))
                    r2 = log2(wlm.prob_rev_bi(cw, w_p1))
                    bi_gain = 0.25 * (f1 + f2 + r1 + r2) - base_bi_sym
                    raw_gain = 0.5 * ((f1 + f2 - base_bi_f) + (r1 + r2 - base_bi_r))

                    rec, rev_sup, rec_sym = cand_align_stats(cw)
                    j_bi = 0.45 * bi_gain + 1.8 * rec_sym + 2.5 * rev_sup
                    j_raw = 0.35 * raw_gain + 2.0 * rec_sym + 2.0 * rev_sup

                    if cw in bridge_set:
                        pb_j = bi_gain * (0.35 + rec_sym + rev_sup)
                        if pb_j > infill_pure_bridge_joint_max:
                            infill_pure_bridge_joint_max = pb_j
                        b_min = min(dl_p1.get(cw, 0), dr_n1.get(cw, 0))
                        bf_ratio = log2(b_min + 1.0) - log2(direct_cnt + 1.0)
                        if bf_ratio > infill_bridge_freq_ratio_max:
                            infill_bridge_freq_ratio_max = bf_ratio

                    if bi_gain > infill_bi_max:
                        infill_bi_max = bi_gain
                    if raw_gain > infill_raw_max:
                        infill_raw_max = raw_gain
                    if rec > infill_rec_max:
                        infill_rec_max = rec
                    if rec_sym > infill_rec_sym_max:
                        infill_rec_sym_max = rec_sym
                    if rev_sup > infill_rev_sup_max:
                        infill_rev_sup_max = rev_sup
                    if j_bi > gap_best_joint:
                        gap_best_joint = j_bi
                    if j_raw > infill_joint_raw_max:
                        infill_joint_raw_max = j_raw
                    if bi_gain > 2.2 and rec_sym > 0.35:
                        gap_witness = True
                    top_for_tri.append((j_bi, cw, rec_sym, rev_sup))

                # Evaluate exact bidirectional trigram gain on top-4 candidates per gap
                if len(top_for_tri) > 4:
                    top_for_tri.sort(key=lambda x: x[0], reverse=True)
                    top_for_tri = top_for_tri[:4]
                base_tri_avg = 0.25 * (
                    log2(wlm.prob_tri(w_p2, w_p1, w_n1)) + log2(wlm.prob_tri(w_p1, w_n1, w_n2))
                    + log2(wlm.prob_rev_tri(w_n2, w_n1, w_p1)) + log2(wlm.prob_rev_tri(w_n1, w_p1, w_p2))
                )
                for _jb, cw, rec_sym, rev_sup in top_for_tri:
                    tri_avg = (
                        log2(wlm.prob_tri(w_p2, w_p1, cw))
                        + log2(wlm.prob_tri(w_p1, cw, w_n1))
                        + log2(wlm.prob_tri(cw, w_n1, w_n2))
                        + log2(wlm.prob_rev_tri(w_n2, w_n1, cw))
                        + log2(wlm.prob_rev_tri(w_n1, cw, w_p1))
                        + log2(wlm.prob_rev_tri(cw, w_p1, w_p2))
                    ) / 6.0
                    tri_gain = tri_avg - base_tri_avg
                    j_tri = 0.45 * tri_gain + 1.8 * rec_sym + 2.5 * rev_sup
                    if tri_gain > infill_tri_max:
                        infill_tri_max = tri_gain
                    if j_tri > infill_joint_tri_max:
                        infill_joint_tri_max = j_tri

                infill_joint_gaps.append(gap_best_joint)
                if gap_witness:
                    infill_witness_cnt += 1

        if infill_joint_gaps:
            ig_sorted = sorted(infill_joint_gaps, reverse=True)
            f["infill_joint_max"] = ig_sorted[0]
            f["infill_joint_top2_sum"] = sum(ig_sorted[:2])
            f["infill_joint_spike"] = ig_sorted[0] - float(np.median(infill_joint_gaps))
        else:
            f["infill_joint_max"] = 0.0
            f["infill_joint_top2_sum"] = 0.0
            f["infill_joint_spike"] = 0.0
        f["infill_bi_gain_max"] = infill_bi_max
        f["infill_bi_raw_max"] = infill_raw_max if infill_raw_max > -19.0 else 0.0
        f["infill_tri_gain_max"] = infill_tri_max
        f["infill_align_rec_max"] = infill_rec_max
        f["infill_align_rec_sym_max"] = infill_rec_sym_max
        f["infill_align_rev_sup_max"] = infill_rev_sup_max
        f["infill_joint_raw_max"] = infill_joint_raw_max if infill_joint_raw_max > -19.0 else 0.0
        f["infill_joint_tri_max"] = infill_joint_tri_max
        f["infill_witness_cnt"] = float(infill_witness_cnt)
        f["infill_pure_bridge_joint_max"] = infill_pure_bridge_joint_max
        f["infill_bridge_freq_ratio_max"] = infill_bridge_freq_ratio_max
        f["infill_src_cov_deficit"] = max(0.0, -f["align_exp_word_resid"]) * infill_bi_max
        f["infill_omit_asym_word"] = f["align_fwd_miss_subword_max"] - f["align_rev_foreign_subword_max"]
        f["infill_omit_asym_subword"] = f["subalign_fwd_miss_max"] - f["subalign_rev_forgn_max"]

        # =====================================================================
        # CHANNEL 2D: CROSS-LINGUAL NOISY-CHANNEL WORD-SWAP RECOVERY (swap_*)
        # =====================================================================
        # Precompute alignment loss if a unique token w_i is removed
        align_loss_by_t: dict[str, float] = {}
        for t in t_uniq:
            if t_cnt[t] > 1:
                align_loss_by_t[t] = 0.0
                continue
            loss = 0.0
            for s in s_uniq:
                tmap = ibm.t_given_s.get(s)
                if not tmap:
                    continue
                pt = tmap.get(t, 0.0)
                if pt > 0.0 and pt >= have_p_by_s[s] - 1e-12:
                    second_p = max((tmap.get(ot, 0.0) for ot in t_uniq if ot != t), default=0.0)
                    if pt > second_p:
                        loss += ibm.src_idf.get(s, 5.0) * (pt - second_p)
            align_loss_by_t[t] = loss

        swap_lm_max = 0.0
        swap_tri_max = 0.0
        swap_forgn_drop_max = 0.0
        swap_rev_gain_max = 0.0
        swap_net_align_max = 0.0
        swap_rec_max = 0.0
        swap_name_sig_max = 0.0
        swap_joint_pos: list[float] = []
        swap_witness_cnt = 0

        for idx in range(m):
            w_cur = tt[idx]
            w_p2 = seq[idx]
            w_p1 = seq[idx + 1]
            w_n1 = seq[idx + 3]
            w_n2 = seq[idx + 4] if (idx + 4) < len(seq) else "<EOS>"

            cands = wlm.bridge_candidates(w_p1, w_n1, top_k=15)
            if missing_cands_list:
                cset = set(cands)
                for mc in missing_cands_list:
                    if mc not in cset:
                        cands.append(mc)
                        cset.add(mc)
            if not cands:
                swap_joint_pos.append(0.0)
                continue

            base_bi = 0.5 * (
                log2(wlm.prob_bi(w_p1, w_cur)) + log2(wlm.prob_bi(w_cur, w_n1))
                + log2(wlm.prob_rev_bi(w_n1, w_cur)) + log2(wlm.prob_rev_bi(w_cur, w_p1))
            )

            cur_forgn = forgn_by_t.get(w_cur, 0.0)
            cur_rev_sup = rev_sup_by_t.get(w_cur, 0.0)
            cur_loss = align_loss_by_t.get(w_cur, 0.0)
            cur_idf = ibm.tgt_idf.get(w_cur, 5.0)

            pos_best_joint = 0.0
            pos_witness = False
            top_swaps: list[tuple[float, str]] = []
            for cw in cands:
                if cw == w_cur:
                    continue
                new_bi = 0.5 * (
                    log2(wlm.prob_bi(w_p1, cw)) + log2(wlm.prob_bi(cw, w_n1))
                    + log2(wlm.prob_rev_bi(w_n1, cw)) + log2(wlm.prob_rev_bi(cw, w_p1))
                )
                lm_gain = new_bi - base_bi

                rec, rev_sup, rec_sym = cand_align_stats(cw)
                cw_forgn = 0.0
                if ibm.tgt_df.get(cw, 0) >= 3 and cw in ibm.best_s_for_t:
                    _, c_conf = ibm.best_s_for_t[cw]
                    cw_forgn = max(0.0, c_conf - rev_sup)
                f_drop = max(0.0, cur_forgn - cw_forgn)
                rev_gain = rev_sup - cur_rev_sup
                net_align = rec - cur_loss

                joint = 0.30 * lm_gain + 3.5 * f_drop + 1.5 * net_align + 2.5 * rev_gain
                name_sig = cur_idf * f_drop * (0.4 + rec)

                if lm_gain > swap_lm_max:
                    swap_lm_max = lm_gain
                if f_drop > swap_forgn_drop_max:
                    swap_forgn_drop_max = f_drop
                if rev_gain > swap_rev_gain_max:
                    swap_rev_gain_max = rev_gain
                if net_align > swap_net_align_max:
                    swap_net_align_max = net_align
                if rec > swap_rec_max:
                    swap_rec_max = rec
                if name_sig > swap_name_sig_max:
                    swap_name_sig_max = name_sig
                if joint > pos_best_joint:
                    pos_best_joint = joint
                if f_drop > 0.25 and net_align > 0.45:
                    pos_witness = True
                top_swaps.append((joint, cw))

            # Exact bidirectional trigram gain on top-3 swap candidates
            if top_swaps:
                if len(top_swaps) > 3:
                    top_swaps.sort(key=lambda x: x[0], reverse=True)
                    top_swaps = top_swaps[:3]
                base_tri = 0.5 * (
                    log2(wlm.prob_tri(w_p2, w_p1, w_cur))
                    + log2(wlm.prob_tri(w_p1, w_cur, w_n1))
                    + log2(wlm.prob_tri(w_cur, w_n1, w_n2))
                    + log2(wlm.prob_rev_tri(w_n2, w_n1, w_cur))
                    + log2(wlm.prob_rev_tri(w_n1, w_cur, w_p1))
                    + log2(wlm.prob_rev_tri(w_cur, w_p1, w_p2))
                )
                for _j, cw in top_swaps:
                    new_tri = 0.5 * (
                        log2(wlm.prob_tri(w_p2, w_p1, cw))
                        + log2(wlm.prob_tri(w_p1, cw, w_n1))
                        + log2(wlm.prob_tri(cw, w_n1, w_n2))
                        + log2(wlm.prob_rev_tri(w_n2, w_n1, cw))
                        + log2(wlm.prob_rev_tri(w_n1, cw, w_p1))
                        + log2(wlm.prob_rev_tri(cw, w_p1, w_p2))
                    )
                    tri_gain = (new_tri - base_tri) / 3.0
                    if tri_gain > swap_tri_max:
                        swap_tri_max = tri_gain

            swap_joint_pos.append(pos_best_joint)
            if pos_witness:
                swap_witness_cnt += 1

        if swap_joint_pos:
            sj_sorted = sorted(swap_joint_pos, reverse=True)
            f["swap_joint_max"] = sj_sorted[0]
            f["swap_joint_top2_sum"] = sum(sj_sorted[:2])
            f["swap_joint_spike"] = sj_sorted[0] - float(np.median(swap_joint_pos))
        else:
            f["swap_joint_max"] = 0.0
            f["swap_joint_top2_sum"] = 0.0
            f["swap_joint_spike"] = 0.0
        f["swap_lm_gain_max"] = swap_lm_max
        f["swap_tri_gain_max"] = swap_tri_max
        f["swap_forgn_drop_max"] = swap_forgn_drop_max
        f["swap_rev_align_gain_max"] = swap_rev_gain_max
        f["swap_net_align_gain_max"] = swap_net_align_max
        f["swap_align_rec_max"] = swap_rec_max
        f["swap_name_signal"] = swap_name_sig_max
        f["swap_witness_cnt"] = float(swap_witness_cnt)

        # =====================================================================
        # CHANNEL 3: MULTI-GRANULARITY RSA (CHAR + WORD + SKIP-1) + NCD + TENSOR
        # =====================================================================
        def _csc_sim(X_csc, v_csr) -> np.ndarray:
            if v_csr.nnz == 0:
                return np.zeros(X_csc.shape[0], dtype=np.float32)
            return np.asarray(X_csc[:, v_csr.indices].dot(v_csr.data), dtype=np.float32).ravel()

        vs_c = self.vec_src.transform([s_raw])
        vt_c = self.vec_tgt.transform([t_raw])
        sim_s = _csc_sim(self.X_src_csc, vs_c)
        sim_t = _csc_sim(self.X_tgt_csc, vt_c)

        vs_w = self.wvec_src.transform([s_raw])
        vt_w = self.wvec_tgt.transform([t_raw])
        wsim_s = _csc_sim(self.WX_src_csc, vs_w)
        wsim_t = _csc_sim(self.WX_tgt_csc, vt_w)

        vs_sk = self.svec_src.transform([s_raw])
        vt_sk = self.svec_tgt.transform([t_raw])
        ssim_s = _csc_sim(self.SX_src_csc, vs_sk)
        ssim_t = _csc_sim(self.SX_tgt_csc, vt_sk)

        k_top = min(32, len(sim_s))
        rel_tensor = np.zeros((48, 8), dtype=np.float32) if return_tensor else None
        anc48 = None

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

            # Skip-1 Char 3-gram RSA (skip_*)
            stop_s = np.argpartition(ssim_s, -k_top)[-k_top:]
            stop_s = stop_s[np.argsort(ssim_s[stop_s])[::-1]]
            stop_t = np.argpartition(ssim_t, -k_top)[-k_top:]
            stop_t = stop_t[np.argsort(ssim_t[stop_t])[::-1]]
            sfwd = np.concatenate([stop_s, self.contrast_idx])
            srev = np.concatenate([stop_t, self.contrast_idx])
            f["skip_rsa_fwd_spearman"] = safe_spearman(ssim_s[sfwd], ssim_t[sfwd])
            f["skip_rsa_fwd_pearson"] = safe_pearson(ssim_s[sfwd], ssim_t[sfwd])
            f["skip_rsa_fwd_echo_gap"] = float(np.mean(ssim_t[stop_s[:16]]) - np.mean(ssim_t[self.contrast_idx]))
            f["skip_rsa_rev_spearman"] = safe_spearman(ssim_t[srev], ssim_s[srev])
            f["skip_rsa_rev_pearson"] = safe_pearson(ssim_t[srev], ssim_s[srev])
            f["skip_rsa_rev_echo_gap"] = float(np.mean(ssim_s[stop_t[:16]]) - np.mean(ssim_s[self.contrast_idx]))
            sset_s20 = set(stop_s[:20].tolist())
            sset_t20 = set(stop_t[:20].tolist())
            f["skip_rsa_jaccard20"] = len(sset_s20 & sset_t20) / max(1, len(sset_s20 | sset_t20))
            f["skip_vs_char_gap"] = f["skip_rsa_fwd_pearson"] - f["rsa_fwd_pearson"]

            # Fixed zstd NCD echo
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

            # Build 48-anchor indices (16 top-S + 16 top-T + 16 contrast)
            a_s16 = top_s[:16]
            a_t16 = top_t[:16]
            a_c16 = self.contrast_idx[:16]
            if len(a_s16) < 16:
                a_s16 = np.resize(a_s16, 16)
            if len(a_t16) < 16:
                a_t16 = np.resize(a_t16, 16)
            if len(a_c16) < 16:
                a_c16 = np.resize(a_c16, 16)
            anc48 = np.concatenate([a_s16, a_t16, a_c16])

            if return_tensor:
                q_log_len = math.log((len(t_nfkc) + 1.0) / (len(s_raw) + 1.0))
                q_log_comp = math.log((c_tgt + 1.0) / (c_src + 1.0))
                rel_tensor[:, 0] = sim_s[anc48]
                rel_tensor[:, 1] = sim_t[anc48]
                rel_tensor[:, 2] = wsim_s[anc48]
                rel_tensor[:, 3] = wsim_t[anc48]
                rel_tensor[:, 4] = ssim_s[anc48]
                rel_tensor[:, 5] = ssim_t[anc48]
                rel_tensor[:, 6] = q_log_len - self.anc_log_len_ratio[anc48]
                rel_tensor[:, 7] = q_log_comp - self.anc_log_comp_ratio[anc48]
        else:
            for k in (
                "rsa_fwd_spearman", "rsa_fwd_pearson", "rsa_fwd_echo_gap", "rsa_fwd_top5_tgt",
                "rsa_fwd_max_tgt", "rsa_rev_spearman", "rsa_rev_pearson", "rsa_rev_echo_gap",
                "rsa_rev_top1_tgt", "rsa_rev_top1_src", "rsa_rev_top1_gap",
                "rsa_w_fwd_pearson", "rsa_w_rev_pearson", "rsa_w_fwd_echo", "rsa_w_rev_echo",
                "rsa_jaccard20", "ncd_spearman", "ncd_pearson", "ncd_echo_gap",
                "skip_rsa_fwd_spearman", "skip_rsa_fwd_pearson", "skip_rsa_fwd_echo_gap",
                "skip_rsa_rev_spearman", "skip_rsa_rev_pearson", "skip_rsa_rev_echo_gap",
                "skip_rsa_jaccard20", "skip_vs_char_gap",
            ):
                f[k] = 0.0

        # =====================================================================
        # CHANNEL 3B: LEAVE-ONE-TOKEN-OUT (LOTO) PERTURBATION PROBING (loto_*)
        # =====================================================================
        loto_rev_gain_max = 0.0
        loto_rev_idf_gain_max = 0.0
        loto_fwd_gain_max = 0.0
        loto_sym_gain_max = 0.0
        loto_lm_sum_drop_max = 0.0
        loto_lm_mean_gain_max = 0.0
        loto_blm_mean_gain_max = 0.0
        loto_wrsa_echo_gain_max = 0.0
        loto_wrsa_pe_gain_max = 0.0
        loto_crsa_echo_gain_max = 0.0
        loto_crsa_pe_gain_max = 0.0
        loto_joint_max = 0.0
        loto2_blm_gain_max = 0.0
        loto2_rev_gain_max = 0.0

        if m >= 3:
            # Precompute forward alignment numerators sum_{t in t_ext} P(t|s) for exact O(|s_uniq|) LOTO
            fwd_sum_by_s = {}
            for s in s_uniq:
                tmap = ibm.t_given_s.get(s)
                if tmap:
                    fwd_sum_by_s[s] = sum(tmap.get(t, 1e-5) for t in t_ext)
            base_fwd_mean = f["align_fwd_mean"]
            base_rev_mean = f["align_rev_mean"]
            base_rev_idf = f["align_rev_idf_mean"]
            sum_rev_lp = sum(rev_lp_by_t[t] for t in t_uniq)
            sum_rev_idf = sum(ibm.tgt_idf.get(t, 5.0) for t in t_uniq)
            sum_rev_lp_idf = sum(rev_lp_by_t[t] * ibm.tgt_idf.get(t, 5.0) for t in t_uniq)
            n_tu = len(t_uniq)

            base_bi_sum = float(np.sum(bi_arr))
            base_bi_mean = base_bi_sum / len(bi_arr)
            base_bidi_sum = float(np.sum(bidi_bi_arr))
            base_bidi_mean = base_bidi_sum / len(bidi_bi_arr)

            # Fast O(1) word-TF-IDF LOTO on the 48 anchors
            has_anc = anc48 is not None
            if has_anc:
                w_anc_s = wsim_s[anc48]
                w_anc_t = wsim_t[anc48]
                base_w_echo = float(np.mean(w_anc_t[:16]) - np.mean(w_anc_t[32:]))
                base_w_pe = safe_pearson(w_anc_s, w_anc_t)
                WX_anc = self.WX_tgt[anc48].tocsc()  # (48, |V|) CSC for O(1) col slice
                vt_w_map = dict(zip(vt_w.indices.tolist(), vt_w.data.tolist()))
                w_vocab = self.wvec_tgt.vocabulary_

            per_tok_susp: list[tuple[float, int]] = []
            for idx in range(m):
                wi = tt[idx]
                # 1. Exact reverse alignment LOTO gain
                if n_tu >= 2 and t_cnt[wi] == 1:
                    new_rev = (sum_rev_lp - rev_lp_by_t[wi]) / (n_tu - 1)
                    rev_g = new_rev - base_rev_mean
                    wi_idf = ibm.tgt_idf.get(wi, 5.0)
                    rem_idf = sum_rev_idf - wi_idf
                    new_rev_idf = (sum_rev_lp_idf - rev_lp_by_t[wi] * wi_idf) / rem_idf if rem_idf > 1e-6 else base_rev_idf
                    rev_idf_g = new_rev_idf - base_rev_idf
                else:
                    rev_g = 0.0
                    rev_idf_g = 0.0

                # 2. Exact forward alignment LOTO gain
                if s_uniq:
                    denom_new = len(t_ext) - 1
                    new_fwd_sum = 0.0
                    for s in s_uniq:
                        tmap = ibm.t_given_s.get(s)
                        if not tmap:
                            new_fwd_sum += math.log(1e-5)
                        else:
                            num = max(1e-6, fwd_sum_by_s[s] - tmap.get(wi, 1e-5))
                            new_fwd_sum += math.log(max(num / denom_new, 1e-6))
                    fwd_g = (new_fwd_sum / len(s_uniq)) - base_fwd_mean
                else:
                    fwd_g = 0.0
                sym_g = rev_g + fwd_g

                # 3. Exact forward & bidirectional word-LM LOTO gain
                w_prev = seq[idx + 1]
                w_next = seq[idx + 3]
                old_f = bi_surps[idx] + bi_surps[idx + 1]
                new_f = -log2(wlm.prob_bi(w_prev, w_next))
                lm_drop = old_f - new_f
                new_bi_mean = (base_bi_sum - old_f + new_f) / max(1, len(bi_arr) - 1)
                lm_mean_g = base_bi_mean - new_bi_mean

                old_b = bidi_bi_arr[idx] + bidi_bi_arr[idx + 1]
                new_b = 0.5 * (new_f + (-log2(wlm.prob_rev_bi(w_next, w_prev))))
                new_bidi_mean = (base_bidi_sum - old_b + new_b) / max(1, len(bidi_bi_arr) - 1)
                blm_mean_g = base_bidi_mean - new_bidi_mean

                # 4. Exact Word-TF-IDF RSA LOTO gain
                we_g = 0.0
                wp_g = 0.0
                if has_anc and t_cnt[wi] == 1:
                    col = w_vocab.get(wi)
                    if col is not None and col in vt_w_map:
                        v_val = vt_w_map[col]
                        rem_sq = 1.0 - v_val * v_val
                        if rem_sq > 1e-6:
                            col_vec = WX_anc[:, col].toarray().ravel()
                            new_wt = (w_anc_t - v_val * col_vec) / math.sqrt(rem_sq)
                            we_g = float(np.mean(new_wt[:16]) - np.mean(new_wt[32:])) - base_w_echo
                            wp_g = safe_pearson(w_anc_s, new_wt) - base_w_pe

                joint_i = sym_g + 0.35 * blm_mean_g + 3.0 * we_g + 1.5 * wp_g
                per_tok_susp.append((joint_i + 1.5 * forgn_by_t.get(wi, 0.0), idx))

                if rev_g > loto_rev_gain_max:
                    loto_rev_gain_max = rev_g
                if rev_idf_g > loto_rev_idf_gain_max:
                    loto_rev_idf_gain_max = rev_idf_g
                if fwd_g > loto_fwd_gain_max:
                    loto_fwd_gain_max = fwd_g
                if sym_g > loto_sym_gain_max:
                    loto_sym_gain_max = sym_g
                if lm_drop > loto_lm_sum_drop_max:
                    loto_lm_sum_drop_max = lm_drop
                if lm_mean_g > loto_lm_mean_gain_max:
                    loto_lm_mean_gain_max = lm_mean_g
                if blm_mean_g > loto_blm_mean_gain_max:
                    loto_blm_mean_gain_max = blm_mean_g
                if we_g > loto_wrsa_echo_gain_max:
                    loto_wrsa_echo_gain_max = we_g
                if wp_g > loto_wrsa_pe_gain_max:
                    loto_wrsa_pe_gain_max = wp_g
                if joint_i > loto_joint_max:
                    loto_joint_max = joint_i

            # 5. Exact Char-TF-IDF RSA LOTO on top-5 most suspicious tokens
            if has_anc and per_tok_susp:
                per_tok_susp.sort(key=lambda x: x[0], reverse=True)
                cand_idxs = [idx for _, idx in per_tok_susp[:5]]
                c_anc_s = sim_s[anc48]
                c_anc_t = sim_t[anc48]
                base_c_echo = float(np.mean(c_anc_t[:16]) - np.mean(c_anc_t[32:]))
                base_c_pe = safe_pearson(c_anc_s, c_anc_t)
                CX_anc = self.X_tgt[anc48]
                del_texts = [" ".join(tt[:idx] + tt[idx + 1:]) for idx in cand_idxs]
                vt_dels = self.vec_tgt.transform(del_texts)
                sim_dels = (CX_anc @ vt_dels.T).toarray()  # (48, <=5)
                for col_i in range(sim_dels.shape[1]):
                    col_sim = sim_dels[:, col_i]
                    ce_g = float(np.mean(col_sim[:16]) - np.mean(col_sim[32:])) - base_c_echo
                    cp_g = safe_pearson(c_anc_s, col_sim) - base_c_pe
                    if ce_g > loto_crsa_echo_gain_max:
                        loto_crsa_echo_gain_max = ce_g
                    if cp_g > loto_crsa_pe_gain_max:
                        loto_crsa_pe_gain_max = cp_g

            # 6. Leave-Two-Adjacent-Tokens-Out (2-word grafted phrase probe)
            if m >= 4:
                for idx in range(m - 1):
                    w_prev = seq[idx + 1]
                    w_next = seq[idx + 4]
                    old_b3 = bidi_bi_arr[idx] + bidi_bi_arr[idx + 1] + bidi_bi_arr[idx + 2]
                    new_b1 = 0.5 * ((-log2(wlm.prob_bi(w_prev, w_next))) + (-log2(wlm.prob_rev_bi(w_next, w_prev))))
                    new_bm = (base_bidi_sum - old_b3 + new_b1) / max(1, len(bidi_bi_arr) - 2)
                    g2 = base_bidi_mean - new_bm
                    if g2 > loto2_blm_gain_max:
                        loto2_blm_gain_max = g2

                    w1, w2 = tt[idx], tt[idx + 1]
                    if n_tu >= 3 and w1 != w2 and t_cnt[w1] == 1 and t_cnt[w2] == 1:
                        r2 = ((sum_rev_lp - rev_lp_by_t[w1] - rev_lp_by_t[w2]) / (n_tu - 2)) - base_rev_mean
                        if r2 > loto2_rev_gain_max:
                            loto2_rev_gain_max = r2

        f["loto_rev_align_gain_max"] = loto_rev_gain_max
        f["loto_rev_idf_gain_max"] = loto_rev_idf_gain_max
        f["loto_fwd_align_gain_max"] = loto_fwd_gain_max
        f["loto_sym_align_gain_max"] = loto_sym_gain_max
        f["loto_lm_sum_drop_max"] = loto_lm_sum_drop_max
        f["loto_lm_mean_gain_max"] = loto_lm_mean_gain_max
        f["loto_blm_mean_gain_max"] = loto_blm_mean_gain_max
        f["loto_wrsa_echo_gain_max"] = loto_wrsa_echo_gain_max
        f["loto_wrsa_pe_gain_max"] = loto_wrsa_pe_gain_max
        f["loto_crsa_echo_gain_max"] = loto_crsa_echo_gain_max
        f["loto_crsa_pe_gain_max"] = loto_crsa_pe_gain_max
        f["loto_joint_intruder_max"] = loto_joint_max
        f["loto2_blm_gain_max"] = loto2_blm_gain_max
        f["loto2_rev_gain_max"] = loto2_rev_gain_max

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

        return f, rel_tensor

    def extract(self, source: str, candidate: str) -> dict[str, float]:
        raw, _ = self.extract_raw(source, candidate, return_tensor=False)
        return self._calibrate(raw)

    def extract_with_tensor(self, source: str, candidate: str) -> tuple[dict[str, float], np.ndarray]:
        raw, rel_tensor = self.extract_raw(source, candidate, return_tensor=True)
        return self._calibrate(raw), rel_tensor

    def _calibrate(self, raw: dict[str, float]) -> dict[str, float]:
        out = dict(raw)
        for k, v in raw.items():
            if not math.isfinite(v):
                v = 0.0
                out[k] = 0.0
            if k.startswith("lookup_") or k == "struct_is_empty":
                continue
            mu = self.cal_mu.get(k)
            sd = self.cal_sd.get(k)
            if mu is not None and sd is not None:
                z = (v - mu) / sd
                out[f"z_{k}"] = max(-15.0, min(15.0, z)) if math.isfinite(z) else 0.0
            else:
                out[f"z_{k}"] = 0.0
        return out


def fewshot_10_profile_v2(source: str, candidate: str, examples: list[dict]) -> dict[str, float]:
    """Upgraded pure 10-shot relational & algorithmic profiling (ZERO corpus, ZERO training!)."""
    s_ex = [e["source"] for e in examples]
    t_ex = [e["gold"] for e in examples]
    cand = candidate or ""
    s_all = [source] + s_ex
    t_all = [cand] + t_ex

    # 1. Char 3-5 gram TF-IDF RSA
    try:
        vs = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(s_all)
        vt = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True).fit_transform(t_all)
        ps = (vs[0] @ vs[1:].T).toarray().ravel()
        pt = (vt[0] @ vt[1:].T).toarray().ravel()
    except ValueError:
        ps = np.zeros(len(examples))
        pt = np.zeros(len(examples))

    # 2. Skip-1 Char 3-gram RSA
    try:
        ss_v = TfidfVectorizer(analyzer=skip1_char_3grams, sublinear_tf=True).fit_transform(s_all)
        st_v = TfidfVectorizer(analyzer=skip1_char_3grams, sublinear_tf=True).fit_transform(t_all)
        sps = (ss_v[0] @ ss_v[1:].T).toarray().ravel()
        spt = (st_v[0] @ st_v[1:].T).toarray().ravel()
    except ValueError:
        sps = np.zeros(len(examples))
        spt = np.zeros(len(examples))

    # 3. Word TF-IDF RSA
    try:
        ws_v = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True).fit_transform(s_all)
        wt_v = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", sublinear_tf=True).fit_transform(t_all)
        wps = (ws_v[0] @ ws_v[1:].T).toarray().ravel()
        wpt = (wt_v[0] @ wt_v[1:].T).toarray().ravel()
    except ValueError:
        wps = np.zeros(len(examples))
        wpt = np.zeros(len(examples))

    # 4. Fixed zstd NCD profile
    zc = zstd.ZstdCompressor(level=3)
    c0 = len(zc.compress(b""))

    def clen(txt: str) -> int:
        return max(1, len(zc.compress(unicodedata.normalize("NFKC", txt or "").encode("utf-8"))) - c0)

    cs_q = clen(source)
    ct_q = clen(cand)
    ncd_s = []
    ncd_t = []
    for se, te in zip(s_ex, t_ex):
        cs_e, ct_e = clen(se), clen(te)
        ncd_s.append((cs_e + cs_q - clen(se + "\n" + source)) / max(1.0, min(cs_e, cs_q)))
        ncd_t.append((ct_e + ct_q - clen(te + "\n" + cand)) / max(1.0, min(ct_e, ct_q)))
    ncd_s_arr = np.array(ncd_s, dtype=np.float64)
    ncd_t_arr = np.array(ncd_t, dtype=np.float64)

    # 5. Relative length, compression & repetition z-scores
    len_ratios = np.array([len(te) / max(1, len(se)) for se, te in zip(s_ex, t_ex)], dtype=np.float64)
    q_len_ratio = len(cand) / max(1, len(source))
    len_z = abs(q_len_ratio - float(np.mean(len_ratios))) / (float(np.std(len_ratios)) + 0.05)

    comp_ratios = np.array([clen(te) / max(1, clen(se)) for se, te in zip(s_ex, t_ex)], dtype=np.float64)
    q_comp_ratio = ct_q / max(1, cs_q)
    comp_z = abs(q_comp_ratio - float(np.mean(comp_ratios))) / (float(np.std(comp_ratios)) + 0.05)

    # 6. 10-shot Char 3-gram & 4-gram attestation + Mini-CharLM surprisal
    ex_g3: set[str] = set()
    ex_g4: set[str] = set()
    for te in t_ex:
        tn = unicodedata.normalize("NFKC", te)
        for i in range(max(0, len(tn) - 2)):
            ex_g3.add(tn[i:i + 3])
        for i in range(max(0, len(tn) - 3)):
            ex_g4.add(tn[i:i + 4])
    cn = unicodedata.normalize("NFKC", cand)
    g3_cov = sum(1 for i in range(len(cn) - 2) if cn[i:i + 3] in ex_g3) / max(1, len(cn) - 2) if len(cn) >= 3 else 0.0
    g4_cov = sum(1 for i in range(len(cn) - 3) if cn[i:i + 4] in ex_g4) / max(1, len(cn) - 3) if len(cn) >= 4 else 0.0

    mini_clm = CharLM(t_ex, order=4, reverse=False, max_texts=20)
    clm_bpc = float(np.mean(mini_clm.char_surprisals(cand))) if cand.strip() else 10.0

    # 7. 10-shot Lexical Co-occurrence (Dice) alignment & Word attestation
    st_q = tokenize(source)
    tt_q = tokenize(cand)
    tt_set = set(tt_q)
    s_ex_sets = [set(tokenize(se)) for se in s_ex]
    t_ex_sets = [set(tokenize(te)) for te in t_ex]
    ex_vocab = set().union(*t_ex_sets) if t_ex_sets else set()
    word_cov = sum(1 for w in tt_q if w in ex_vocab) / max(1, len(tt_q)) if tt_q else 0.0

    # For each query source word appearing in >= 2 examples, find target words co-occurring with high Dice
    lex_hits = 0.0
    lex_tot = 0.0
    for sw in set(st_q):
        s_docs = [i for i, ss in enumerate(s_ex_sets) if sw in ss]
        if len(s_docs) < 2 or len(s_docs) > len(examples) - 1:
            continue
        # Count target words in s_docs vs all examples
        t_in = Counter()
        t_all_c = Counter()
        for i, ts in enumerate(t_ex_sets):
            for tw in ts:
                t_all_c[tw] += 1
            if i in s_docs:
                for tw in ts:
                    t_in[tw] += 1
        # Best Dice score among candidate's target words vs best possible in examples
        best_pos = 0.0
        best_cand = 0.0
        for tw, c_in in t_in.items():
            dice = (2.0 * c_in) / (len(s_docs) + t_all_c[tw])
            if dice > best_pos:
                best_pos = dice
            if tw in tt_set and dice > best_cand:
                best_cand = dice
        if best_pos >= 0.45:
            lex_tot += best_pos
            lex_hits += best_cand
    lex_cov = (lex_hits / lex_tot) if lex_tot > 1e-6 else word_cov

    # Repetition anomaly vs examples
    rep_q = (1.0 - len(tt_set) / max(1, len(tt_q))) - (1.0 - len(set(st_q)) / max(1, len(st_q))) if tt_q else 1.0
    ex_reps = [
        (1.0 - len(ts) / max(1, len(tokenize(te)))) - (1.0 - len(ss) / max(1, len(tokenize(se))))
        for se, te, ss, ts in zip(s_ex, t_ex, s_ex_sets, t_ex_sets)
    ]
    rep_z = max(0.0, rep_q - float(np.mean(ex_reps))) / (float(np.std(ex_reps)) + 0.05)

    # Top-3 vs bottom-3 echo gap
    order = np.argsort(ps)
    echo_gap = float(np.mean(pt[order[-3:]]) - np.mean(pt[order[:3]])) if len(ps) >= 6 else 0.0
    sorder = np.argsort(sps)
    skip_echo_gap = float(np.mean(spt[sorder[-3:]]) - np.mean(spt[sorder[:3]])) if len(sps) >= 6 else 0.0

    # Strictly parameter-free single-item quality composite (higher = better)
    param_free_score = (
        1.2 * float(np.mean(pt))
        + 1.0 * float(np.mean(spt))
        + 0.8 * float(np.mean(wpt))
        + 0.4 * safe_pearson(ps, pt)
        + 0.4 * safe_pearson(sps, spt)
        + 1.0 * float(np.mean(ncd_t_arr))
        + 0.9 * float(g3_cov)
        + 0.7 * float(g4_cov)
        + 0.8 * float(lex_cov)
        - 0.15 * float(clm_bpc)
        - 0.20 * min(float(comp_z), 5.0)
        - 0.15 * min(float(len_z), 5.0)
        - 0.15 * min(float(rep_z), 5.0)
    )

    return {
        "fs10_rsa_spearman": safe_spearman(ps, pt),
        "fs10_rsa_pearson": safe_pearson(ps, pt),
        "fs10_rsa_mean_tgt": float(np.mean(pt)),
        "fs10_rsa_echo_gap": echo_gap,
        "fs10_skip_pearson": safe_pearson(sps, spt),
        "fs10_skip_mean_tgt": float(np.mean(spt)),
        "fs10_skip_echo_gap": skip_echo_gap,
        "fs10_wrsa_pearson": safe_pearson(wps, wpt),
        "fs10_wrsa_mean_tgt": float(np.mean(wpt)),
        "fs10_ncd_spearman": safe_spearman(ncd_s_arr, ncd_t_arr),
        "fs10_ncd_pearson": safe_pearson(ncd_s_arr, ncd_t_arr),
        "fs10_ncd_mean_tgt": float(np.mean(ncd_t_arr)),
        "fs10_neg_len_z": -float(len_z),
        "fs10_neg_comp_z": -float(comp_z),
        "fs10_neg_rep_z": -float(rep_z),
        "fs10_g3_cov": float(g3_cov),
        "fs10_g4_cov": float(g4_cov),
        "fs10_word_cov": float(word_cov),
        "fs10_lex_cov": float(lex_cov),
        "fs10_neg_clm_bpc": -float(clm_bpc),
        "fs10_param_free_score": float(param_free_score),
    }
