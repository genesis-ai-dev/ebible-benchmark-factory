"""Flag a broken copy: lookup, local repair, exclusive swap, stable copy."""

from collections import defaultdict
import re
import unicodedata

_CACHE = {}
_TOKEN = re.compile(r"\w+", re.UNICODE)
_DIGIT = re.compile(r"\d+")
_N = 3
_COPY_RATE = 0.75
_MIN_COPY = 3
_MAX_ALIGN = 2000
_NAME_N = 6
_NAME_PREC = 0.7
_SWAP_PREC = 0.8
_NAME_LEN = 4
_SWAP_LEN = 5
_GRAFT_LEN = 20
_DEL_LEN = 48
_SCAR_MAX = 10
_SCAR_TIGHT = 6
_NUM_WORDS = frozenset(
    {
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
        "thirty",
        "forty",
        "fifty",
        "sixty",
        "seventy",
        "eighty",
        "ninety",
        "hundred",
        "thousand",
    }
)


def _norm(text):
    return " ".join((text or "").casefold().split())


def _fold(text):
    return "".join(ch for ch in _norm(text) if ch.isalnum())


def _tokens(text):
    return _TOKEN.findall(text or "")


def _plain(text):
    return "".join(
        ch for ch in unicodedata.normalize("NFD", text) if unicodedata.category(ch) != "Mn"
    )


def _shares_onset(token, english):
    a, b = _plain(token), _plain(english)
    n = min(4, len(a), len(b))
    return n >= 3 and a[:n] == b[:n]


def _title_names(text):
    names = []
    buf = []
    for ch in text or "":
        if ch.isalnum():
            buf.append(ch)
            continue
        if buf:
            raw = "".join(buf)
            if len(raw) >= _NAME_LEN and raw[0].isupper() and raw[1:].islower():
                names.append(raw.casefold())
            buf.clear()
    if buf:
        raw = "".join(buf)
        if len(raw) >= _NAME_LEN and raw[0].isupper() and raw[1:].islower():
            names.append(raw.casefold())
    return names


def _is_edit1(a, b):
    if a == b:
        return False
    la, lb = len(a), len(b)
    if abs(la - lb) > 1:
        return False
    if la > lb:
        a, b, la, lb = b, a, lb, la
    if la == lb:
        return sum(x != y for x, y in zip(a, b)) == 1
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


def _owned_by_other(owners, src):
    return bool(owners) and any(item != src for item in owners)


def _unattested(text, grams):
    if len(text) < _N:
        return 0 if not text or text in grams else 1
    return sum(1 for i in range(len(text) - _N + 1) if text[i : i + _N] not in grams)


def _stats(corpus):
    rows = list(corpus or ())
    key = (len(rows), id(rows[0]) if rows else 0, id(rows[-1]) if rows else 0)
    hit = _CACHE.get(key)
    if hit is not None:
        return hit

    by_gold = {}
    by_fold = {}
    long_folds = []
    grams = set()
    gold_tokens = set()
    for row in rows:
        gold = row.get("gold") or ""
        if not gold.strip():
            continue
        src = _norm(row.get("source") or "")
        by_gold.setdefault(_norm(gold), set()).add(src)
        folded = _fold(gold)
        if folded:
            by_fold.setdefault(folded, set()).add(src)
            if len(folded) >= _GRAFT_LEN:
                long_folds.append((folded, src))
        gold_tokens.update(_tokens(gold))
        if len(gold) < _N:
            grams.add(gold)
        else:
            grams.update(gold[i : i + _N] for i in range(len(gold) - _N + 1))

    sample = rows
    if len(sample) > _MAX_ALIGN:
        step = len(sample) / _MAX_ALIGN
        sample = [sample[int(i * step)] for i in range(_MAX_ALIGN)]

    copy_hits = []
    token_hits = {}
    digit_keep = digit_seen = 0
    num_keep = num_seen = 0
    src_n = defaultdict(int)
    pair_n = defaultdict(lambda: defaultdict(int))

    for row in sample:
        gold = row.get("gold") or ""
        if not gold.strip():
            continue
        source = row.get("source") or ""
        src_digits = set(_DIGIT.findall(source))
        if src_digits:
            digit_seen += 1
            if src_digits <= set(_DIGIT.findall(gold)):
                digit_keep += 1
        src_nums = {w.casefold() for w in _tokens(source) if w.casefold() in _NUM_WORDS}
        if src_nums:
            num_seen += 1
            gold_cf = {w.casefold() for w in _tokens(gold)}
            if src_nums <= gold_cf:
                num_keep += 1
        for i, word in enumerate(_tokens(source)):
            while len(copy_hits) <= i:
                copy_hits.append([0, 0])
            copy_hits[i][1] += 1
            copied = len(word) >= _MIN_COPY and word in gold
            if copied:
                copy_hits[i][0] += 1
            if len(word) >= _MIN_COPY:
                rec = token_hits.setdefault(word, [0, 0])
                rec[1] += 1
                if copied:
                    rec[0] += 1
        names = set(_title_names(source))
        gtoks = {t.casefold() for t in _tokens(gold) if len(t) >= _NAME_LEN}
        if names and gtoks:
            for name in names:
                src_n[name] += 1
                rec = pair_n[name]
                for tok in gtoks:
                    rec[tok] += 1

    owners = {}
    for name, golds in pair_n.items():
        n_src = src_n[name]
        if n_src < _NAME_N:
            continue
        for tok, n in golds.items():
            if n >= _NAME_N and n / n_src >= _NAME_PREC:
                owners.setdefault(tok, []).append(name)
    name_map = {}
    for tok, names in owners.items():
        if len(names) != 1:
            continue
        name = names[0]
        n = pair_n[name][tok]
        onset = _shares_onset(tok, name)
        prev = name_map.get(name)
        if prev is None or (onset and not prev[2]) or (onset == prev[2] and n > prev[0]):
            name_map[name] = (n, tok, onset)
    required = {name: tok for name, (_, tok, _) in name_map.items()}
    swap = {}
    for name, tok in required.items():
        if not _shares_onset(tok, name) or len(_plain(tok)) < _SWAP_LEN:
            continue
        if pair_n[name][tok] / src_n[name] >= _SWAP_PREC:
            swap[tok] = name

    out = {
        "by_gold": by_gold,
        "by_fold": by_fold,
        "long_folds": tuple(long_folds),
        "grams": grams,
        "gold_tokens": gold_tokens,
        "rates": [h / t if t else 0.0 for h, t in copy_hits],
        "token_rates": {w: h / t for w, (h, t) in token_hits.items() if t},
        "digit_rate": digit_keep / digit_seen if digit_seen else 0.0,
        "num_rate": num_keep / num_seen if num_seen else 0.0,
        "required": required,
        "swap": swap,
    }
    _CACHE[key] = out
    return out


def _example_rows(examples):
    golds, folds, long_folds = {}, {}, []
    for row in examples or ():
        gold = row.get("gold") or ""
        if not gold.strip():
            continue
        src = _norm(row.get("source") or "")
        golds.setdefault(_norm(gold), set()).add(src)
        folded = _fold(gold)
        if not folded:
            continue
        folds.setdefault(folded, set()).add(src)
        if len(folded) >= _GRAFT_LEN:
            long_folds.append((folded, src))
    return golds, folds, long_folds


def _other_gold(cand, src, stats, extra_golds, extra_folds):
    if _owned_by_other(stats["by_gold"].get(_norm(cand)), src):
        return True
    if _owned_by_other(extra_golds.get(_norm(cand)), src):
        return True
    folded = _fold(cand)
    if not folded:
        return False
    if _owned_by_other(stats["by_fold"].get(folded), src):
        return True
    if _owned_by_other(extra_folds.get(folded), src):
        return True
    if len(folded) >= _DEL_LEN:
        for i in range(len(folded)):
            cut = folded[:i] + folded[i + 1 :]
            if _owned_by_other(stats["by_fold"].get(cut), src):
                return True
            if _owned_by_other(extra_folds.get(cut), src):
                return True
    return False


def _grafted(cand, src, stats, extra_long):
    folded = _fold(cand)
    if len(folded) < _GRAFT_LEN + 4:
        return False
    for gold_fold, gold_src in stats["long_folds"]:
        if gold_src == src or gold_fold == folded:
            continue
        if gold_fold in folded and len(folded) - len(gold_fold) >= 4:
            return True
    for gold_fold, gold_src in extra_long:
        if gold_src == src or gold_fold == folded:
            continue
        if gold_fold in folded and len(folded) - len(gold_fold) >= 4:
            return True
    return False


def _expected_copies(source, stats):
    rates = stats["rates"]
    token_rates = stats["token_rates"]
    expected = []
    for i, word in enumerate(_tokens(source)):
        if len(word) < _MIN_COPY:
            continue
        if token_rates.get(word, 0.0) >= _COPY_RATE:
            expected.append(word)
        elif i < len(rates) and rates[i] >= _COPY_RATE:
            expected.append(word)
    return expected


def _has_token_typo(candidate, token, gold_tokens):
    if token in candidate:
        return False
    for word in _tokens(candidate):
        if word in gold_tokens:
            continue
        if _is_edit1(word, token):
            return True
    n = len(token)
    for win in (n - 1, n, n + 1):
        if win < 2:
            continue
        for i in range(len(candidate) - win + 1):
            piece = candidate[i : i + win]
            if piece in gold_tokens:
                continue
            if _is_edit1(piece, token):
                return True
    return False


def _digit_break(source, candidate, stats):
    if stats["digit_rate"] < _COPY_RATE:
        return False
    src_digits = set(_DIGIT.findall(source or ""))
    if not src_digits:
        return False
    cand_digits = set(_DIGIT.findall(candidate or ""))
    return bool(src_digits - cand_digits) or bool(cand_digits - src_digits)


def _numword_break(source, candidate, stats):
    if stats["num_rate"] < _COPY_RATE:
        return False
    src = {w.casefold() for w in _tokens(source) if w.casefold() in _NUM_WORDS}
    if not src:
        return False
    cand = {w.casefold() for w in _tokens(candidate) if w.casefold() in _NUM_WORDS}
    return src != cand


def _has_stable_copy(candidate, token, stats):
    if token in candidate:
        return True
    have = {_plain(t.casefold()) for t in _tokens(candidate)}
    plain = _plain(token.casefold())
    if plain in have:
        return True
    for word in have:
        if _shares_onset(word, token.casefold()) and abs(len(word) - len(plain)) <= 2:
            return True
    req = _plain(stats["required"].get(token.casefold()) or "")
    if req and any(_name_hit(req, word, token.casefold()) for word in have):
        return True
    return False


def _missing_stable_copy(source, candidate, stats):
    expected = list(dict.fromkeys(_expected_copies(source, stats)))
    if not expected:
        return False
    missing = [tok for tok in expected if not _has_stable_copy(candidate, tok, stats)]
    return len(missing) == 1


def _name_hit(tok, word, english):
    if tok == word:
        return True
    if not _shares_onset(tok, english):
        return False
    if len(tok) >= 4 and word.startswith(tok[:4]):
        return True
    if len(word) >= 4 and tok.startswith(word[:4]):
        return True
    return False


def _name_break(source, candidate, stats):
    required = stats["required"]
    if not required:
        return False
    have = {_plain(t.casefold()) for t in _tokens(candidate)}
    for name in set(_title_names(source or "")):
        tok = _plain(required.get(name) or "")
        if not tok:
            continue
        if any(_name_hit(tok, w, name) for w in have):
            continue
        return True
    return False


def _name_swap(source, candidate, stats):
    swap = stats["swap"]
    src_names = set(_title_names(source or ""))
    if not swap or not src_names:
        return False
    have = {t.casefold() for t in _tokens(candidate)}
    for tok, name in swap.items():
        if name in src_names:
            continue
        if tok in have:
            return True
    return False


def _one_edit_repairs(candidate, stats):
    grams = stats["grams"]
    if len(grams) < 80:
        return False
    if len(candidate) < _N:
        return False
    total = len(candidate) - _N + 1
    bad = [i for i in range(total) if candidate[i : i + _N] not in grams]
    if not (1 <= len(bad) <= _SCAR_MAX):
        return False
    if (total - len(bad)) / total < 0.6:
        return False
    base = len(bad)
    need = 3 if base > _SCAR_TIGHT else 2
    pair_need = 1
    spots = set()
    for i in bad:
        spots.update(range(i, min(len(candidate), i + _N)))
        spots.add(min(len(candidate), i + _N))
    alpha = [ch for ch in dict.fromkeys(candidate) if not ch.isspace()]
    for pos in spots:
        if 0 <= pos < len(candidate):
            if base - _unattested(candidate[:pos] + candidate[pos + 1 :], grams) >= pair_need:
                return True
            if pos + 1 < len(candidate):
                gone = candidate[:pos] + candidate[pos + 2 :]
                if base - _unattested(gone, grams) >= need + 1:
                    return True
            ch0 = candidate[pos]
            for ch in alpha:
                if ch == ch0:
                    continue
                if base - _unattested(candidate[:pos] + ch + candidate[pos + 1 :], grams) >= pair_need:
                    return True
        if 0 <= pos <= len(candidate):
            for ch in alpha:
                if base - _unattested(candidate[:pos] + ch + candidate[pos:], grams) >= pair_need:
                    return True
    return False


def flag(source, candidate, examples, corpus) -> bool:
    text = candidate or ""
    if not text.strip():
        return True
    stats = _stats(corpus)
    extra_golds, extra_folds, extra_long = _example_rows(examples)
    src = _norm(source)
    if _other_gold(text, src, stats, extra_golds, extra_folds):
        return True
    if _grafted(text, src, stats, extra_long):
        return True
    if _digit_break(source, text, stats):
        return True
    if _numword_break(source, text, stats):
        return True
    if _missing_stable_copy(source, text, stats):
        return True
    if _name_break(source, text, stats):
        return True
    if _name_swap(source, text, stats):
        return True
    gold_tokens = stats["gold_tokens"]
    for token in _expected_copies(source, stats):
        if _has_token_typo(text, token, gold_tokens):
            return True
    return _one_edit_repairs(text, stats)
