"""Multi-signal phonetic alignment: consonant skeletons, weighted many-to-many char DP,
bidirectional reverse Arabic-to-Franco n-gram consistency, banded word alignment, and
alignment-aware multiline/sentence segmentation.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional, Sequence, Tuple

try:
    from rapidfuzz.distance.Levenshtein import distance as fast_edit_distance
except ImportError:  # pragma: no cover - pure-Python Myers fallback
    def fast_edit_distance(ref: str, hyp: str) -> int:
        if not ref:
            return len(hyp)
        if not hyp:
            return len(ref)
        masks: Dict[str, int] = {}
        for i, c in enumerate(ref):
            masks[c] = masks.get(c, 0) | (1 << i)
        vp, vn, score, top = ~0, 0, len(ref), 1 << (len(ref) - 1)
        for c in hyp:
            eq = masks.get(c, 0)
            xv = eq | vn
            xh = (((eq & vp) + vp) ^ vp) | eq
            ph = vn | ~(xh | vp)
            mh = vp & xh
            score += int(bool(ph & top)) - int(bool(mh & top))
            ph = (ph << 1) | 1
            vp = (mh << 1) | ~(xv | ph)
            vn = ph & xv
        return score

from .normalization import (
    ALL_HARAKAAT_RX,
    AR_LETTERS,
    AR_MARKS,
    SRC_NUM_RX,
    SRC_THOUSANDS_RX,
    split_sentences,
)

# ---------------------------------------------------------------------------
# Tokenization helpers for alignment
# ---------------------------------------------------------------------------
ARTICLE_JOIN_RX = re.compile(r"\b(el|al|il)[ -]+(?=[a-z0-9])", re.I)
CLITIC_HYPHEN_RX = re.compile(r"\b(wel|bel|fel|lel|we|wa|be|fe|le|w|b|f|l|k)-(?=[a-z0-9])", re.I)
SRC_WORD_RX = re.compile(r"[a-z0-9]+(?:['-][a-z0-9]+)*", re.I)
TGT_WORD_RX = re.compile(rf"[{AR_LETTERS}{AR_MARKS}]+")
RE_DUP_RX = re.compile(r"(.)\1+")
APOSTROPHE_KEEP_RX = re.compile(r"(?<![235679])'")
TRAIL_SRC_H_RX = re.compile(r"\b([a-zX0-9]*[bcdfgjklmnpqrstvwxzX2356789][a-zX0-9]*)h\b")
TRAIL_TGT_HEH_RX = re.compile(r"([بتثجحخدذرزسشصضطظعغفقكلمن][اأإآوىي]*)ه(?![\u0621-\u064a])")

# ---------------------------------------------------------------------------
# Stage 1: Coarse Consonant-Skeleton Rules (Franco + English <-> Arabic)
# ---------------------------------------------------------------------------
SILENT_GH_RX = re.compile(r"(i|ei|ou)gh(?=$|t|s|\s|er\b|est\b)")
EN_KN_RX = re.compile(r"\bkn(?=(?:ow|ew|if|igh|ee|oc|ot|it|ob))")
EN_WH_RX = re.compile(r"\bwh(?=(?:at|ere|en|ich|ite|ile|eel|y|eat|ale|ip|isk)\b|at|ere|en|ich|ite|ile|eel|isk)")

SPOKEN_RULES = (
    (SILENT_GH_RX, r"\1"),
    (EN_KN_RX, "n"),
    (re.compile(r"\bwr(?=[aeiou])"), "r"),
    (EN_WH_RX, "w"),
    (re.compile(r"\bps(?=[aeiouy])"), "s"),
    (re.compile(r"\bsch"), "sk"),
    (re.compile(r"(?:tion|sion|cion)"), "shn"),
    (re.compile(r"(?:tial|cial)"), "shl"),
    (re.compile(r"(?:ture|sure)"), "shr"),
    (re.compile(r"dge(?=$|s\b)"), "j"),
    (re.compile(r"tch"), "ch"),
)

SRC_SKEL_RULES = (
    (re.compile(r"3'"), "8"),
    (re.compile(r"7'"), "5"),
    (re.compile(r"6'"), "z"),
    (re.compile(r"9'"), "d"),
    (SILENT_GH_RX, r"\1"),
    (EN_KN_RX, "n"),
    (re.compile(r"\bwr(?=[aeiou])"), "r"),
    (EN_WH_RX, "w"),
    (re.compile(r"\bps(?=[aeiouy])"), "s"),
    (re.compile(r"(?:tion|sion|cion)"), "Xn"),
    (re.compile(r"(?:tial|cial)"), "Xl"),
    (re.compile(r"(?:ture|sure)"), "Xr"),
    (re.compile(r"dge"), "g"),
    (re.compile(r"tch"), "X"),
    (re.compile(r"\bsch"), "sk"),
    (re.compile(r"(te|me|psy)ch"), r"\1k"),
    (re.compile(r"\barch(?=(?:it|ae|eo|iv|ang))"), "ark"),
    (re.compile(r"\becho"), "eko"),
    (re.compile(r"\bch(?=(?:em|ron|rom|lor|ol|rist|aract|aos|oir))"), "k"),
    (re.compile(r"sh"), "X"),
    (re.compile(r"ch"), "X"),
    (re.compile(r"kh"), "5"),
    (re.compile(r"gh"), "8"),
    (re.compile(r"ph"), "f"),
    (re.compile(r"ck"), "k"),
    (re.compile(r"qu"), "k"),
    (re.compile(r"sc(?=[ei])"), "s"),
    (re.compile(r"c(?=[eiy])"), "s"),
    (re.compile(r"\bth(?=(?:e|is|at|os|ey|ei|er|em|en|us|ere|eir|ese|ose)\b)"), "z"),
    (re.compile(r"th"), "s"),
    (re.compile(r"dh"), "z"),
    (re.compile(r"x"), "ks"),
    (TRAIL_SRC_H_RX, r"\1"),
)

SRC_SKEL_KEEP = {
    "b": "b", "p": "b",
    "t": "t", "6": "t",
    "d": "d",
    "s": "s", "9": "s",
    "z": "z",
    "g": "g", "j": "g",
    "k": "k", "q": "k", "c": "k",
    "f": "f", "v": "f",
    "l": "l", "m": "m", "n": "n", "r": "r",
    "h": "h", "7": "h",
    "3": "3", "5": "5", "8": "8", "X": "X",
}
SRC_SKEL_TRANS = str.maketrans({chr(i): SRC_SKEL_KEEP.get(chr(i), "") for i in range(128)})
SRC_SKEL_TRANS_2K = str.maketrans(
    {chr(i): ("k" if chr(i) == "2" else SRC_SKEL_KEEP.get(chr(i), "")) for i in range(128)}
)

TGT_SKEL_MAP = {
    "ب": "b", "پ": "b",
    "ت": "t", "ط": "t",
    "د": "d", "ض": "d",
    "س": "s", "ص": "s", "ث": "s",
    "ز": "z", "ظ": "z", "ذ": "z",
    "ج": "g", "چ": "g", "گ": "g",
    "ش": "X",
    "ك": "k", "ق": "k", "ک": "k",
    "ف": "f", "ڤ": "f",
    "ل": "l", "م": "m", "ن": "n", "ر": "r",
    "\u064b": "n",
    "ح": "h", "ه": "h", "ہ": "h",
    "ع": "3", "خ": "5", "غ": "8",
}
TGT_SKEL_DROP = (
    "اأإآٱءؤئويىةۀ0123456789٠١٢٣٤٥٦٧٨٩،؛؟٪٫٬۔ .,:;!?()\"'-ـ"
    + "".join(chr(c) for c in range(0x064C, 0x0660))
    + "\u0670"
)
TGT_SKEL_TRANS = str.maketrans({**{c: "" for c in TGT_SKEL_DROP}, **TGT_SKEL_MAP})

# Reverse Arabic -> Canonical Franco phonetic transcription for bidirectional consistency
AR_TO_FRANCO_REVERSE = {
    "ا": "a", "أ": "a", "إ": "e", "آ": "aa", "ٱ": "a",
    "ء": "2", "ؤ": "2", "ئ": "2",
    "ب": "b", "ت": "t", "ث": "th", "ج": "g", "ح": "7", "خ": "5",
    "د": "d", "ذ": "z", "ر": "r", "ز": "z", "س": "s", "ش": "sh",
    "ص": "s", "ض": "d", "ط": "t", "ظ": "z", "ع": "3", "غ": "gh",
    "ف": "f", "ق": "2", "ك": "k", "ل": "l", "م": "m", "ن": "n",
    "ه": "h", "ة": "a", "و": "w", "ي": "y", "ى": "a", "\u064b": "an",
}

# ---------------------------------------------------------------------------
# Stage 2: Many-to-Many Phonetic Unit Alignment Tables
# ---------------------------------------------------------------------------
PHONETIC_UNITS_RX = re.compile(
    r"[235679]'|sh|kh|gh|th|dh|ch|ph|ck|qu|ee|oo|aa|ou|ow|aw|ay|ey|oy|."
)
ALIGN_PRIOR: Dict[str, str] = {
    "a": "اأإآعةىه",
    "b": "بپ",
    "c": "كسشص",
    "d": "دضذتط",
    "e": "اأإييةه",
    "f": "فڤ",
    "g": "جغقگچ",
    "h": "هحة",
    "i": "يإاى",
    "j": "جيچ",
    "k": "كقخ",
    "l": "ل",
    "m": "م",
    "n": "ن\u064b",
    "o": "وؤاأ",
    "p": "بپ",
    "q": "قك",
    "r": "ر",
    "s": "سصثزضش",
    "t": "تطثدة",
    "u": "وؤاأىي",
    "v": "فڤو",
    "w": "وؤ",
    "x": "كسز",
    "y": "يىأإا",
    "z": "زذظسصض",
    "2": "ءأإآؤئق",
    "3": "ع",
    "5": "خ",
    "6": "ط",
    "7": "ح",
    "8": "غق",
    "9": "صض",
    "3'": "غع",
    "7'": "خح",
    "6'": "ظط",
    "9'": "ضص",
    "sh": "ش",
    "kh": "خ",
    "gh": "غ",
    "th": "ثذتسزد",
    "dh": "ذضدز",
    "ch": "شكجچ",
    "ph": "ف",
    "ck": "ك",
    "qu": "كق",
    "ee": "ي",
    "oo": "و",
    "aa": "اآع",
    "ou": "و",
    "ow": "وؤا",
    "aw": "وؤا",
    "ay": "يياأ",
    "ey": "ييا",
    "oy": "وي",
}
ALIGN_VOWELS = frozenset({"a", "e", "i", "o", "u", "aa", "ee", "oo", "ou", "ow", "aw", "ay", "ey", "oy", "'"})
AR_WEAK_CHARS = frozenset("اأإآٱءؤئوىية\u064b")
EXACT_EXCEPTIONS = frozenset({("etc", "إلخ"), ("etc", "الخ")})


def strip_standalone_numbers(text: str) -> str:
    cleaned = SRC_THOUSANDS_RX.sub("", text)
    return SRC_NUM_RX.sub(lambda m: (m.group(1) + " ") if m.group(1) else " ", cleaned)


def source_skeleton(text: str, two_as_k: bool = False) -> str:
    out = strip_standalone_numbers(text.lower())
    if not out.isascii():
        out = unicodedata.normalize("NFKD", out).encode("ascii", "ignore").decode("ascii")
    for rx, repl in SRC_SKEL_RULES:
        out = rx.sub(repl, out)
    out = out.translate(SRC_SKEL_TRANS_2K if two_as_k else SRC_SKEL_TRANS)
    return RE_DUP_RX.sub(r"\1", out)


def target_skeleton(text: str) -> str:
    out = TRAIL_TGT_HEH_RX.sub(r"\1", text).translate(TGT_SKEL_TRANS)
    return RE_DUP_RX.sub(r"\1", out)


def skeleton_similarity(source: str, target: str) -> Tuple[float, Optional[str]]:
    """Fast O(L) consonant-skeleton similarity plus head/tail boundary check."""
    ps = source_skeleton(source, two_as_k=False)
    pt = target_skeleton(target)
    max_len = max(len(ps), len(pt))
    if max_len == 0:
        return (1.0, None) if max(len(source), len(target)) <= 12 else (0.0, "non_phonetic_skeleton")
    sim = 1.0 - fast_edit_distance(ps, pt) / max_len
    if "2" in source:
        psk = source_skeleton(source, two_as_k=True)
        mk = max(len(psk), len(pt))
        if mk:
            sim_k = 1.0 - fast_edit_distance(psk, pt) / mk
            if sim_k > sim:
                sim, ps, max_len = sim_k, psk, mk
    min_sim = 0.48 if max_len <= 2 else (0.58 if max_len <= 6 else 0.65)
    if sim < min_sim:
        return sim, "non_phonetic_skeleton"
    min_len = min(len(ps), len(pt))
    if min_len >= 20:
        w = min(14, min_len // 3)
        head_sim = 1.0 - fast_edit_distance(ps[:w], pt[:w]) / w
        tail_sim = 1.0 - fast_edit_distance(ps[-w:], pt[-w:]) / w
        if head_sim < 0.42 or tail_sim < 0.42:
            return sim, "boundary_mismatch"
    return sim, None


def reverse_arabic_to_franco(arabic: str) -> str:
    """Project Arabic script back into a canonical Franco phonetic string for bidirectional verification."""
    out = []
    for ch in ALL_HARAKAAT_RX.sub("", arabic):
        if ch in AR_TO_FRANCO_REVERSE:
            out.append(AR_TO_FRANCO_REVERSE[ch])
        elif ch.isspace():
            out.append(" ")
    return " ".join("".join(out).split())


def _canonicalize_franco_for_reverse(source: str) -> str:
    s = strip_standalone_numbers(source.lower())
    s = s.replace("3'", "gh").replace("7'", "5").replace("kh", "5").replace("ph", "f")
    s = s.replace("ch", "sh").replace("q", "2").replace("p", "b").replace("v", "f")
    s = re.sub(r"c(?=[eiy])", "s", s).replace("c", "k").replace("j", "g")
    s = s.replace("8", "gh").replace("6", "t").replace("9", "s").replace("-", "")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def _ngram_cosine(a: str, b: str, n: int) -> float:
    if len(a) < n or len(b) < n:
        return 1.0 - fast_edit_distance(a, b) / max(len(a), len(b), 1)
    ca = Counter(a[i : i + n] for i in range(len(a) - n + 1))
    cb = Counter(b[i : i + n] for i in range(len(b) - n + 1))
    dot = sum(v * cb[k] for k, v in ca.items() if k in cb)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    return dot / max(na * nb, 1e-9)


def reverse_ngram_similarity(source: str, target: str, n: int = 3) -> float:
    """Bidirectional character n-gram cosine similarity between Franco source and reverse-projected Arabic."""
    rev = reverse_arabic_to_franco(target)
    src = _canonicalize_franco_for_reverse(source)
    # 1. Vowel-collapsed stream (sensitive to long vowels and word structure)
    a = re.sub(r"[aeiou]+", "a", f"^{src}$")
    b = re.sub(r"[aeiou]+", "a", f"^{rev}$")
    sim_full = _ngram_cosine(a, b, n)
    # 2. Consonant-dominant stream (robust to omitted Arabic short vowels & English loanword vowels)
    ac = RE_DUP_RX.sub(r"\1", re.sub(r"[aeiouwy]+", "", f"^{src}$"))
    bc = RE_DUP_RX.sub(r"\1", re.sub(r"[aeiouwy]+", "", f"^{rev}$"))
    sim_cons = _ngram_cosine(ac, bc, min(n, 3))
    return max(sim_full, 0.5 * (sim_full + sim_cons))


@lru_cache(maxsize=131072)
def phonetic_word_cost(src_w: str, tgt_w: str) -> float:
    """Weighted monotonic character-unit alignment cost in [0, 1.35] (lower is better)."""
    if not src_w or not tgt_w:
        return 1.0
    tgt_clean = ALL_HARAKAAT_RX.sub("", tgt_w)
    if not tgt_clean:
        return 1.0
    if (src_w, tgt_clean) in EXACT_EXCEPTIONS:
        return 0.05
    max_raw = max(len(src_w), len(tgt_clean))
    if max_raw >= 8 and abs(len(src_w) - len(tgt_clean)) > int(0.75 * max_raw) + 3:
        return 1.0
    ss = source_skeleton(src_w, two_as_k=False)
    ts = target_skeleton(tgt_w)
    ssk = source_skeleton(src_w, two_as_k=True) if "2" in src_w else ss
    if len(src_w) >= 3 and len(tgt_clean) >= 3 and len(ts) >= 2 and (ss == ts or ssk == ts):
        return 0.04
    if len(ts) >= 2 and len(ss) >= 2:
        err0 = fast_edit_distance(ss, ts) / max(len(ss), len(ts))
        errk = fast_edit_distance(ssk, ts) / max(len(ssk), len(ts)) if ssk != ss else err0
        min_err = min(err0, errk)
        if min_err > 0.78:
            return min(1.0, 0.75 + 0.25 * min_err)

    spoken = src_w
    if not spoken.isascii():
        spoken = unicodedata.normalize("NFKD", spoken).encode("ascii", "ignore").decode("ascii") or src_w
    for rx, repl in SPOKEN_RULES:
        spoken = rx.sub(repl, spoken)
    units = PHONETIC_UNITS_RX.findall(spoken)
    n, m = len(units), len(tgt_clean)
    prev = [0.0] * (m + 1)
    for j, ch in enumerate(tgt_clean, 1):
        prev[j] = prev[j - 1] + (0.25 if ch in AR_WEAK_CHARS else 1.15)
    for i, u in enumerate(units, 1):
        skip = (
            0.20
            if u in ALIGN_VOWELS or (i > 1 and units[i - 2] == u)
            else (0.55 if u == "2" else 1.15)
        )
        allowed = ALIGN_PRIOR.get(u, "")
        curr = [prev[0] + skip]
        for j, ch in enumerate(tgt_clean, 1):
            sub = prev[j - 1] + (0.02 if ch in allowed else 1.35)
            drop = prev[j] + skip
            ins = curr[j - 1] + (0.25 if ch in AR_WEAK_CHARS else 1.15)
            curr.append(sub if sub <= drop and sub <= ins else (drop if drop <= ins else ins))
        prev = curr
    return prev[m] / max(n, m, 1)


def align_word_units(src_w: str, tgt_w: str) -> Tuple[List[str], List[str], float]:
    """Return optimal monotonic alignment (units, arabic_emissions, normalized_cost) for a word pair."""
    tgt_clean = ALL_HARAKAAT_RX.sub("", tgt_w)
    units = PHONETIC_UNITS_RX.findall(src_w)
    n, m = len(units), len(tgt_clean)
    if n == 0:
        return [], [], 1.0
    costs = [[0.0] * (m + 1) for _ in range(n + 1)]
    moves = [bytearray(m + 1) for _ in range(n + 1)]
    for j in range(1, m + 1):
        ch = tgt_clean[j - 1]
        costs[0][j] = costs[0][j - 1] + (0.30 if ch in AR_WEAK_CHARS else 1.10)
        moves[0][j] = 2
    for i, u in enumerate(units, 1):
        skip = 0.22 if u in ALIGN_VOWELS or (i > 1 and units[i - 2] == u) else 1.15
        prev, row, directions = costs[i - 1], costs[i], moves[i]
        row[0] = prev[0] + skip
        directions[0] = 1
        allowed = ALIGN_PRIOR.get(u, "")
        for j, ch in enumerate(tgt_clean, 1):
            best = prev[j - 1] + (0.02 if ch in allowed else 1.35)
            drop = prev[j] + skip
            ins = row[j - 1] + (0.30 if ch in AR_WEAK_CHARS else 1.10)
            if drop < best and drop <= ins:
                best, directions[j] = drop, 1
            elif ins < best:
                best, directions[j] = ins, 2
            row[j] = best
    emissions = [""] * n
    i, j = n, m
    while i or j:
        mv = moves[i][j]
        if mv != 1:
            emissions[max(0, i - 1)] = tgt_clean[j - 1] + emissions[max(0, i - 1)]
            j -= 1
        if mv != 2:
            i -= 1
    return units, emissions, costs[n][m] / max(n, m, 1)


def tokenize_for_alignment(source: str, target: str) -> Tuple[List[str], List[re.Match]]:
    """Extract aligned Latin/Arabizi tokens and Arabic target match spans."""
    cleaned = strip_standalone_numbers(source.lower())
    joined = ARTICLE_JOIN_RX.sub(r"\1", cleaned)
    joined = CLITIC_HYPHEN_RX.sub(r"\1", joined)
    xs: List[str] = []
    for raw in SRC_WORD_RX.findall(joined):
        tok = APOSTROPHE_KEEP_RX.sub("", raw.replace("-", ""))
        if tok and any(c.isalpha() for c in tok):
            xs.append(tok)
    ys = [m for m in TGT_WORD_RX.finditer(target) if any(ch not in "\u064b\u064c\u064d\u064e\u064f\u0650\u0651\u0652\u0653\u0654\u0655\u0670" for ch in m.group())]
    return xs, ys


def align_words_fast(xs, ys):
    """Greedy monotonic alignment with one-token lookahead for local splits, joins and gaps."""
    i = j = 0
    steps = []
    while i < len(xs) and j < len(ys):
        cost = phonetic_word_cost(xs[i], ys[j])
        di = dj = 1
        if cost > 0.36:
            candidates = [(cost, 1, 1, cost)]
            if i + 1 < len(xs):
                merged = phonetic_word_cost(xs[i] + xs[i+1], ys[j])
                candidates.append((merged + 0.10, 2, 1, merged))
                if phonetic_word_cost(xs[i+1], ys[j]) < 0.20:
                    candidates.append((0.40, 1, 0, 0.85))
            if j + 1 < len(ys):
                split = phonetic_word_cost(xs[i], ys[j] + ys[j+1])
                candidates.append((split + 0.10, 1, 2, split))
                if phonetic_word_cost(xs[i], ys[j+1]) < 0.20:
                    candidates.append((0.40, 0, 1, 0.85))
            _, di, dj, cost = min(candidates)
        steps.append((i, j, di, dj, cost))
        i += di
        j += dj
    steps.extend((k, j, 1, 0, 0.85) for k in range(i, len(xs)))
    steps.extend((i, k, 0, 1, 0.85) for k in range(j, len(ys)))
    return steps


def align_words(xs: Sequence[str], ys: Sequence[str]) -> List[Tuple[int, int, int, int, float]]:
    """Banded monotonic word alignment supporting 1:1, 2:1, 1:2, 2:2 merges and 1:0/0:1 gaps.

    Returns list of (src_idx, tgt_idx, di, dj, step_cost).
    """
    n, m = len(xs), len(ys)
    if n == 0 or m == 0:
        return []
    if n == m:
        diag = [phonetic_word_cost(x, y) for x, y in zip(xs, ys)]
        if all(c < 0.36 for c in diag) or n == 1:
            return [(i, i, 1, 1, c) for i, c in enumerate(diag)]

    band = max(4, abs(n - m) + 3)
    inf = 1e9
    dp: Dict[Tuple[int, int], float] = {(0, 0): 0.0}
    back: Dict[Tuple[int, int], Tuple[int, int, int, int, float]] = {}

    for i in range(n + 1):
        j_lo = max(0, i - band)
        j_hi = min(m, i + band)
        for j in range(j_lo, j_hi + 1):
            base = dp.get((i, j))
            if base is None:
                continue
            c11 = 1.0
            if i < n and j < m:
                c11 = phonetic_word_cost(xs[i], ys[j])
                nxt = base + c11
                if nxt < dp.get((i + 1, j + 1), inf):
                    dp[(i + 1, j + 1)] = nxt
                    back[(i + 1, j + 1)] = (i, j, 1, 1, c11)
            # 2-to-1 merge (e.g. w el -> وال, ma fish -> مفيش)
            if i + 1 < n and j < m:
                if len(xs[i]) <= 5 or len(xs[i + 1]) <= 5:
                    c = phonetic_word_cost(xs[i] + xs[i + 1], ys[j])
                    nxt = base + c * 1.45 + 0.04
                    if nxt < dp.get((i + 2, j + 1), inf):
                        dp[(i + 2, j + 1)] = nxt
                        back[(i + 2, j + 1)] = (i, j, 2, 1, c)
            # 1-to-2 split (e.g. felbalad -> في البلد, laptop -> لاب توب)
            if i < n and j + 1 < m:
                if len(ys[j]) <= 5 or len(ys[j + 1]) <= 5:
                    c = phonetic_word_cost(xs[i], ys[j] + ys[j + 1])
                    nxt = base + c * 1.45 + 0.04
                    if nxt < dp.get((i + 1, j + 2), inf):
                        dp[(i + 1, j + 2)] = nxt
                        back[(i + 1, j + 2)] = (i, j, 1, 2, c)
            # 2-to-2 boundary merge (e.g. fel bet -> في البيت)
            if i + 1 < n and j + 1 < m and c11 > 0.22 and (len(xs[i]) <= 4 or len(ys[j]) <= 4):
                c = phonetic_word_cost(xs[i] + xs[i + 1], ys[j] + ys[j + 1])
                nxt = base + c * 1.95 + 0.08
                if nxt < dp.get((i + 2, j + 2), inf):
                    dp[(i + 2, j + 2)] = nxt
                    back[(i + 2, j + 2)] = (i, j, 2, 2, c)
            # 1-to-0 / 0-to-1 gap
            if i < n and abs((i + 1) - j) <= band:
                c = 0.45 if len(xs[i]) == 1 else 0.85
                nxt = base + c
                if nxt < dp.get((i + 1, j), inf):
                    dp[(i + 1, j)] = nxt
                    back[(i + 1, j)] = (i, j, 1, 0, c)
            if j < m and abs(i - (j + 1)) <= band:
                c = 0.45 if len(ys[j]) == 1 else 0.85
                nxt = base + c
                if nxt < dp.get((i, j + 1), inf):
                    dp[(i, j + 1)] = nxt
                    back[(i, j + 1)] = (i, j, 0, 1, c)

    if (n, m) not in back:
        return []
    result: List[Tuple[int, int, int, int, float]] = []
    ci, cj = n, m
    while ci > 0 or cj > 0:
        pi, pj, di, dj, c = back[(ci, cj)]
        result.append((pi, pj, di, dj, c))
        ci, cj = pi, pj
    result.reverse()
    return result


def _dp_align_unit_lists(
    src_units: Sequence[str],
    tgt_units: Sequence[str],
    min_pair_sim: float = 0.55,
) -> List[Tuple[str, str]]:
    """Align parallel line/sentence lists via skeleton DP when counts differ slightly."""
    n, m = len(src_units), len(tgt_units)
    if n == 0 or m == 0:
        return []
    if n == m:
        return list(zip(src_units, tgt_units))
    # Bound DP when documents are huge or heavily mismatched
    if abs(n - m) > max(4, int(0.35 * max(n, m))) or max(n, m) > 80:
        return []
    src_skels = [source_skeleton(s) for s in src_units]
    tgt_skels = [target_skeleton(t) for t in tgt_units]

    def pair_sim(i: int, j: int) -> float:
        a, b = src_skels[i], tgt_skels[j]
        ml = max(len(a), len(b))
        if ml == 0:
            return 0.5
        return 1.0 - fast_edit_distance(a, b) / ml

    band = abs(n - m) + 2
    dp: Dict[Tuple[int, int], float] = {(0, 0): 0.0}
    back: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    gap_pen = -0.15
    for i in range(n + 1):
        for j in range(max(0, i - band), min(m, i + band) + 1):
            cur = dp.get((i, j))
            if cur is None:
                continue
            if i < n and j < m:
                sim = pair_sim(i, j)
                val = cur + sim
                if val > dp.get((i + 1, j + 1), -1e9):
                    dp[(i + 1, j + 1)] = val
                    back[(i + 1, j + 1)] = (i, j, 1)
            if i < n and abs((i + 1) - j) <= band:
                val = cur + gap_pen
                if val > dp.get((i + 1, j), -1e9):
                    dp[(i + 1, j)] = val
                    back[(i + 1, j)] = (i, j, 2)
            if j < m and abs(i - (j + 1)) <= band:
                val = cur + gap_pen
                if val > dp.get((i, j + 1), -1e9):
                    dp[(i, j + 1)] = val
                    back[(i, j + 1)] = (i, j, 3)

    if (n, m) not in back:
        return []
    aligned: List[Tuple[str, str]] = []
    ci, cj = n, m
    while ci > 0 or cj > 0:
        pi, pj, mv = back[(ci, cj)]
        if mv == 1:
            if pair_sim(pi, pj) >= min_pair_sim:
                aligned.append((src_units[pi], tgt_units[pj]))
        ci, cj = pi, pj
    aligned.reverse()
    return aligned


def segment_document_pair(source: str, target: str, max_len: int = 300) -> List[Tuple[str, str]]:
    """Split a multiline document into aligned bounded sentence pairs using skeleton DP recovery."""
    src_lines = [ln.strip() for ln in source.splitlines() if ln.strip()]
    tgt_lines = [ln.strip() for ln in target.splitlines() if ln.strip()]
    if not src_lines or not tgt_lines:
        return []

    if len(src_lines) == len(tgt_lines):
        line_pairs = list(zip(src_lines, tgt_lines))
    else:
        line_pairs = _dp_align_unit_lists(src_lines, tgt_lines, min_pair_sim=0.58)
        if not line_pairs:
            # Fallback to single joined pair only if within window
            joined_s, joined_t = " ".join(src_lines), " ".join(tgt_lines)
            line_pairs = [(joined_s, joined_t)]

    segments: List[Tuple[str, str]] = []
    for s_line, t_line in line_pairs:
        if max(len(s_line), len(t_line)) <= max_len:
            segments.append((s_line, t_line))
            continue
        s_sents = split_sentences(s_line)
        t_sents = split_sentences(t_line)
        if len(s_sents) == len(t_sents) and len(s_sents) > 1:
            segments.extend(zip(s_sents, t_sents))
        elif len(s_sents) > 1 and len(t_sents) > 1:
            recovered = _dp_align_unit_lists(s_sents, t_sents, min_pair_sim=0.58)
            if recovered:
                segments.extend(recovered)
            else:
                segments.append((s_line, t_line))
        else:
            segments.append((s_line, t_line))
    return segments
