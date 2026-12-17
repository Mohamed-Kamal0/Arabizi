"""Training-only character tokenizer, phonetic character features, and optional BPE ablation tokenizer."""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .normalization import basic_unicode_clean, normalize_source

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SPECIAL_TOKENS = ["<pad>", "<bos>", "<eos>", "<unk>"]

NUM_CHAR_TYPES = 9
NUM_BOUNDARY_TYPES = 5

ARABIZI_DIGITS = frozenset("2356789")
LATIN_VOWELS = frozenset("aeiouyAEIOUY")
CLITIC_MARKERS = frozenset("-'")


def char_phonetic_type(ch: str) -> int:
    """Map an input character to one of 9 phonetic/structural type IDs."""
    if not ch or ch in SPECIAL_TOKENS:
        return 0
    if ch.isspace():
        return 1
    if ch in ARABIZI_DIGITS:
        return 2
    if ch.isdigit():
        return 3
    if ch in LATIN_VOWELS:
        return 4
    if ch.isalpha():
        return 5
    if ch in CLITIC_MARKERS:
        return 6
    if not ch.isalnum():
        return 7
    return 8


def compute_word_boundaries_and_groups(text: str) -> Tuple[List[int], List[int]]:
    """Compute per-character word-boundary IDs and word-group IDs for open-vocabulary word pooling.

    Boundary classes:
      0: non-word (pad / BOS / EOS / space / punctuation)
      1: single-character word
      2: start of multi-char word
      3: middle of multi-char word
      4: end of multi-char word
    """
    n = len(text)
    boundaries = [0] * (n + 2)  # includes BOS at 0 and EOS at n+1
    groups = [0] * (n + 2)
    word_id = 0
    i = 0
    while i < n:
        if text[i].isalnum() or text[i] == "'":
            start = i
            while i < n and (text[i].isalnum() or text[i] == "'"):
                i += 1
            end = i
            word_id += 1
            length = end - start
            for pos in range(start, end):
                groups[pos + 1] = word_id
                if length == 1:
                    boundaries[pos + 1] = 1
                elif pos == start:
                    boundaries[pos + 1] = 2
                elif pos == end - 1:
                    boundaries[pos + 1] = 4
                else:
                    boundaries[pos + 1] = 3
        else:
            i += 1
    return boundaries, groups


class CharacterTokenizer:
    """Character-level tokenizer fitted strictly on training data."""

    def __init__(
        self,
        src_vocab: Sequence[str],
        tgt_vocab: Sequence[str],
        *,
        lowercase_source: bool = False,
        kind: str = "char",
    ) -> None:
        self.kind = kind
        self.lowercase_source = bool(lowercase_source)
        self.src_tokens = list(src_vocab)
        self.tgt_tokens = list(tgt_vocab)
        self.src_to_id = {c: i for i, c in enumerate(self.src_tokens)}
        self.tgt_to_id = {c: i for i, c in enumerate(self.tgt_tokens)}
        self.src_char_types = [0, 0, 0, 0] + [char_phonetic_type(c) for c in self.src_tokens[4:]]

    @property
    def src_vocab_size(self) -> int:
        return len(self.src_tokens)

    @property
    def tgt_vocab_size(self) -> int:
        return len(self.tgt_tokens)

    @classmethod
    def fit(
        cls,
        sources: Iterable[str],
        targets: Iterable[str],
        *,
        min_freq: int = 2,
        lowercase_source: bool = False,
    ) -> "CharacterTokenizer":
        src_counts: Counter = Counter()
        tgt_counts: Counter = Counter()
        for s in sources:
            text = basic_unicode_clean(s)
            if lowercase_source:
                text = text.lower()
            src_counts.update(text)
        for t in targets:
            tgt_counts.update(basic_unicode_clean(t))

        # Always include core printable ASCII in source so unseen punctuation/digits work cleanly
        base_src = set(chr(c) for c in range(32, 127))
        learned_src = {c for c, n in src_counts.items() if n >= min_freq and c not in SPECIAL_TOKENS}
        src_vocab = SPECIAL_TOKENS + sorted(base_src | learned_src)

        learned_tgt = {c for c, n in tgt_counts.items() if n >= min_freq and c not in SPECIAL_TOKENS}
        # Guarantee space, digits, and core Arabic alphabet if min_freq is high on tiny smoke datasets
        if len(learned_tgt) < 20:
            learned_tgt = {c for c in tgt_counts if c not in SPECIAL_TOKENS}
        tgt_vocab = SPECIAL_TOKENS + sorted(learned_tgt)
        return cls(src_vocab, tgt_vocab, lowercase_source=lowercase_source, kind="char")

    def prepare_source_text(self, text: str) -> str:
        return normalize_source(text, lowercase=self.lowercase_source)[0]

    def encode_source(self, text: str, max_len: int = 320) -> Tuple[List[int], List[int], List[int]]:
        s = self.prepare_source_text(text)[:max_len]
        ids = [BOS_ID] + [self.src_to_id.get(c, UNK_ID) for c in s] + [EOS_ID]
        boundaries, groups = compute_word_boundaries_and_groups(s)
        return ids, boundaries, groups

    def encode_target(self, text: str, max_len: int = 350) -> List[int]:
        t = basic_unicode_clean(text)[:max_len]
        return [BOS_ID] + [self.tgt_to_id.get(c, UNK_ID) for c in t] + [EOS_ID]

    def decode_target(self, ids: Sequence[int]) -> str:
        out: List[str] = []
        n_vocab = len(self.tgt_tokens)
        for idx in ids:
            if idx == EOS_ID:
                break
            if idx >= len(SPECIAL_TOKENS) and idx < n_vocab:
                out.append(self.tgt_tokens[idx])
        return "".join(out)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "lowercase_source": self.lowercase_source,
            "src_tokens": self.src_tokens,
            "tgt_tokens": self.tgt_tokens,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CharacterTokenizer":
        if payload.get("kind") == "bpe":
            return SubwordBPETokenizer.from_dict(payload)
        return cls(
            src_vocab=payload["src_tokens"],
            tgt_vocab=payload["tgt_tokens"],
            lowercase_source=payload.get("lowercase_source", False),
            kind=payload.get("kind", "char"),
        )

    def save(self, path: Path | str) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "CharacterTokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


class SubwordBPETokenizer(CharacterTokenizer):
    """Lightweight pure-Python BPE tokenizer fitted exclusively on training text (for char-vs-subword ablation)."""

    def __init__(
        self,
        src_vocab: Sequence[str],
        tgt_vocab: Sequence[str],
        src_merges: Sequence[Tuple[str, str]],
        tgt_merges: Sequence[Tuple[str, str]],
        *,
        lowercase_source: bool = False,
    ) -> None:
        super().__init__(src_vocab, tgt_vocab, lowercase_source=lowercase_source, kind="bpe")
        self.src_merges = [tuple(m) for m in src_merges]
        self.tgt_merges = [tuple(m) for m in tgt_merges]
        self._src_ranks = {pair: i for i, pair in enumerate(self.src_merges)}
        self._tgt_ranks = {pair: i for i, pair in enumerate(self.tgt_merges)}
        self.src_char_types = [0, 0, 0, 0] + [char_phonetic_type(tok[0] if tok else "") for tok in self.src_tokens[4:]]

    @staticmethod
    def _learn_bpe(texts: Iterable[str], num_merges: int = 512, max_samples: int = 100_000) -> Tuple[List[str], List[Tuple[str, str]]]:
        word_freqs: Counter = Counter()
        for i, text in enumerate(texts):
            if i >= max_samples:
                break
            for w in re.findall(r"\S+|\s+", text):
                word_freqs[tuple(w)] += 1

        vocab_set = set()
        for syms in word_freqs:
            vocab_set.update(syms)

        merges: List[Tuple[str, str]] = []
        for _ in range(num_merges):
            pairs: Counter = Counter()
            for syms, freq in word_freqs.items():
                for j in range(len(syms) - 1):
                    pairs[(syms[j], syms[j + 1])] += freq
            if not pairs:
                break
            best_pair, best_freq = pairs.most_common(1)[0]
            if best_freq < 3:
                break
            merges.append(best_pair)
            merged_tok = best_pair[0] + best_pair[1]
            vocab_set.add(merged_tok)
            new_freqs: Counter = Counter()
            a, b = best_pair
            for syms, freq in word_freqs.items():
                out = []
                k = 0
                n = len(syms)
                while k < n:
                    if k + 1 < n and syms[k] == a and syms[k + 1] == b:
                        out.append(merged_tok)
                        k += 2
                    else:
                        out.append(syms[k])
                        k += 1
                new_freqs[tuple(out)] += freq
            word_freqs = new_freqs

        return SPECIAL_TOKENS + sorted(vocab_set - set(SPECIAL_TOKENS)), merges

    @staticmethod
    def _apply_bpe(token: str, ranks: Dict[Tuple[str, str], int]) -> List[str]:
        syms = list(token)
        if len(syms) <= 1 or not ranks:
            return syms
        while len(syms) > 1:
            best_idx = -1
            best_rank = 10**9
            for i in range(len(syms) - 1):
                r = ranks.get((syms[i], syms[i + 1]))
                if r is not None and r < best_rank:
                    best_rank = r
                    best_idx = i
            if best_idx < 0:
                break
            syms = syms[:best_idx] + [syms[best_idx] + syms[best_idx + 1]] + syms[best_idx + 2 :]
        return syms

    @classmethod
    def fit_bpe(
        cls,
        sources: Sequence[str],
        targets: Sequence[str],
        *,
        num_merges: int = 512,
        lowercase_source: bool = False,
    ) -> "SubwordBPETokenizer":
        prep_s = [basic_unicode_clean(s).lower() if lowercase_source else basic_unicode_clean(s) for s in sources]
        prep_t = [basic_unicode_clean(t) for t in targets]
        src_vocab, src_merges = cls._learn_bpe(prep_s, num_merges=num_merges)
        tgt_vocab, tgt_merges = cls._learn_bpe(prep_t, num_merges=num_merges)
        return cls(src_vocab, tgt_vocab, src_merges, tgt_merges, lowercase_source=lowercase_source)

    def encode_source(self, text: str, max_len: int = 320) -> Tuple[List[int], List[int], List[int]]:
        s = self.prepare_source_text(text)[:max_len]
        pieces: List[str] = []
        boundaries: List[int] = [0]
        groups: List[int] = [0]
        wid = 0
        for chunk in re.findall(r"\S+|\s+", s):
            sub = self._apply_bpe(chunk, self._src_ranks)
            is_word = any(c.isalnum() for c in chunk)
            if is_word:
                wid += 1
            for j, p in enumerate(sub):
                pieces.append(p)
                groups.append(wid if is_word else 0)
                if not is_word:
                    boundaries.append(0)
                elif len(sub) == 1:
                    boundaries.append(1)
                elif j == 0:
                    boundaries.append(2)
                elif j == len(sub) - 1:
                    boundaries.append(4)
                else:
                    boundaries.append(3)
        boundaries.append(0)
        groups.append(0)
        ids = [BOS_ID] + [self.src_to_id.get(p, UNK_ID) for p in pieces] + [EOS_ID]
        return ids, boundaries, groups

    def encode_target(self, text: str, max_len: int = 350) -> List[int]:
        t = basic_unicode_clean(text)[:max_len]
        pieces: List[str] = []
        for chunk in re.findall(r"\S+|\s+", t):
            pieces.extend(self._apply_bpe(chunk, self._tgt_ranks))
        return [BOS_ID] + [self.tgt_to_id.get(p, UNK_ID) for p in pieces] + [EOS_ID]

    def to_dict(self) -> Dict[str, Any]:
        base = super().to_dict()
        base["src_merges"] = [list(m) for m in self.src_merges]
        base["tgt_merges"] = [list(m) for m in self.tgt_merges]
        return base

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "SubwordBPETokenizer":
        return cls(
            src_vocab=payload["src_tokens"],
            tgt_vocab=payload["tgt_tokens"],
            src_merges=[tuple(m) for m in payload.get("src_merges", [])],
            tgt_merges=[tuple(m) for m in payload.get("tgt_merges", [])],
            lowercase_source=payload.get("lowercase_source", False),
        )
