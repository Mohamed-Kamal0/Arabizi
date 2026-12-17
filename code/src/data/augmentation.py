"""Data-driven, target-preserving realistic Franco spelling augmentation (training-only).

Augmentation probabilities and variant tables are learned strictly from high-confidence
training pairs after dataset splitting. Never applied to validation or test splits.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from .normalization import EN_RX, FR_RX
from .phonetic import phonetic_word_cost, tokenize_for_alignment

WORD_TOKEN_RX = re.compile(r"\b[a-zA-Z0-9']+\b")
CLITIC_HYPHEN_JITTER_RX = re.compile(r"\b(el|al|il|wel|bel|fel|lel)-([a-zA-Z2356789])")
CLITIC_SPACE_JITTER_RX = re.compile(r"\b(el|al) ([a-zA-Z2356789]{3,})")

# Safe, target-preserving phonetic equivalences in Egyptian Franco
SAFE_PHONETIC_SUBS: List[Tuple[str, str, float]] = [
    ("kh", "5", 0.35),
    ("5", "kh", 0.35),
    ("gh", "3'", 0.25),
    ("3'", "gh", 0.35),
    ("ee", "i", 0.30),
    ("ee", "e", 0.25),
    ("oo", "o", 0.30),
    ("oo", "u", 0.25),
    ("ou", "oo", 0.25),
    ("aa", "a", 0.30),
    ("ay", "ai", 0.25),
    ("ey", "ei", 0.25),
]


class FrancoAugmenter:
    """Realistic training-time Franco spelling augmenter preserving exact Arabic targets."""

    def __init__(
        self,
        variant_map: Optional[Dict[str, Tuple[List[str], List[float]]]] = None,
        *,
        word_swap_prob: float = 0.12,
        phonetic_sub_prob: float = 0.06,
        vowel_drop_prob: float = 0.05,
        clitic_jitter_prob: float = 0.10,
        case_jitter_prob: float = 0.15,
        max_len: int = 300,
    ) -> None:
        self.variant_map = variant_map or {}
        self.word_swap_prob = word_swap_prob
        self.phonetic_sub_prob = phonetic_sub_prob
        self.vowel_drop_prob = vowel_drop_prob
        self.clitic_jitter_prob = clitic_jitter_prob
        self.case_jitter_prob = case_jitter_prob
        self.max_len = max_len

    @classmethod
    def fit_from_training(
        cls,
        sources: Sequence[str],
        targets: Sequence[str],
        scores: Optional[Sequence[float]] = None,
        *,
        min_score: float = 0.80,
        min_count: int = 2,
        max_scan: int = 250_000,
        **kwargs,
    ) -> "FrancoAugmenter":
        """Learn observed Franco spelling variants that map to the exact same Arabic word."""
        by_target: Dict[str, Counter] = defaultdict(Counter)
        n = min(len(sources), max_scan)
        for idx in range(n):
            if scores is not None and scores[idx] < min_score:
                continue
            s, t = sources[idx], targets[idx]
            xs, spans = tokenize_for_alignment(s, t)
            if len(xs) != len(spans):
                continue
            for x, sp in zip(xs, spans):
                if len(x) < 3 or EN_RX.fullmatch(x):
                    continue
                y = sp.group()
                if phonetic_word_cost(x, y) <= 0.18:
                    by_target[y][x] += 1

        raw_opts: Dict[str, Counter] = defaultdict(Counter)
        for counts in by_target.values():
            top = [(w, c) for w, c in counts.most_common(12) if c >= min_count and not EN_RX.fullmatch(w)]
            if len(top) < 2:
                continue
            for w, _ in top:
                skel_w = re.sub(r"[aeiou]", "", re.sub(r"(.)\1+", r"\1", w))
                if len(skel_w) < 2:
                    continue
                for alt, cnt in top:
                    if alt == w:
                        continue
                    skel_a = re.sub(r"[aeiou]", "", re.sub(r"(.)\1+", r"\1", alt))
                    if skel_a == skel_w:
                        raw_opts[w][alt] += cnt

        variant_map: Dict[str, Tuple[List[str], List[float]]] = {}
        for w, alts in raw_opts.items():
            words = list(alts.keys())
            weights = [float(alts[k]) for k in words]
            variant_map[w] = (words, weights)

        return cls(variant_map=variant_map, **kwargs)

    @classmethod
    def from_word_priors(cls, priors, **kwargs):
        groups = defaultdict(list)
        for word, targets in priors.items():
            if len(word) < 3 or EN_RX.fullmatch(word) or not targets:
                continue
            target, prob = max(targets.items(), key=lambda item: item[1])
            skeleton = re.sub("[aeiou]", "", word)
            if prob >= 0.97 and len(skeleton) >= 2:
                groups[target, skeleton].append(word)
        variants = {}
        for group in groups.values():
            if len(group) > 1:
                for word in group:
                    others = [v for v in group if v != word]
                    variants[word] = (others, [1.0] * len(others))
        return cls(variant_map=variants, **kwargs)

    def _mutate_franco_word(self, word: str, rng: random.Random) -> str:
        low = word.lower()
        if len(low) < 3 or EN_RX.fullmatch(low) or low.isdigit():
            return word

        # 1. Observed dataset spelling variant (highest fidelity)
        if low in self.variant_map and rng.random() < self.word_swap_prob:
            choices, weights = self.variant_map[low]
            chosen = rng.choices(choices, weights=weights, k=1)[0]
            return chosen.capitalize() if word[0].isupper() else chosen

        if not FR_RX.search(low) or re.search(r"\d{2,}", low):
            return word

        # 2. Safe Franco phonetic equivalence substitution
        if rng.random() < self.phonetic_sub_prob:
            applicable = [(a, b, p) for a, b, p in SAFE_PHONETIC_SUBS if a in low]
            if applicable:
                a, b, p = rng.choice(applicable)
                if rng.random() < p:
                    mutated = low.replace(a, b, 1)
                    return mutated.capitalize() if word[0].isupper() else mutated

        # 3. Optional interior short-vowel drop (common in fast Egyptian Arabizi: katab -> ktb / katb)
        if len(low) >= 5 and rng.random() < self.vowel_drop_prob:
            interior_vowels = [i for i in range(1, len(low) - 1) if low[i] in "aeio" and low[i - 1] not in "aeiou" and low[i + 1] not in "aeiou"]
            if interior_vowels:
                drop_i = rng.choice(interior_vowels)
                mutated = low[:drop_i] + low[drop_i + 1 :]
                return mutated.capitalize() if word[0].isupper() else mutated

        return word

    def augment(self, source: str, rng: random.Random) -> str:
        """Produce a realistic, target-preserving Franco spelling variant."""
        out = WORD_TOKEN_RX.sub(lambda m: self._mutate_franco_word(m.group(0), rng), source)

        # Clitic hyphenation / spacing variation (e.g., el-gam3a <-> el gam3a)
        if rng.random() < self.clitic_jitter_prob:
            if "-" in out:
                out = CLITIC_HYPHEN_JITTER_RX.sub(r"\1 \2", out, count=2)
            else:
                out = CLITIC_SPACE_JITTER_RX.sub(r"\1-\2", out, count=1)

        # Realistic casing jitter (lowercase vs original vs sentence-case)
        if rng.random() < self.case_jitter_prob:
            r = rng.random()
            if r < 0.65:
                out = out.lower()
            elif r < 0.90 and len(out) > 1:
                out = out[0].upper() + out[1:].lower()
            else:
                out = out.upper() if len(out) <= 24 else out.lower()

        return out if len(out) <= self.max_len else source
