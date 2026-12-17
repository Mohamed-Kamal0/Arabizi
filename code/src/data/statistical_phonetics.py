"""Statistical many-to-many phonetic alignment probability model (zero external data).

Powers BOTH:
  1. Area 1 (Run-Once Data Cleaning): out-of-fold probabilistic many-to-many unit emission
     scoring, noisy-label detection, and consensus lexical verification.
  2. Area 3 (Intelligent Decoding): statistical phonetic log-likelihood scoring, word-level
     probabilistic consistency, and alignment-aware N-best candidate reranking.

Trained strictly on the cleaned training split (never validation/test) and exported once as
`cleaned_dataset/phonetic_stats.json` (also embedded into portable `best_model.pt` checkpoints).
"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .normalization import numbers_match
from .phonetic import (
    ALL_HARAKAAT_RX,
    PHONETIC_UNITS_RX,
    align_word_units,
    align_words,
    phonetic_word_cost,
    reverse_ngram_similarity,
    skeleton_similarity,
    tokenize_for_alignment,
)
from .semantic import KNOWN_SEMANTIC_PAIRS, detect_semantic_translation


def _unit_ctx_key(units: Sequence[str], i: int) -> Tuple[str, str]:
    left = units[i - 1] if i > 0 else "^"
    right = units[i + 1] if i + 1 < len(units) else "$"
    return f"{left}|{units[i]}|{right}", units[i]


class StatisticalPhoneticModel:
    """Compact, serializable statistical many-to-many Franco-to-Arabic phonetic probability table.

    Stores:
      - `uni_logp`: unigram conditional log-probs log P(ar_unit | fr_unit)
      - `ctx_logp`: trigram-context conditional log-probs log P(ar_unit | left, fr_unit, right)
      - `word_prior`: high-support word-level probabilistic mapping P(ar_word | fr_word)
    """

    def __init__(
        self,
        *,
        uni_logp: Optional[Dict[str, Dict[str, float]]] = None,
        ctx_logp: Optional[Dict[str, Dict[str, float]]] = None,
        word_prior: Optional[Dict[str, Dict[str, float]]] = None,
        min_logp: float = -7.5,
        trained_pairs: int = 0,
    ) -> None:
        self.uni_logp: Dict[str, Dict[str, float]] = uni_logp or {}
        self.ctx_logp: Dict[str, Dict[str, float]] = ctx_logp or {}
        self.word_prior: Dict[str, Dict[str, float]] = word_prior or {}
        self.min_logp: float = float(min_logp)
        self.trained_pairs: int = int(trained_pairs)

    @classmethod
    def from_counts(
        cls,
        emissions: Dict[Tuple[str, ...], Counter],
        lexicon: Dict[str, Counter],
        *,
        trained_pairs: int = 0,
        max_ctx_keys: int = 6000,
        max_word_keys: int = 12000,
        min_ctx_count: int = 6,
        min_word_count: int = 4,
        alpha: float = 0.25,
    ) -> "StatisticalPhoneticModel":
        """Build smoothed, compact probability tables directly from Counter tables."""
        uni_logp: Dict[str, Dict[str, float]] = {}
        ctx_candidates: List[Tuple[int, str, Counter]] = []

        for key, cnts in emissions.items():
            if not cnts:
                continue
            tot = sum(cnts.values())
            if len(key) == 1:
                u = key[0]
                denom = tot + alpha * (len(cnts) + 1)
                uni_logp[u] = {
                    em: round(math.log((c + alpha) / denom), 4)
                    for em, c in cnts.most_common(12)
                }
            elif len(key) == 3 and tot >= min_ctx_count:
                ctx_str = f"{key[0]}|{key[1]}|{key[2]}"
                ctx_candidates.append((tot, ctx_str, cnts))

        ctx_candidates.sort(key=lambda x: x[0], reverse=True)
        ctx_logp: Dict[str, Dict[str, float]] = {}
        for tot, ctx_str, cnts in ctx_candidates[:max_ctx_keys]:
            denom = tot + alpha * (len(cnts) + 1)
            ctx_logp[ctx_str] = {
                em: round(math.log((c + alpha) / denom), 4)
                for em, c in cnts.most_common(6)
            }

        # Retain high-support, high-confidence word priors for decoding verification
        word_candidates: List[Tuple[int, str, Counter]] = []
        for w, cnts in lexicon.items():
            tot = sum(cnts.values())
            if tot >= min_word_count:
                word_candidates.append((tot, w, cnts))
        word_candidates.sort(key=lambda x: x[0], reverse=True)
        word_prior: Dict[str, Dict[str, float]] = {}
        for tot, w, cnts in word_candidates[:max_word_keys]:
            top_map: Dict[str, float] = {}
            for ar_w, c in cnts.most_common(4):
                p = c / float(tot)
                if p >= 0.08:
                    top_map[ar_w] = round(p, 4)
            if top_map:
                word_prior[w] = top_map

        return cls(
            uni_logp=uni_logp,
            ctx_logp=ctx_logp,
            word_prior=word_prior,
            trained_pairs=trained_pairs,
        )

    @classmethod
    def fit(
        cls,
        pairs: Iterable[Tuple[str, str]],
        *,
        max_pairs: int = 80_000,
        max_word_cost: float = 0.28,
        min_ctx_count: int = 4,
        min_word_count: int = 3,
    ) -> "StatisticalPhoneticModel":
        """Learn probabilistic many-to-many Franco->Arabic unit mappings strictly from training pairs."""
        emissions: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        lexicon: Dict[str, Counter] = defaultdict(Counter)
        used = 0
        for src, tgt in pairs:
            if used >= max_pairs:
                break
            xs, spans = tokenize_for_alignment(src, tgt)
            ys = [m.group() for m in spans]
            if not xs or not ys:
                continue
            if len(xs) == len(ys):
                aligned_pairs = list(zip(xs, ys))
            else:
                al = align_words(xs, ys)
                aligned_pairs = [
                    (xs[i], ys[j]) for i, j, di, dj, c in al if di == 1 and dj == 1 and c <= max_word_cost
                ]
            ok_any = False
            for x, y in aligned_pairs:
                if (x, y) in KNOWN_SEMANTIC_PAIRS or phonetic_word_cost(x, y) > max_word_cost:
                    continue
                lexicon[x][y] += 1
                units, outs, _ = align_word_units(x, y)
                for idx, em in enumerate(outs):
                    left = units[idx - 1] if idx > 0 else "^"
                    right = units[idx + 1] if idx + 1 < len(units) else "$"
                    emissions[(left, units[idx], right)][em] += 1
                    emissions[(units[idx],)][em] += 1
                ok_any = True
            if ok_any:
                used += 1
        return cls.from_counts(
            emissions,
            lexicon,
            trained_pairs=used,
            min_ctx_count=min_ctx_count,
            min_word_count=min_word_count,
        )

    def unit_logprob(self, ctx_key: str, uni_key: str, ar_emission: str) -> float:
        """Interpolated smoothed log P(ar_emission | context, fr_unit)."""
        ctx_tbl = self.ctx_logp.get(ctx_key)
        uni_tbl = self.uni_logp.get(uni_key)
        lp_ctx = ctx_tbl.get(ar_emission) if ctx_tbl else None
        lp_uni = uni_tbl.get(ar_emission) if uni_tbl else None
        if lp_ctx is not None and lp_uni is not None:
            return 0.70 * lp_ctx + 0.30 * lp_uni
        if lp_ctx is not None:
            return lp_ctx
        if lp_uni is not None:
            return lp_uni
        return self.min_logp

    @lru_cache(maxsize=32768)
    def word_alignment_score(self, fr_word: str, ar_word: str) -> Tuple[float, float]:
        """Return (normalized_unit_prob_score in [0, 1], word_prior_prob in [0, 1])."""
        ar_clean = ALL_HARAKAAT_RX.sub("", ar_word)
        if not fr_word or not ar_clean:
            return 0.0, 0.0
        units, outs, _ = align_word_units(fr_word, ar_clean)
        if not units:
            return 0.0, 0.0
        lp_sum = 0.0
        for idx, em in enumerate(outs):
            ctx_k, uni_k = _unit_ctx_key(units, idx)
            lp_sum += self.unit_logprob(ctx_k, uni_k, em)
        avg_lp = lp_sum / float(len(units))
        # Map avg log-prob (typically [-5.5, -0.1]) smoothly into [0, 1]
        unit_score = max(0.0, min(1.0, math.exp(max(-6.0, avg_lp * 0.55))))
        wp = self.word_prior.get(fr_word, {}).get(ar_clean, 0.0)
        return unit_score, wp

    def score_candidate(self, source: str, candidate: str) -> Dict[str, float]:
        """Comprehensive alignment-aware statistical phonetic score for N-best reranking & cleaning."""
        if not candidate or not candidate.strip():
            return {"combined": -1.0, "stat_unit": 0.0, "word_prior": 0.0, "align_rule": 0.0, "coverage": 0.0, "reverse": 0.0, "skeleton": 0.0, "semantic_penalty": 0.0}

        skel_sim, _ = skeleton_similarity(source, candidate)
        rev_sim = reverse_ngram_similarity(source, candidate)
        xs, spans = tokenize_for_alignment(source, candidate)
        ys = [m.group() for m in spans]
        if not xs or not ys:
            base = 0.50 * skel_sim + 0.50 * rev_sim
            return {"combined": base, "stat_unit": base, "word_prior": 0.0, "align_rule": base, "coverage": 1.0, "reverse": rev_sim, "skeleton": skel_sim, "semantic_penalty": 0.0}

        alignment = align_words(xs, ys)
        if not alignment:
            base = 0.40 * skel_sim + 0.40 * rev_sim
            return {"combined": base, "stat_unit": 0.0, "word_prior": 0.0, "align_rule": base, "coverage": 0.0, "reverse": rev_sim, "skeleton": skel_sim, "semantic_penalty": 0.0}

        total_w = sum(max(di, dj) for _, _, di, dj, _ in alignment)
        rule_score = max(0.0, 1.0 - sum(c * max(di, dj) for _, _, di, dj, c in alignment) / max(total_w, 1))
        covered = sum(di for _, _, di, dj, _ in alignment if di > 0 and dj > 0)
        coverage = covered / max(len(xs), 1)

        # Statistical many-to-many unit probability + training word prior
        has_stats = bool(self.uni_logp)
        stat_sum = 0.0
        stat_cnt = 0
        wp_sum = 0.0
        wp_cnt = 0
        if has_stats:
            for i, j, di, dj, _ in alignment:
                if di > 0 and dj > 0:
                    xw = "".join(xs[i : i + di])
                    yw = "".join(ys[j : j + dj])
                    us, wp = self.word_alignment_score(xw, yw)
                    w = max(di, dj)
                    stat_sum += us * w
                    stat_cnt += w
                    if xw in self.word_prior:
                        wp_sum += wp * w
                        wp_cnt += w
        stat_unit = (stat_sum / stat_cnt) if stat_cnt > 0 else rule_score
        word_prior_score = (wp_sum / wp_cnt) if wp_cnt > 0 else stat_unit

        # Penalties: semantic English translation, missing/extra words, numeric corruption
        sem = detect_semantic_translation(xs, ys, alignment)
        sem_pen = 0.65 if sem["is_semantic"] else 0.0
        ratio = len(ys) / max(len(xs), 1)
        len_pen = 0.25 if (len(xs) >= 3 and (ratio < 0.55 or ratio > 1.65)) else 0.0
        cov_pen = 0.30 * max(0.0, 0.85 - coverage)
        num_pen = 0.0 if numbers_match(source, candidate) else 0.35

        if has_stats:
            combined = (
                0.30 * stat_unit
                + 0.12 * word_prior_score
                + 0.26 * rule_score
                + 0.18 * rev_sim
                + 0.14 * skel_sim
                - sem_pen
                - len_pen
                - cov_pen
                - num_pen
            )
        else:
            combined = (
                0.42 * rule_score
                + 0.30 * rev_sim
                + 0.28 * skel_sim
                - sem_pen
                - len_pen
                - cov_pen
                - num_pen
            )
        return {
            "combined": float(combined),
            "stat_unit": float(stat_unit),
            "word_prior": float(word_prior_score),
            "align_rule": float(rule_score),
            "coverage": float(coverage),
            "reverse": float(rev_sim),
            "skeleton": float(skel_sim),
            "semantic_penalty": float(sem_pen),
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "format": "franco_stat_phonetics_v1",
            "trained_pairs": self.trained_pairs,
            "min_logp": self.min_logp,
            "uni_logp": self.uni_logp,
            "ctx_logp": self.ctx_logp,
            "word_prior": self.word_prior,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "StatisticalPhoneticModel":
        return cls(
            uni_logp=payload.get("uni_logp", {}),
            ctx_logp=payload.get("ctx_logp", {}),
            word_prior=payload.get("word_prior", {}),
            min_logp=float(payload.get("min_logp", -7.5)),
            trained_pairs=int(payload.get("trained_pairs", 0)),
        )

    def save(self, path: Path | str) -> Path:
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")
        return dest

    @classmethod
    def load(cls, path: Path | str) -> "StatisticalPhoneticModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
