"""Exact corpus-level CER, WER, exact match, Myers edit-type decomposition, and paired bootstrap CI."""
from __future__ import annotations

from ..utils.io import sha256_json

import os
import random
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from rapidfuzz.distance.Levenshtein import distance as levenshtein_distance
except ImportError:  # pragma: no cover
    from ..data.phonetic import fast_edit_distance as levenshtein_distance


_BASE_PROTOCOL = "raw_unicode_corpus_cer_total_edits_div_total_ref_chars"
# Official (TA-confirmed) protocol strips leading/trailing whitespace; FRANCO_EVAL_STRIP=0 reproduces old runs.
EVALUATION_PROTOCOL = _BASE_PROTOCOL + ("" if os.environ.get("FRANCO_EVAL_STRIP") == "0" else "_strip_edges")


def evaluation_text(text):
    """Official whitespace policy (TA-confirmed): strip leading/trailing whitespace of both sides.

    FRANCO_EVAL_STRIP=0 restores the old unstripped protocol for reproducing earlier numbers only.
    """
    value = text or ""
    return value if os.environ.get("FRANCO_EVAL_STRIP") == "0" else value.strip()


def evaluation_identity(panel, full_rows):
    return {"evaluation_protocol": EVALUATION_PROTOCOL,
            "validation_panel_sha256": sha256_json([(r["ID"], r["Franco"], r["Egyptian"]) for r in panel]),
            "full_validation_panel": len(panel) == full_rows}


def word_edit_distance(ref_words: Sequence[str], hyp_words: Sequence[str]) -> int:
    """Exact token-level Levenshtein distance for WER."""
    try:
        return int(levenshtein_distance(ref_words, hyp_words))
    except TypeError:
        n, m = len(ref_words), len(hyp_words)
        if n == 0:
            return m
        if m == 0:
            return n
        prev = list(range(m + 1))
        for i in range(1, n + 1):
            curr = [i] + [0] * m
            rw = ref_words[i - 1]
            for j in range(1, m + 1):
                cost = 0 if rw == hyp_words[j - 1] else 1
                curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            prev = curr
        return prev[m]


def edit_operations_traceback(ref: str, hyp: str) -> Counter:
    """Exact Myers bit-vector Levenshtein traceback returning Counter[(ref_char, hyp_char)] edits."""
    try:
        from rapidfuzz.distance.Levenshtein import editops
    except ImportError:
        pass
    else:
        counts = Counter()
        for op in editops(ref, hyp):
            rc = ref[op.src_pos] if op.tag != "insert" else ""
            hc = hyp[op.dest_pos] if op.tag != "delete" else ""
            counts[(rc, hc)] += 1
        return counts
    masks: Dict[str, int] = {}
    for i, ch in enumerate(ref):
        masks[ch] = masks.get(ch, 0) | (1 << i)
    pos, neg = ~0, 0
    columns: List[Tuple[int, int]] = [(pos, neg)]
    for ch in hyp:
        eq = masks.get(ch, 0)
        xv = eq | neg
        xh = (((eq & pos) + pos) ^ pos) | eq
        ph = ((neg | ~(xh | pos)) << 1) | 1
        mh = (pos & xh) << 1
        pos, neg = mh | ~(xv | ph), ph & xv
        columns.append((pos, neg))

    def cell(i: int, j: int) -> int:
        p, n = columns[j]
        prefix = (1 << i) - 1
        return j + (p & prefix).bit_count() - (n & prefix).bit_count()

    i, j = len(ref), len(hyp)
    ops: Counter = Counter()
    while i or j:
        if i and j and ref[i - 1] == hyp[j - 1]:
            i -= 1
            j -= 1
            continue
        target_score = cell(i, j) - 1
        if i and j and cell(i - 1, j - 1) == target_score:
            ops[(ref[i - 1], hyp[j - 1])] += 1
            i -= 1
            j -= 1
        elif i and cell(i - 1, j) == target_score:
            ops[(ref[i - 1], "")] += 1
            i -= 1
        else:
            ops[("", hyp[j - 1])] += 1
            j -= 1
    return ops


def compute_corpus_metrics(
    references: Sequence[str],
    predictions: Sequence[str],
    *,
    with_edit_rates: bool = True,
) -> Dict[str, Any]:
    """Compute exact corpus-level CER, WER, Exact Match, and Ins/Del/Sub rates."""
    if len(references) != len(predictions):
        raise ValueError(f"Mismatched counts: {len(references)} refs vs {len(predictions)} preds")
    total_chars = 0
    total_char_edits = 0
    total_words = 0
    total_word_edits = 0
    exact_matches = 0
    ins = dels = subs = 0

    for ref, pred in zip(references, predictions):
        ref_s = evaluation_text(ref)
        pred_s = evaluation_text(pred)
        total_chars += len(ref_s)
        d_c = int(levenshtein_distance(ref_s, pred_s))
        total_char_edits += d_c

        rw = ref_s.split()
        pw = pred_s.split()
        total_words += len(rw)
        total_word_edits += word_edit_distance(rw, pw)
        if ref_s == pred_s:
            exact_matches += 1

        if with_edit_rates and d_c > 0:
            ops = edit_operations_traceback(ref_s, pred_s)
            for (rc, hc), cnt in ops.items():
                if not rc:
                    ins += cnt
                elif not hc:
                    dels += cnt
                else:
                    subs += cnt

    n = max(len(references), 1)
    denom_c = max(total_chars, 1)
    denom_w = max(total_words, 1)
    result: Dict[str, Any] = {
        "rows": len(references),
        "char_edits": total_char_edits,
        "ref_chars": total_chars,
        "word_edits": total_word_edits,
        "ref_words": total_words,
        "exact_matches": exact_matches,
        "CER": total_char_edits / denom_c,
        "WER": total_word_edits / denom_w,
        "exact_match": exact_matches / n,
    }
    if with_edit_rates:
        result.update(
            {
                "insertions": ins,
                "deletions": dels,
                "substitutions": subs,
                "insertion_rate": ins / denom_c,
                "deletion_rate": dels / denom_c,
                "substitution_rate": subs / denom_c,
            }
        )
    return result


def paired_bootstrap_cer_ci(
    references: Sequence[str],
    preds_model: Sequence[str],
    preds_baseline: Sequence[str],
    *,
    draws: int = 2000,
    seed: int = 42,
) -> Dict[str, float]:
    """Paired document/sentence bootstrap 95% CI for CER(model) - CER(baseline)."""
    if not (len(references) == len(preds_model) == len(preds_baseline)):
        raise ValueError("Paired bootstrap requires identical document counts")
    if not references or draws < 1:
        raise ValueError("Paired bootstrap requires observations and positive draw count")
    deltas = [
        (
            len(r),
            int(levenshtein_distance(r, pm)) - int(levenshtein_distance(r, pb)),
        )
        for r, pm, pb in zip(references, preds_model, preds_baseline)
    ]
    rng = random.Random(seed)
    n = len(deltas)
    samples: List[float] = []
    for _ in range(draws):
        chosen = rng.choices(deltas, k=n)
        tot_len = sum(l for l, _ in chosen)
        tot_diff = sum(d for _, d in chosen)
        samples.append(tot_diff / max(tot_len, 1))
    samples.sort()
    return {
        "mean_diff": sum(samples) / len(samples),
        "ci_low": samples[int(0.025 * draws)],
        "ci_high": samples[int(0.975 * draws)],
    }
