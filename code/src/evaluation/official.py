"""Official scoring rule and diagnostic breakdowns for document-level evaluation.

Official rule (confirmed by the TA): leading/trailing whitespace of every reference and
prediction is removed with ``str.strip()``; nothing else is normalised. CER/WER are
corpus-level (total edits / total reference characters or words). The mean per-document CER
and phonetic compliance checks (Latin leakage, semantic translation violations) are reported
as diagnostics.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from typing import Any, Dict, List, Sequence

from rapidfuzz.distance import Levenshtein

from ..data.phonetic import align_words_fast, tokenize_for_alignment
from ..data.semantic import detect_semantic_translation

ARABIC_LETTER_RX = re.compile(r"[ء-غف-ي]")
LATIN_RX = re.compile(r"[A-Za-z]")


def official_metrics(references: Sequence[str], predictions: Sequence[str]) -> Dict[str, float]:
    if len(references) != len(predictions):
        raise ValueError(f"{len(references)} references vs {len(predictions)} predictions")
    edits = chars = wedits = words = exact = 0
    per_doc: List[float] = []
    for ref, pred in zip(references, predictions):
        r, p = (ref or "").strip(), (pred or "").strip()
        e = Levenshtein.distance(r, p)
        edits += e
        chars += len(r)
        rw, pw = r.split(), p.split()
        wedits += Levenshtein.distance(rw, pw)
        words += len(rw)
        exact += r == p
        per_doc.append(e / max(1, len(r)))
    n = max(1, len(references))
    return {
        "documents": len(references),
        "CER": edits / max(1, chars),
        "WER": wedits / max(1, words),
        "exact_match": exact / n,
        "mean_document_CER": sum(per_doc) / n,
        "char_edits": edits,
        "ref_chars": chars,
        "word_edits": wedits,
        "ref_words": words,
    }


def phonetic_audit(sources: Sequence[str], predictions: Sequence[str], max_samples: int = 10) -> Dict[str, Any]:
    """Audit predictions for strict phonetic compliance (zero Latin output, zero semantic translation)."""
    latin_docs = 0
    latin_chars = 0
    sem_docs = 0
    sem_tokens = 0
    samples: List[Dict[str, str]] = []
    for src, pred in zip(sources, predictions):
        p = (pred or "").strip()
        lat = LATIN_RX.findall(p)
        if lat:
            latin_docs += 1
            latin_chars += len(lat)
        doc_has_sem = False
        sl = [ln.strip() for ln in (src or "").splitlines() if ln.strip()]
        pl = [ln.strip() for ln in p.splitlines() if ln.strip()]
        pairs = zip(sl, pl) if len(sl) == len(pl) else [(src or "", p)]
        for s_ln, p_ln in pairs:
            if len(s_ln) > 1500 or len(p_ln) > 1500:
                continue
            xs, spans = tokenize_for_alignment(s_ln, p_ln)
            ys = [m.group() for m in spans]
            if not xs or not ys or max(len(xs), len(ys)) > 200:
                continue
            al = align_words_fast(xs, ys)
            sem = detect_semantic_translation(xs, ys, al)
            if sem["violations"]:
                doc_has_sem = True
                sem_tokens += len(sem["violations"])
                for sw, tw, _ in sem["violations"]:
                    if len(samples) < max_samples:
                        samples.append({"source_word": str(sw), "predicted_word": str(tw)})
        if doc_has_sem:
            sem_docs += 1
    return {
        "latin_leakage_docs": latin_docs,
        "latin_leakage_chars": latin_chars,
        "semantic_violation_docs": sem_docs,
        "semantic_violation_tokens": sem_tokens,
        "sample_semantic_violations": samples,
    }


def _lines(text: str) -> List[str]:
    return [line.strip() for line in (text or "").split("\n") if line.strip()]


def category_breakdown(sources: Sequence[str], references: Sequence[str], predictions: Sequence[str]) -> Dict[str, Dict[str, float]]:
    """Attribute edits to line categories. Documents whose source/reference/prediction line counts
    differ are reported as 'misaligned' (mostly content missing on one side of the corpus pair)."""
    tot: Counter = Counter()
    for src, ref, pred in zip(sources, references, predictions):
        r, p = (ref or "").strip(), (pred or "").strip()
        tot["all_chars"] += len(r)
        sl, rl, pl = _lines(src), _lines(r), _lines(p)
        if len(sl) == len(rl) == len(pl):
            for s, rr, pp in zip(sl, rl, pl):
                letters = sum(c.isalpha() for c in s) or 1
                if len(ARABIC_LETTER_RX.findall(s)) / letters >= 0.5:
                    k = "arabic_script_source"
                elif LATIN_RX.search(rr):
                    k = "latin_in_reference"
                else:
                    k = "franco"
                tot[k + "_edits"] += Levenshtein.distance(rr, pp)
                tot[k + "_chars"] += len(rr)
        else:
            tot["misaligned_edits"] += Levenshtein.distance(r, p)
            tot["misaligned_chars"] += len(r)
    out: Dict[str, Dict[str, float]] = {}
    for k in ("franco", "latin_in_reference", "arabic_script_source", "misaligned"):
        c = tot[k + "_chars"]
        if c:
            out[k] = {"char_share": c / max(1, tot["all_chars"]), "CER": tot[k + "_edits"] / c,
                      "CER_contribution": tot[k + "_edits"] / max(1, tot["all_chars"])}
    return out


def paired_bootstrap(references: Sequence[str], preds_a: Sequence[str], preds_b: Sequence[str],
                     draws: int = 2000, seed: int = 13) -> Dict[str, float]:
    """95% CI of CER(a) - CER(b) by resampling documents (negative favours a)."""
    rows = []
    for r, a, b in zip(references, preds_a, preds_b):
        r = (r or "").strip()
        rows.append((len(r), Levenshtein.distance(r, (a or "").strip()) - Levenshtein.distance(r, (b or "").strip())))
    rng = random.Random(seed)
    samples = []
    for _ in range(draws):
        pick = rng.choices(rows, k=len(rows))
        samples.append(sum(d for _, d in pick) / max(1, sum(l for l, _ in pick)))
    samples.sort()
    point = sum(d for _, d in rows) / max(1, sum(l for l, _ in rows))
    return {"delta_CER": point, "ci95_low": samples[int(0.025 * draws)], "ci95_high": samples[int(0.975 * draws) - 1],
            "a_better_docs": sum(d < 0 for _, d in rows), "b_better_docs": sum(d > 0 for _, d in rows)}
