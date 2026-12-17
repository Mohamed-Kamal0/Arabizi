"""Detailed error analysis across linguistic, orthographic, frequency, and length slices."""
from __future__ import annotations

import csv
from tqdm.auto import tqdm
import re
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from ..data.normalization import EN_RX, source_mode
from ..data.phonetic import (
    align_words,
    phonetic_word_cost,
    source_skeleton,
    target_skeleton,
    tokenize_for_alignment,
)
from .metrics import evaluation_text, edit_operations_traceback, levenshtein_distance, word_edit_distance

ARABIZI_DIGIT_RX = re.compile(r"[2356789]")
DIGRAPH_RX = re.compile(r"(?i)sh|kh|gh|th|ch|[3769]'")
AMBIGUOUS_RX = re.compile(r"(?i)2|g|e|a|h|t|d|s|z")


def _anchor_word_map(xs: Sequence[str], ys: Sequence[str]) -> Dict[int, str]:
    """Align source words to Arabic words using consonant-skeleton anchors for token-level error slices."""
    a = [source_skeleton(x) or x for x in xs]
    b = [target_skeleton(y) or y for y in ys]
    mapping: Dict[int, str] = {}
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                mapping[i1 + k] = ys[j1 + k]
        elif (i2 - i1) <= 14 and (j2 - j1) <= 14 and i1 < i2 and j1 < j2:
            for pi, pj, di, dj, _ in align_words(xs[i1:i2], ys[j1:j2]):
                if di == 1 and dj >= 1:
                    mapping[i1 + pi] = " ".join(ys[j1 + pj : j1 + pj + dj])
    return mapping


def run_error_analysis(
    records: Sequence[Dict[str, Any]],
    train_word_freq: Optional[Dict[str, int]] = None,
) -> Dict[str, Any]:
    """Produce full diagnostic breakdown for validation/test predictions in a single pass."""
    freqs = train_word_freq or {}

    total_chars = 0
    total_char_edits = 0
    total_words = 0
    total_word_edits = 0
    exact_matches = 0
    ins = dels = subs = 0

    confusions: Counter = Counter()
    edit_categories: Counter = Counter()
    # Per-slice accumulators: [rows, char_edits, ref_chars, word_edits, ref_words, exact_matches]
    slice_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    word_slice_stats: Dict[str, Counter] = defaultdict(Counter)
    word_coverage = Counter()

    scored_rows = []
    for r in tqdm(records, desc="Detailed error analysis", mininterval=5):
        src = r["source"]
        ref = evaluation_text(r["reference"])
        pred = evaluation_text(r["prediction"])
        ref_len = len(ref)
        edits_n = int(levenshtein_distance(ref, pred))
        rw_list = ref.split()
        pw_list = pred.split()
        ref_w = len(rw_list)
        w_edits = word_edit_distance(rw_list, pw_list)
        exact = int(ref == pred)

        total_chars += ref_len
        total_char_edits += edits_n
        total_words += ref_w
        total_word_edits += w_edits
        exact_matches += exact

        ops = edit_operations_traceback(ref, pred) if edits_n > 0 else Counter()
        confusions.update(ops)

        for (rc, hc), cnt in ops.items():
            if not rc:
                ins += cnt
            elif not hc:
                dels += cnt
            else:
                subs += cnt
            pair = rc + hc
            if any(c in "ءأؤإئآ" for c in pair):
                edit_categories["hamza_edits"] += cnt
            if any(c in "اويى" for c in pair):
                edit_categories["vowel_letter_edits"] += cnt
            if any(c.isspace() for c in pair):
                edit_categories["whitespace_edits"] += cnt
            if any(c in "0123456789٠١٢٣٤٥٦٧٨٩" for c in pair):
                edit_categories["digit_script_edits"] += cnt
            if any(c in ".,،:;؛?!؟-()\"'" for c in pair):
                edit_categories["punctuation_edits"] += cnt
            if any(c in "هة" for c in pair):
                edit_categories["heh_teh_marbuta_edits"] += cnt

        mode = r.get("mode") or source_mode(src)
        row_buckets = [f"mode_{mode}"]
        if len(src) < 40:
            row_buckets.append("length_short")
        elif len(src) <= 160:
            row_buckets.append("length_medium")
        else:
            row_buckets.append("length_long")

        if ARABIZI_DIGIT_RX.search(src):
            row_buckets.append("contains_franco_digits")
        if DIGRAPH_RX.search(src):
            row_buckets.append("contains_digraphs")

        # Word-level aligned slices (unseen, rare, frequent, English loanwords, Franco digits, ambiguous)
        xs, ref_spans = tokenize_for_alignment(src, ref)
        _, pred_spans = tokenize_for_alignment(src, pred)
        ref_map = _anchor_word_map(xs, [m.group() for m in ref_spans])
        pred_map = _anchor_word_map(xs, [m.group() for m in pred_spans])
        word_coverage["total_source_words"] += len(xs)

        phon_scores = []
        for idx, xw in enumerate(xs):
            rw = ref_map.get(idx)
            if rw:
                phon_scores.append(max(0.0, 1.0 - phonetic_word_cost(xw, rw.replace(" ", ""))))
            if not rw or idx not in pred_map:
                continue
            pw = pred_map[idx]
            word_coverage["aligned_scored_words"] += 1
            wd = int(levenshtein_distance(rw, pw))
            f = freqs.get(xw, 0)
            tags = ["unseen_words" if f == 0 else ("rare_words_1_3" if f <= 3 else "frequent_words")] if train_word_freq is not None else []
            if EN_RX.fullmatch(xw):
                tags.append("english_loanwords")
            if ARABIZI_DIGIT_RX.search(xw):
                tags.append("franco_digit_words")
            if DIGRAPH_RX.search(xw):
                tags.append("digraph_words")
            if AMBIGUOUS_RX.search(xw):
                tags.append("ambiguous_phonetic_words")
            for tag in tags:
                word_slice_stats[tag]["tokens"] += 1
                word_slice_stats[tag]["edits"] += wd
                word_slice_stats[tag]["chars"] += len(rw)
                word_slice_stats[tag]["exact"] += int(rw == pw)

        # Reference phonetic cleanliness tier (read-only diagnostic; NEVER excludes any eval row!)
        mean_phon = sum(phon_scores) / max(len(phon_scores), 1) if phon_scores else 0.0
        if mean_phon >= 0.85:
            row_buckets.append("ref_quality_gold")
        elif mean_phon >= 0.70:
            row_buckets.append("ref_quality_silver")
        else:
            row_buckets.append("ref_quality_noisy_or_hard")

        for bname in row_buckets:
            acc = slice_counts[bname]
            acc[0] += 1
            acc[1] += edits_n
            acc[2] += ref_len
            acc[3] += w_edits
            acc[4] += ref_w
            acc[5] += exact

        scored_rows.append(
            {
                "ID": r.get("ID", ""),
                "mode": mode,
                "edits": edits_n,
                "ref_chars": ref_len,
                "row_cer": round(edits_n / max(ref_len, 1), 4),
                "source": src[:300],
                "reference": ref[:300],
                "prediction": pred[:300],
            }
        )

    n = max(len(records), 1)
    denom_c = max(total_chars, 1)
    denom_w = max(total_words, 1)
    overall: Dict[str, Any] = {
        "rows": len(records),
        "char_edits": total_char_edits,
        "ref_chars": total_chars,
        "word_edits": total_word_edits,
        "ref_words": total_words,
        "exact_matches": exact_matches,
        "CER": total_char_edits / denom_c,
        "WER": total_word_edits / denom_w,
        "exact_match": exact_matches / n,
        "insertions": ins,
        "deletions": dels,
        "substitutions": subs,
        "insertion_rate": ins / denom_c,
        "deletion_rate": dels / denom_c,
        "substitution_rate": subs / denom_c,
    }
    slices_out = {
        k: {
            "rows": c[0],
            "char_edits": c[1],
            "ref_chars": c[2],
            "word_edits": c[3],
            "ref_words": c[4],
            "exact_matches": c[5],
            "CER": c[1] / max(c[2], 1),
            "WER": c[3] / max(c[4], 1),
            "exact_match": c[5] / max(c[0], 1),
        }
        for k, c in sorted(slice_counts.items())
        if c[0] > 0
    }
    word_slices_out = {
        k: {
            "tokens": c["tokens"],
            "edits": c["edits"],
            "chars": c["chars"],
            "CER": c["edits"] / max(c["chars"], 1),
            "exact_word_accuracy": c["exact"] / max(c["tokens"], 1),
        }
        for k, c in sorted(word_slice_stats.items())
        if c["tokens"] > 0
    }

    worst = sorted(scored_rows, key=lambda x: x["edits"], reverse=True)[:15]
    return {
        "overall": overall,
        "edit_categories": dict(edit_categories),
        "slices": slices_out,
        "word_slices": word_slices_out,
        "word_alignment_coverage": dict(word_coverage),
        "top_confusions": [
            {"reference": rc, "predicted": hc, "count": cnt}
            for (rc, hc), cnt in confusions.most_common(40)
        ],
        "worst_examples": worst,
    }


def export_confusion_csv(path: Path | str, confusions: Sequence[Dict[str, Any]]) -> None:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["reference_char", "predicted_char", "count"])
        for row in confusions:
            writer.writerow([repr(row["reference"]), repr(row["predicted"]), row["count"]])


def export_predictions_csv(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["ID", "mode", "source", "reference", "prediction"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in records:
            writer.writerow(r)
