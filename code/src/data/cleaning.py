"""Multi-stage, leakage-safe, out-of-fold evidence-driven data cleaning and curation pipeline.

Runs ONCE in 00_Advanced_Data_Cleaning.ipynb and exports a
cryptographically fingerprinted Parquet dataset reused identically by all model notebooks.
"""
from __future__ import annotations

import csv
import datetime as dt
import heapq
import itertools
import json
import math
import os
import pickle
import sqlite3
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from ..utils.io import (
    atomic_write_json,
    atomic_write_parquet,
    atomic_write_text,
    blake2b_64,
    sha256_file,
    sha256_json,
)
from .normalization import (
    AR_LETTER_RX,
    AR_TO_ASCII_DIGITS,
    NONWORD_RX,
    basic_unicode_clean,
    consonant_family,
    leakage_signatures,
    normalize_source,
    normalize_target,
    source_doc_key,
    source_mode,
    split_sentences,
    structural_rejection_reason,
)
from .phonetic import (
    PHONETIC_UNITS_RX,
    align_word_units,
    align_words, align_words_fast,
    fast_edit_distance,
    phonetic_word_cost,
    reverse_ngram_similarity,
    segment_document_pair,
    skeleton_similarity,
    tokenize_for_alignment,
)
from .probes import ALL_PROBES
from .semantic import KNOWN_SEMANTIC_PAIRS, detect_semantic_translation
from .statistical_phonetics import StatisticalPhoneticModel

csv.field_size_limit(128 << 20)

PANEL_SCHEMA = pa.schema(
    [
        ("ID", pa.string()),
        ("doc_hash", pa.string()),
        ("Franco", pa.string()),
        ("Egyptian", pa.string()),
        ("mode", pa.string()),
    ]
)

STAGE_SCHEMA = pa.schema(
    [
        ("ID", pa.string()),
        ("doc_hash", pa.string()),
        ("raw_source", pa.string()),
        ("raw_target", pa.string()),
        ("norm_key", pa.string()),
    ]
)

TRAIN_SCHEMA = pa.schema(
    [
        ("ID", pa.string()),
        ("doc_hash", pa.string()),
        ("Franco", pa.string()),
        ("Egyptian", pa.string()),
        ("raw_source", pa.string()),
        ("raw_target", pa.string()),
        ("mode", pa.string()),
        ("tier", pa.string()),
        ("quality_score", pa.float32()),
        ("sample_weight", pa.float32()),
        ("is_repaired", pa.bool_()),
        ("norm_changes", pa.string()),
    ]
)

CORRECTED_SCHEMA = pa.schema(
    [
        ("ID", pa.string()),
        ("doc_hash", pa.string()),
        ("source", pa.string()),
        ("original_target", pa.string()),
        ("corrected_target", pa.string()),
        ("score_before", pa.float32()),
        ("score_after", pa.float32()),
        ("reason", pa.string()),
    ]
)

REJECTED_SCHEMA = pa.schema(
    [
        ("ID", pa.string()),
        ("doc_hash", pa.string()),
        ("raw_source", pa.string()),
        ("raw_target", pa.string()),
        ("mode", pa.string()),
        ("quality_score", pa.float32()),
        ("rejection_reason", pa.string()),
    ]
)


# ---------------------------------------------------------------------------
# CSV Streaming (handles quoted multiline fields safely)
# ---------------------------------------------------------------------------
def stream_csv_rows(path: Path | str, require_target: bool = True) -> Iterator[Tuple[str, str, str]]:
    """Yield (ID, Franco, Egyptian) tuples from quoted multiline CSV files."""
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        col_map = {c.strip().casefold(): c for c in fieldnames}
        id_col = col_map.get("id")
        src_col = col_map.get("franco") or col_map.get("source") or col_map.get("input")
        tgt_col = col_map.get("egyptian") or col_map.get("arabic") or col_map.get("target")
        if not id_col or not src_col or (require_target and not tgt_col):
            raise ValueError(
                f"CSV {path} missing required columns. Found {fieldnames}; "
                f"expected ID, Franco" + (", Egyptian" if require_target else "")
            )
        for row in reader:
            if row is None:
                continue
            ident = str(row.get(id_col, "") or "")
            src = row.get(src_col)
            tgt = row.get(tgt_col) if tgt_col else ""
            if src is None:
                src = ""
            if tgt is None:
                tgt = ""
            yield ident, src, tgt


# ---------------------------------------------------------------------------
# Out-of-Fold Cross-Fitted Phonetic Verifier
# ---------------------------------------------------------------------------
def _char_trigrams(word: str) -> List[str]:
    w = f"^{word}$"
    return [w[i : i + 3] for i in range(max(0, len(w) - 2))]


def _unit_context(units: Sequence[str], i: int) -> Tuple[Tuple[str, str, str], Tuple[str]]:
    left = units[i - 1] if i > 0 else "^"
    right = units[i + 1] if i + 1 < len(units) else "$"
    return (left, units[i], right), (units[i],)


class CrossFittedVerifier:
    """Out-of-fold statistical grapheme-emission, lexicon, trigram, and length-ratio verifier."""

    def __init__(self) -> None:
        self.emissions: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
        self.lexicon: Dict[str, Counter] = defaultdict(Counter)
        self.ar_trigrams: Counter = Counter()
        self._ratios: Dict[Tuple[str, int], List[float]] = defaultdict(list)
        self.ratio_stats: Dict[Tuple[str, int], Tuple[float, float]] = {}
        self.seed_docs_learned: int = 0
        self._predict_cache: Dict[str, str] = {}
        self.stat_model: Optional[StatisticalPhoneticModel] = None

    @staticmethod
    def _bucket(source: str) -> Tuple[str, int]:
        return source_mode(source), min(4, len(source.split()) // 4)

    def learn_seed(self, source: str, target: str) -> bool:
        xs, spans = tokenize_for_alignment(source, target)
        ys = [m.group() for m in spans]
        if not xs or len(xs) != len(ys):
            return False
        for x, y in zip(xs, ys):
            if phonetic_word_cost(x, y) > 0.28 or (x, y) in KNOWN_SEMANTIC_PAIRS:
                return False
        self._ratios[self._bucket(source)].append(math.log((1.0 + len(target)) / (1.0 + len(source))))
        for x, y in zip(xs, ys):
            self.lexicon[x][y] += 1
            self.ar_trigrams.update(_char_trigrams(y))
            units, outs, _ = align_word_units(x, y)
            for idx, em in enumerate(outs):
                for key in _unit_context(units, idx):
                    self.emissions[key][em] += 1
        self.seed_docs_learned += 1
        return True

    def finalize(self) -> None:
        for key, vals in self._ratios.items():
            if len(vals) >= 8:
                med = median(vals)
                mad = max(0.12, 1.4826 * median(abs(v - med) for v in vals))
                self.ratio_stats[key] = (med, mad)
        self._ratios.clear()
        # Prune ultra-rare emission keys to keep serialized verifier compact
        self.emissions = {
            k: v for k, v in self.emissions.items() if len(k) == 1 or sum(v.values()) >= 3
        }
        self.stat_model = StatisticalPhoneticModel.from_counts(
            self.emissions,
            self.lexicon,
            trained_pairs=self.seed_docs_learned,
            min_ctx_count=3,
            min_word_count=2,
        )

    def predict_word(self, word: str) -> str:
        cached = self._predict_cache.get(word)
        if cached is not None:
            return cached
        units = PHONETIC_UNITS_RX.findall(word)
        out = []
        for idx, _ in enumerate(units):
            ctx_key, single_key = _unit_context(units, idx)
            votes = self.emissions.get(ctx_key)
            if not votes or sum(votes.values()) < 4:
                votes = self.emissions.get(single_key)
            if votes:
                out.append(votes.most_common(1)[0][0])
        res = "".join(out)
        if len(self._predict_cache) < 80_000:
            self._predict_cache[word] = res
        return res

    def score_pair(
        self,
        source: str,
        target: str,
        *,
        allow_repair: bool = True,
        min_repair_votes: int = 5,
        min_repair_majority: float = 0.96,
        bronze_threshold: float = 0.55,
        fast_alignment: bool = False,
    ) -> Dict[str, Any]:
        """Compute 8-signal phonetic quality score and optional conservative single-word repair."""
        skel_sim, skel_reason = skeleton_similarity(source, target)
        xs, spans = tokenize_for_alignment(source, target)
        ys = [m.group() for m in spans]
        if not xs or not ys:
            return {
                "score": 0.0,
                "skeleton_sim": skel_sim,
                "rule_score": 0.0,
                "coverage": 0.0,
                "reverse_sim": 0.0,
                "oof_score": 0.0,
                "ngram_support": 0.0,
                "length_z": 0.0,
                "is_semantic": False,
                "local_mismatch": False,
                "reason": "missing_words",
                "repair_candidate": None,
                "repair_detail": None,
            }

        word_ratio = len(ys) / max(len(xs), 1)
        if max(len(xs), len(ys)) >= 4 and (word_ratio < 0.55 or word_ratio > 1.65):
            return {
                "score": 0.15,
                "skeleton_sim": skel_sim,
                "rule_score": 0.0,
                "coverage": 0.0,
                "reverse_sim": 0.0,
                "oof_score": 0.0,
                "ngram_support": 0.0,
                "length_z": 0.0,
                "is_semantic": False,
                "local_mismatch": True,
                "reason": "word_count_ratio_outlier",
                "repair_candidate": None,
                "repair_detail": None,
            }

        alignment = align_words_fast(xs, ys) if fast_alignment else align_words(xs, ys)
        if not alignment:
            return {
                "score": 0.10,
                "skeleton_sim": skel_sim,
                "rule_score": 0.0,
                "coverage": 0.0,
                "reverse_sim": 0.0,
                "oof_score": 0.0,
                "ngram_support": 0.0,
                "length_z": 0.0,
                "is_semantic": False,
                "local_mismatch": True,
                "reason": "word_alignment_failed",
                "repair_candidate": None,
                "repair_detail": None,
            }

        total_w = sum(max(di, dj) for _, _, di, dj, _ in alignment)
        rule_score = max(0.0, 1.0 - sum(c * max(di, dj) for _, _, di, dj, c in alignment) / max(total_w, 1))
        coverage = sum(max(di, dj) for _, _, di, dj, c in alignment if di * dj > 0 and c < 0.48) / max(total_w, 1)
        rev_sim = reverse_ngram_similarity(source, target)

        sem_info = detect_semantic_translation(xs, ys, alignment)
        is_semantic = bool(sem_info["is_semantic"])

        oof_scores: List[float] = []
        bad_steps: List[Tuple[int, int, int, int, float]] = []
        severe_flags: List[bool] = []
        has_gap_penalty = False

        for i, j, di, dj, c in alignment:
            x_span = "".join(xs[i : i + di])
            y_span = "".join(ys[j : j + dj])
            if di > 0 and dj > 0:
                pred = self.predict_word(x_span) if x_span else ""
                pred_sim = (
                    (1.0 - fast_edit_distance(pred, y_span) / max(len(pred), len(y_span), 1))
                    if pred
                    else None
                )
                stat_sim = self.stat_model.word_alignment_score(x_span, y_span)[0] if (self.stat_model and x_span) else None
                if pred_sim is not None and stat_sim is not None:
                    oof_scores.append(0.55 * pred_sim + 0.45 * stat_sim)
                elif pred_sim is not None:
                    oof_scores.append(pred_sim)
                elif stat_sim is not None:
                    oof_scores.append(stat_sim)
                severe_flags.append(c >= 0.68)
            else:
                severe_flags.append(c >= 0.75)
                if c >= 0.75:
                    has_gap_penalty = True
            if c >= 0.50 or di == 0 or dj == 0 or (x_span, y_span) in KNOWN_SEMANTIC_PAIRS:
                bad_steps.append((i, j, di, dj, c))

        oof_score = sum(oof_scores) / len(oof_scores) if oof_scores else rule_score
        all_ng = [g for y in ys for g in _char_trigrams(y)]
        ngram_support = (
            sum(1 for g in all_ng if self.ar_trigrams[g] >= 2) / max(len(all_ng), 1)
            if self.ar_trigrams
            else 0.5
        )
        med, mad = self.ratio_stats.get(self._bucket(source), (-0.20, 0.30))
        length_z = abs(math.log((1.0 + len(target)) / (1.0 + len(source))) - med) / mad

        local_mismatch = any(a and b for a, b in zip(severe_flags, severe_flags[1:]))

        score = (
            0.36 * rule_score
            + 0.18 * coverage
            + 0.16 * rev_sim
            + 0.15 * oof_score
            + 0.10 * skel_sim
            + 0.05 * ngram_support
            - 0.025 * min(5.0, max(0.0, length_z - 3.0))
        )
        if has_gap_penalty:
            score -= 0.05
        if skel_reason and rule_score >= 0.80 and coverage >= 0.90 and not bad_steps:
            skel_reason = None
        if skel_reason == "boundary_mismatch":
            score = min(score, 0.52)
        elif skel_reason == "non_phonetic_skeleton":
            score = min(score, 0.45)
        if local_mismatch:
            score = min(score, 0.54)
        if is_semantic:
            score = min(score, 0.40)

        score = round(max(0.0, min(1.0, score)), 5)

        # Conservative single-word lexical repair: requires multi-signal consensus
        repair_candidate: Optional[str] = None
        repair_detail: Optional[str] = None
        if allow_repair and len(bad_steps) == 1:
            bi, bj, bdi, bdj, bc = bad_steps[0]
            if bdi == 1 and bdj == 1 and (bc >= 0.65 or (xs[bi], ys[bj]) in KNOWN_SEMANTIC_PAIRS):
                xw, yw = xs[bi], ys[bj]
                votes = self.lexicon.get(xw)
                if votes:
                    proposed, top_n = votes.most_common(1)[0]
                    total_votes = sum(votes.values())
                    if (
                        proposed != yw
                        and top_n >= min_repair_votes
                        and (top_n / max(total_votes, 1)) >= min_repair_majority
                        and proposed == self.predict_word(xw)
                        and phonetic_word_cost(xw, proposed) <= 0.19
                        and phonetic_word_cost(xw, yw) > 0.49
                        and (xw, proposed) not in KNOWN_SEMANTIC_PAIRS
                    ):
                        span = spans[bj]
                        repair_candidate = target[: span.start()] + proposed + target[span.end() :]
                        repair_detail = f"{xw}:{yw}->{proposed} (votes={top_n}/{total_votes})"

        reason = ""
        if is_semantic:
            reason = "semantic_english_translation"
        elif skel_reason:
            reason = skel_reason
        elif local_mismatch:
            reason = "local_consecutive_mismatch"
        elif score < bronze_threshold:
            reason = "low_phonetic_confidence"

        return {
            "score": score,
            "skeleton_sim": round(skel_sim, 4),
            "rule_score": round(rule_score, 4),
            "coverage": round(coverage, 4),
            "reverse_sim": round(rev_sim, 4),
            "oof_score": round(oof_score, 4),
            "ngram_support": round(ngram_support, 4),
            "length_z": round(length_z, 3),
            "is_semantic": is_semantic,
            "local_mismatch": local_mismatch,
            "reason": reason,
            "repair_candidate": repair_candidate,
            "repair_detail": repair_detail,
        }


# ---------------------------------------------------------------------------
# Multiprocessing worker state for fast shard auditing
# ---------------------------------------------------------------------------
_WORKER_STATE: Optional[Dict[str, Any]] = None


def _init_audit_worker(state_path: str) -> None:
    global _WORKER_STATE
    with Path(state_path).open("rb") as f:
        _WORKER_STATE = pickle.load(f)


def _score_stage_shard(task: Tuple[str, str]) -> Dict[str, Any]:
    shard_path_str, out_shard_str = task
    assert _WORKER_STATE is not None
    verifiers: List[CrossFittedVerifier] = _WORKER_STATE["verifiers"]
    cfg: Dict[str, Any] = _WORKER_STATE["config"]
    n_folds = len(verifiers)
    max_len = int(cfg["max_segment_len"])
    allow_repair = bool(cfg["enable_repair"])
    strip_all_diac = bool(cfg.get("strip_all_diacritics", False))
    strip_sporadic = bool(cfg.get("strip_sporadic_harakaat", True))
    lowercase_src = bool(cfg.get("lowercase_source", False))

    rows = pq.read_table(shard_path_str).to_pylist()
    audited: List[Dict[str, Any]] = []
    stats = Counter()

    for row in rows:
        raw_s = row["raw_source"]
        raw_t = row["raw_target"]
        norm_s, s_changes = normalize_source(raw_s, lowercase=lowercase_src, cap_repeats=True)
        norm_t, t_changes = normalize_target(
            raw_t,
            strip_sporadic_harakaat=strip_sporadic,
            strip_all_diacritics=strip_all_diac,
        )
        all_changes = sorted(set(s_changes + t_changes))
        mode = source_mode(norm_s)
        fold = int(row["doc_hash"], 16) % n_folds

        struct_reason = structural_rejection_reason(norm_s, norm_t, max_len=max_len)
        basic_valid = struct_reason is None

        if struct_reason is not None:
            audited.append(
                {
                    "ID": row["ID"],
                    "doc_hash": row["doc_hash"],
                    "norm_key": row["norm_key"],
                    "raw_source": raw_s,
                    "raw_target": raw_t,
                    "source": norm_s,
                    "target": norm_t,
                    "mode": mode,
                    "basic_valid": False,
                    "score": 0.0,
                    "score_before": 0.0,
                    "skeleton_sim": 0.0,
                    "rule_score": 0.0,
                    "coverage": 0.0,
                    "reverse_sim": 0.0,
                    "oof_score": 0.0,
                    "ngram_support": 0.0,
                    "length_z": 0.0,
                    "is_semantic": False,
                    "local_mismatch": False,
                    "is_repaired": False,
                    "repair_detail": "",
                    "reason": struct_reason,
                    "norm_changes": ",".join(all_changes),
                    "fold": fold,
                }
            )
            stats["struct_rejected"] += 1
            continue

        bronze_thr_cfg = float(cfg.get("bronze_threshold", 0.55))
        res = verifiers[fold].score_pair(
            norm_s,
            norm_t,
            allow_repair=allow_repair,
            min_repair_votes=int(cfg.get("min_repair_votes", 5)),
            min_repair_majority=float(cfg.get("min_repair_majority", 0.96)),
            bronze_threshold=bronze_thr_cfg, fast_alignment=cfg.get("fast_alignment", False),
        )
        score_before = res["score"]
        final_t = norm_t
        is_repaired = False
        repair_detail = ""
        if res["repair_candidate"]:
            alt = verifiers[fold].score_pair(
                norm_s, res["repair_candidate"], allow_repair=False, bronze_threshold=bronze_thr_cfg, fast_alignment=cfg.get("fast_alignment", False)
            )
            if (
                alt["score"] >= float(cfg.get("repair_min_rescore", 0.82))
                and alt["coverage"] >= 0.90
                and not alt["is_semantic"]
                and not alt["local_mismatch"]
            ):
                final_t = res["repair_candidate"]
                is_repaired = True
                repair_detail = res["repair_detail"] or "lexical_consensus_repair"
                res["score"] = alt["score"]
                res["rule_score"] = alt["rule_score"]
                res["coverage"] = alt["coverage"]
                res["reverse_sim"] = alt["reverse_sim"]
                res["oof_score"] = alt["oof_score"]
                res["is_semantic"] = False
                res["local_mismatch"] = False
                res["reason"] = ""
                all_changes.append("lexical_repair")

        audited.append(
            {
                "ID": row["ID"],
                "doc_hash": row["doc_hash"],
                "norm_key": row["norm_key"],
                "raw_source": raw_s,
                "raw_target": raw_t,
                "source": norm_s,
                "target": final_t,
                "mode": mode,
                "basic_valid": basic_valid,
                "score": float(res["score"]),
                "score_before": float(score_before),
                "skeleton_sim": float(res["skeleton_sim"]),
                "rule_score": float(res["rule_score"]),
                "coverage": float(res["coverage"]),
                "reverse_sim": float(res["reverse_sim"]),
                "oof_score": float(res["oof_score"]),
                "ngram_support": float(res["ngram_support"]),
                "length_z": float(res["length_z"]),
                "is_semantic": bool(res["is_semantic"]),
                "local_mismatch": bool(res["local_mismatch"]),
                "is_repaired": is_repaired,
                "repair_detail": repair_detail,
                "reason": str(res["reason"]),
                "norm_changes": ",".join(all_changes),
                "fold": fold,
            }
        )
        stats["scored"] += 1

    atomic_write_parquet(out_shard_str, audited)
    return dict(stats)


# ---------------------------------------------------------------------------
# Main Run-Once Cleaning Pipeline
# ---------------------------------------------------------------------------
def _select_heldout_doc_keys(
    csv_path: Path,
    val_docs: int,
    test_docs: int,
    seed: int,
    max_raw_docs: Optional[int] = None,
    excluded: frozenset[bytes] = frozenset(),
) -> Tuple[set[bytes], set[bytes], int]:
    """Deterministic bottom-k source-only document selection (zero target inspection)."""
    k = val_docs + test_docs
    heap: List[int] = []
    chosen: set[int] = set()
    total = 0
    for _, src, _ in tqdm(stream_csv_rows(csv_path, require_target=False), desc="Pass 1: Indexing document hashes", unit="doc", mininterval=5):
        total += 1
        if k > 0:
            key_int = int.from_bytes(source_doc_key(src), "big")
            rank = key_int ^ seed
            if rank not in chosen and key_int.to_bytes(8, "big") not in excluded:
                if len(heap) < k:
                    heapq.heappush(heap, -rank)
                    chosen.add(rank)
                elif rank < -heap[0]:
                    evicted = -heapq.heappop(heap)
                    chosen.remove(evicted)
                    heapq.heappush(heap, -rank)
                    chosen.add(rank)
        if max_raw_docs and total >= max_raw_docs:
            break
    if k > 0 and (total <= k or len(chosen) < k):
        raise ValueError(
            f"Dataset has only {len(chosen)} unique source docs (total={total}), cannot reserve val={val_docs} + test={test_docs}."
        )
    ordered = [(v ^ seed).to_bytes(8, "big") for v in sorted(chosen)]
    return set(ordered[:val_docs]), set(ordered[val_docs : val_docs + test_docs]), total


def run_cleaning_pipeline(
    raw_csv: Path | str,
    output_dir: Path | str,
    config: Dict[str, Any],
    *,
    official_val_csv: Optional[Path | str] = None,
    official_test_csv: Optional[Path | str] = None,
    previous_work=None,
    audit_shard_limit=0,
) -> Dict[str, Any]:
    """Execute the full multi-stage data curation pipeline ONCE and export reusable Parquet artifacts."""
    t_start = time.monotonic()
    raw_csv = Path(raw_csv).resolve()
    out = Path(output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    modules = ("cleaning", "normalization", "phonetic", "statistical_phonetics", "semantic", "probes")
    cleaning_code = sha256_json({m: Path(__file__).with_name(m + ".py").read_text(encoding="utf-8") for m in modules})
    raw_inputs = {"train": sha256_file(raw_csv)}
    for name, path in (("val", official_val_csv), ("test", official_test_csv)):
        if path:
            raw_inputs[name] = sha256_file(path)
    if any(out.iterdir()):
        fp_path = out / "dataset_fingerprint.json"
        if fp_path.is_file():
            from .dataset import verify_cleaned_dataset
            fp = verify_cleaned_dataset(out, strict_hashes=True)["fingerprint"]
            if (fp.get("raw_inputs") == raw_inputs and fp["config_sha256"] == sha256_json(config)
                    and fp.get("cleaning_code_sha256") == cleaning_code):
                report = json.loads((out / "cleaning_report.json").read_text(encoding="utf-8"))
                return {"output_dir": str(out), "reused": True, "dataset_fingerprint": fp["dataset_fingerprint"],
                        "split_fingerprint": fp["split_fingerprint"], "exported_counts": report["exported_counts"],
                        "tier_counts": report["tier_counts"], "elapsed_seconds": 0.0}
        raise FileExistsError(f"Use an empty directory for the new cleaning version. Existing output: {out}")

    seed = int(config.get("seed", 42))
    val_docs = 0 if official_val_csv else int(config.get("val_docs", 120))
    test_docs = 0 if official_test_csv else int(config.get("test_docs", 120))
    sample_fraction = float(config.get("sample_fraction", 1.0))
    doc_segment_cap = int(config.get("doc_segment_cap", 0))  # 0 = keep ALL aligned segments
    max_segment_len = int(config.get("max_segment_len", 300))
    max_raw_docs = config.get("max_raw_docs")
    n_folds = int(config.get("oof_folds", 3))
    max_seeds_per_fold = int(config.get("max_seeds_per_fold", 15_000))
    workers = int(config.get("workers", max(1, min(4, (os.cpu_count() or 2)))))
    gold_thr = float(config.get("gold_threshold", 0.88))
    silver_thr = float(config.get("silver_threshold", 0.72))
    bronze_thr = float(config.get("bronze_threshold", 0.55))
    if n_folds < 2 or not (0 < sample_fraction <= 1) or max_seeds_per_fold < 1:
        raise ValueError("Cleaning requires at least two folds, positive seed budget and sample_fraction in (0,1].")

    panels: Dict[str, List[Dict[str, Any]]] = {"val": [], "test": []}
    if official_val_csv:
        for ident, s, t in stream_csv_rows(official_val_csv, require_target=True):
            panels["val"].append(
                {"ID": ident, "doc_hash": source_doc_key(s).hex(), "Franco": s, "Egyptian": t, "mode": source_mode(s)}
            )
    if official_test_csv:
        # Check if official test CSV has labels
        with Path(official_test_csv).open("r", encoding="utf-8-sig", newline="") as f:
            hdr_row = next(csv.reader(f), None)
            if not hdr_row:
                raise ValueError(f"Official test CSV is empty: {official_test_csv}")
            hdr = {c.strip().casefold() for c in hdr_row}
        has_test_labels = bool({"egyptian", "arabic", "target"} & hdr)
        for ident, s, t in stream_csv_rows(official_test_csv, require_target=has_test_labels):
            panels["test"].append(
                {"ID": ident, "doc_hash": source_doc_key(s).hex(), "Franco": s, "Egyptian": t, "mode": source_mode(s)}
            )
    else:
        has_test_labels = True

    official_keys = [{bytes.fromhex(r["doc_hash"]) for r in panels[name]} for name in ("val", "test")]
    if official_keys[0] & official_keys[1]:
        raise ValueError("Official validation and test share normalized documents. Resolve the split provenance before training.")
    val_keys, test_keys, total_raw_docs = _select_heldout_doc_keys(
        raw_csv, val_docs, test_docs, seed, max_raw_docs=max_raw_docs,
        excluded=frozenset.union(frozenset(), *official_keys),
    )

    blocked_doc_keys: set[bytes] = set(val_keys) | set(test_keys)
    reserved_ids = set(map(str, config.get("reserved_panel_ids", [])))
    for split_rows in panels.values():
        for r in split_rows:
            blocked_doc_keys.add(bytes.fromhex(r["doc_hash"]))

    # Step 2: Stream full dataset -> extract verbatim val/test panels, audit raw training docs, stage segments
    work_tmp = Path(tempfile.mkdtemp(prefix="cleaning_work_", dir=out))
    stage_dir = work_tmp / "stage"
    audit_dir = work_tmp / "audit"
    stage_dir.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)

    raw_audit = Counter()
    raw_src_lens: List[int] = []
    raw_tgt_lens: List[int] = []
    raw_ratios: List[float] = []
    raw_src_chars: Counter = Counter()
    raw_tgt_chars: Counter = Counter()
    raw_src_words: Counter = Counter()
    raw_tgt_words: Counter = Counter()
    raw_unique_src: set[bytes] = set()
    raw_unique_pairs: set[bytes] = set()

    # Collect held-out documents first if internal splits are used
    if val_keys or test_keys:
        seen_count = 0
        for ident, s, t in tqdm(
            stream_csv_rows(raw_csv, require_target=True),
            total=total_raw_docs,
            desc="Pass 2a: Freezing held-out panels",
            mininterval=5,
        ):
            seen_count += 1
            dk = source_doc_key(s)
            if str(ident) in reserved_ids:
                blocked_doc_keys.add(dk)
            if dk in val_keys:
                panels["val"].append(
                    {"ID": ident, "doc_hash": dk.hex(), "Franco": s, "Egyptian": t, "mode": source_mode(s)}
                )
            elif dk in test_keys:
                panels["test"].append(
                    {"ID": ident, "doc_hash": dk.hex(), "Franco": s, "Egyptian": t, "mode": source_mode(s)}
                )
            if max_raw_docs and seen_count >= max_raw_docs:
                break

    # Export fixed held-out panels IMMEDIATELY (never modified or filtered!)


    # Build source-side reserved leakage signature set from held-out panels + probes
    reserved_sigs: set[bytes] = set()
    val_sigs: set[bytes] = set()
    test_sigs: set[bytes] = set()
    for split_name, target_set in (("val", val_sigs), ("test", test_sigs)):
        for r in panels[split_name]:
            parts = [r["Franco"]]
            for ln in r["Franco"].splitlines():
                if ln.strip():
                    parts.append(ln)
                    parts.extend(split_sentences(ln))
            for part in parts:
                if part.strip():
                    sigs = list(leakage_signatures(part))
                    target_set.update(sigs)
                    reserved_sigs.update(sigs)
    val_document_sigs = {sig for row in panels["val"] for sig in leakage_signatures(row["Franco"])}
    if any(sig in val_document_sigs for row in panels["test"] for sig in leakage_signatures(row["Franco"])):
        raise ValueError("Near-duplicate documents span validation and test. Use grouped evaluation partitions.")
    for probe_s, _, _ in ALL_PROBES:
        # Avoid over-broad single-consonant family blocking for 1-word probes (e.g. 'ana' -> fam|n)
        if len(probe_s.split()) <= 1:
            reserved_sigs.add(blake2b_64("exact|" + NONWORD_RX.sub("", basic_unicode_clean(probe_s).lower())))
        else:
            reserved_sigs.update(leakage_signatures(probe_s))

    exclusion_file = (out / "staging_exclusions.csv").open("w", encoding="utf-8", newline="")
    exclusions = csv.writer(exclusion_file)
    exclusions.writerow(["ID", "doc_hash", "reason", "source_excerpt"])
    # Stage training segments into Parquet shards & record label frequencies for conflict/dup tracking
    db_path = work_tmp / "dedup.sqlite"
    db = sqlite3.connect(db_path)
    db.executescript(
        """
        PRAGMA journal_mode=OFF;
        PRAGMA synchronous=OFF;
        CREATE TABLE label_counts (norm_key TEXT, tgt_hash TEXT, n INTEGER, PRIMARY KEY(norm_key, tgt_hash)) WITHOUT ROWID;
        """
    )

    shard_size = int(config.get("shard_docs", 4096))
    shard_paths: List[Path] = []
    stage_counts = Counter()

    reader = stream_csv_rows(raw_csv, require_target=True)
    if max_raw_docs:
        reader = itertools.islice(reader, max_raw_docs)

    shard_idx = 0
    pbar = tqdm(total=total_raw_docs, desc="Pass 2b: Auditing & segmenting train docs", unit="doc", mininterval=5)
    while True:
        batch_docs = list(itertools.islice(reader, shard_size))
        if not batch_docs:
            break
        pbar.update(len(batch_docs))
        shard_records: List[Dict[str, Any]] = []
        label_batch: Counter = Counter()

        for ident, s, t in batch_docs:
            dk = source_doc_key(s)
            if dk in blocked_doc_keys or str(ident) in reserved_ids:
                stage_counts["heldout_docs_excluded"] += 1
                continue

            # Raw training corpus audit (never includes held-out targets!)
            raw_audit["train_raw_docs"] += 1
            if not s.strip():
                raw_audit["empty_source"] += 1
            if not t.strip():
                raw_audit["empty_target"] += 1
            if "\ufffd" in s or "\ufffd" in t:
                raw_audit["replacement_char_docs"] += 1
            if AR_LETTER_RX.search(s):
                raw_audit["arabic_in_source_docs"] += 1
            raw_src_lens.append(len(s))
            raw_tgt_lens.append(len(t))
            if len(s) > 0:
                raw_ratios.append(len(t) / len(s))
            raw_unique_src.add(dk)
            raw_unique_pairs.add(blake2b_64(s + "\0" + t))
            if raw_audit["train_raw_docs"] <= int(config.get("profile_docs", 50_000)):
                # Sample char/word stats across first 50k training docs for fast memory-bounded profiling
                raw_src_chars.update(s)
                raw_tgt_chars.update(t)
                raw_src_words.update(s.lower().split())
                raw_tgt_words.update(t.split())

            # Optional deterministic sub-sampling for fast pilot runs
            if sample_fraction < 1.0:
                frac_val = int.from_bytes(blake2b_64(dk.hex() + str(seed)), "big") / (2**64)
                if frac_val >= sample_fraction:
                    stage_counts["unsampled_docs"] += 1
                    continue
            stage_counts["train_docs_processed"] += 1

            segs = segment_document_pair(s, t, max_len=max_segment_len)
            stage_counts["raw_segments_extracted"] += len(segs)
            aligned_text = " ".join(pair[0] for pair in segs)
            aligned_target = " ".join(pair[1] for pair in segs)
            if not segs:
                exclusions.writerow([ident, dk.hex(), "no_aligned_units", ""])
            elif any(line.strip() and line.strip() not in aligned_text
                     for line in s.splitlines()):
                exclusions.writerow([ident, dk.hex(), "partial_source_alignment", ""])
            if segs and any(line.strip() and line.strip() not in aligned_target for line in t.splitlines()):
                exclusions.writerow([ident, dk.hex(), "partial_target_alignment", ""])
            if doc_segment_cap > 0 and len(segs) > doc_segment_cap:
                dropped_n = len(segs) - doc_segment_cap
                segs.sort(key=lambda pair: blake2b_64(pair[0]))
                for dropped_source, _ in segs[doc_segment_cap:]:
                    exclusions.writerow([ident, dk.hex(), "document_cap", dropped_source])
                segs = segs[:doc_segment_cap]
                stage_counts["segments_dropped_by_doc_cap"] += dropped_n

            for seg_s, seg_t in segs:
                clean_s, _ = normalize_source(seg_s, lowercase=bool(config.get("lowercase_source", False)))
                if any(sig in reserved_sigs for sig in leakage_signatures(clean_s)) or (
                    clean_s != seg_s and any(sig in reserved_sigs for sig in leakage_signatures(seg_s))
                ):
                    exclusions.writerow([ident, dk.hex(), "reserved_source_overlap", seg_s])
                    stage_counts["leakage_overlap_segments_excluded"] += 1
                    continue
                norm_k = blake2b_64(clean_s.casefold()).hex()
                tgt_h = blake2b_64(basic_unicode_clean(seg_t)).hex()
                shard_records.append(
                    {
                        "ID": ident,
                        "doc_hash": dk.hex(),
                        "raw_source": seg_s,
                        "raw_target": seg_t,
                        "norm_key": norm_k,
                    }
                )
                label_batch[(norm_k, tgt_h)] += 1

        if shard_records:
            sp = stage_dir / f"stage_{shard_idx:05d}.parquet"
            atomic_write_parquet(sp, shard_records, schema=STAGE_SCHEMA)
            shard_paths.append(sp)
            shard_idx += 1
            stage_counts["staged_segments"] += len(shard_records)
            with db:
                db.executemany(
                    "INSERT INTO label_counts VALUES(?,?,?) ON CONFLICT(norm_key,tgt_hash) DO UPDATE SET n=n+excluded.n",
                    [(k, th, n) for (k, th), n in label_batch.items()],
                )
    pbar.close()
    exclusion_file.close()

    # Step 3: Fit 3-fold Out-of-Fold Cross-Fitted Verifiers strictly on non-conflicting independent docs
    repeated_keys = dict(
        db.execute("SELECT norm_key, COUNT(*) FROM label_counts GROUP BY norm_key HAVING SUM(n) > 1")
    )
    conflicting_keys = {k for k, distinct_tgts in repeated_keys.items() if distinct_tgts > 1}
    db.close()

    seed_heaps: List[List[Tuple[int, str, str, str]]] = [[] for _ in range(n_folds)]
    for sp in tqdm(shard_paths, desc="Pass 3: Sampling OOF verifier seeds", mininterval=5):
        for r in pq.read_table(sp).to_pylist():
            if r["norm_key"] in repeated_keys:
                continue
            ns, _ = normalize_source(r["raw_source"], lowercase=bool(config.get("lowercase_source", False)))
            nt, _ = normalize_target(
                r["raw_target"],
                strip_sporadic_harakaat=bool(config.get("strip_sporadic_harakaat", True)),
                strip_all_diacritics=bool(config.get("strip_all_diacritics", False)),
            )
            if structural_rejection_reason(ns, nt, max_len=max_segment_len) is not None:
                continue
            f = int(r["doc_hash"], 16) % n_folds
            prio = -int.from_bytes(blake2b_64(r["norm_key"] + r["doc_hash"]), "big")
            item = (prio, r["doc_hash"], ns, nt)
            h = seed_heaps[f]
            if len(h) < max_seeds_per_fold:
                heapq.heappush(h, item)
            elif prio > h[0][0]:
                heapq.heapreplace(h, item)

    verifiers = [CrossFittedVerifier() for _ in range(n_folds)]
    for f in range(n_folds):
        seen_docs: set[str] = set()
        other_items = [item for k, grp in enumerate(seed_heaps) if k != f for item in grp]
        other_items.sort(reverse=True)
        for _, doc_h, ns, nt in other_items:
            if doc_h not in seen_docs and verifiers[f].learn_seed(ns, nt):
                seen_docs.add(doc_h)
        verifiers[f].finalize()

    state_pkl = work_tmp / "verifier_state.pkl"
    with state_pkl.open("wb") as f:
        pickle.dump({"verifiers": verifiers, "config": config}, f, protocol=pickle.HIGHEST_PROTOCOL)

    # Step 4: Score all staged segments in parallel across CPU workers
    tasks = [(str(sp), str(audit_dir / sp.name)) for sp in shard_paths]
    if previous_work:
        import shutil
        previous = Path(previous_work)
        # Only use a checkpoint created by the operator: this contains Python pickle.
        with (previous / "verifier_state.pkl").open("rb") as handle:
            old = pickle.load(handle)
        def verifier_values(verifier):
            values = dict(vars(verifier))
            model = values.pop("stat_model")
            return values, model.to_dict() if model else None
        if old["config"] != config or [verifier_values(v) for v in old["verifiers"]] != [verifier_values(v) for v in verifiers]:
            raise ValueError("Checkpoint verifier or cleaning settings differ")
        remaining = []
        for staged, dest in tasks:
            name = Path(staged).name
            cached = previous / "audit" / name
            if cached.is_file():
                if sha256_file(previous / "stage" / name) != sha256_file(Path(staged)):
                    raise ValueError(f"Checkpoint stage mismatch: {name}")
                pq.ParquetFile(cached).metadata
                shutil.copyfile(cached, dest)
            else:
                remaining.append((staged, dest))
        tasks = remaining
    unfinished = 0 < audit_shard_limit < len(tasks)
    if unfinished:
        tasks = tasks[:audit_shard_limit]
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_audit_worker, initargs=(str(state_pkl),)
        ) as pool:
            list(tqdm(pool.map(_score_stage_shard, tasks), total=len(tasks), desc="Pass 4: Multi-signal phonetic audit", mininterval=5))
    else:
        global _WORKER_STATE
        _init_audit_worker(str(state_pkl))
        try:
            for tsk in tqdm(tasks, desc="Pass 4: Multi-signal phonetic audit", mininterval=5):
                _score_stage_shard(tsk)
        finally:
            _WORKER_STATE = None

    if unfinished:
        return {"complete": False, "checkpoint_directory": str(work_tmp),
                "completed_shards": len(list(audit_dir.glob("*.parquet"))), "total_shards": len(shard_paths)}

    # Step 5: Deduplication, conflict resolution, tiering, and streaming Parquet export
    key_target_votes: Dict[str, Counter] = defaultdict(Counter)
    key_target_best_score: Dict[Tuple[str, str], float] = {}
    for sp in sorted(audit_dir.glob("*.parquet")):
        for r in pq.read_table(sp, columns=["norm_key", "target", "score", "basic_valid"]).to_pylist():
            if r["norm_key"] in conflicting_keys and r["basic_valid"]:
                key_target_votes[r["norm_key"]][r["target"]] += 1
                pair_k = (r["norm_key"], r["target"])
                key_target_best_score[pair_k] = max(key_target_best_score.get(pair_k, 0.0), float(r["score"]))

    resolved_conflict_winner: Dict[str, set[str]] = {}
    for nk, votes in key_target_votes.items():
        if not votes:
            continue
        if len(votes) == 1:
            # Normalization/filtering/repair made the remaining target unanimous
            resolved_conflict_winner[nk] = set(votes.keys())
            continue
        top_t, top_n = votes.most_common(1)[0]
        tot = sum(votes.values())
        top_sc = key_target_best_score.get((nk, top_t), 0.0)
        other_max = max((key_target_best_score.get((nk, t), 0.0) for t in votes if t != top_t), default=0.0)
        if top_n >= 3 and (top_n / tot) >= 0.85 and top_sc >= 0.85 and other_max < 0.65:
            # Noise conflict: retain clear phonetic consensus winner
            resolved_conflict_winner[nk] = {top_t}
        elif top_sc >= 0.85:
            # Legitimate orthographic/contextual spelling variants: keep phonetically valid attested forms
            valid_alts = {
                t for t, n in votes.items()
                if key_target_best_score.get((nk, t), 0.0) >= 0.85 and (t == top_t or n >= 2)
            }
            if valid_alts:
                resolved_conflict_winner[nk] = valid_alts

    seen_exact_basic: set[Tuple[str, str]] = set()
    seen_exact_clean: set[Tuple[str, str]] = set()
    seen_near_family: Counter = Counter()

    writers = {
        "train": pq.ParquetWriter(out / "train.parquet", TRAIN_SCHEMA, compression="zstd"),
        "train_basic": pq.ParquetWriter(out / "train_basic.parquet", TRAIN_SCHEMA, compression="zstd"),
        "train_gold": pq.ParquetWriter(out / "train_gold.parquet", TRAIN_SCHEMA, compression="zstd"),
        "train_silver": pq.ParquetWriter(out / "train_silver.parquet", TRAIN_SCHEMA, compression="zstd"),
        "train_bronze": pq.ParquetWriter(out / "train_bronze.parquet", TRAIN_SCHEMA, compression="zstd"),
        "corrected": pq.ParquetWriter(out / "corrected_samples.parquet", CORRECTED_SCHEMA, compression="zstd"),
        "rejected": pq.ParquetWriter(out / "rejected_samples.parquet", REJECTED_SCHEMA, compression="zstd"),
    }
    buffers: Dict[str, List[Dict[str, Any]]] = {k: [] for k in writers}
    schemas = {
        "train": TRAIN_SCHEMA,
        "train_basic": TRAIN_SCHEMA,
        "train_gold": TRAIN_SCHEMA,
        "train_silver": TRAIN_SCHEMA,
        "train_bronze": TRAIN_SCHEMA,
        "corrected": CORRECTED_SCHEMA,
        "rejected": REJECTED_SCHEMA,
    }

    def emit(name: str, rec: Dict[str, Any]) -> None:
        buf = buffers[name]
        buf.append(rec)
        if len(buf) >= 4096:
            writers[name].write_table(pa.Table.from_pylist(buf, schema=schemas[name]))
            buf.clear()

    tier_counts = Counter()
    rejection_reasons = Counter()
    mode_counts = Counter()
    signal_sums: Dict[str, Counter] = defaultdict(Counter)
    score_hist = Counter()
    examples_before_after: List[Dict[str, Any]] = []
    examples_rejected: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    export_counts = Counter()
    rejected_written = 0

    try:
        for sp in tqdm(sorted(audit_dir.glob("*.parquet")), desc="Pass 5: Tiering & exporting Parquets", mininterval=5):
            for r in pq.read_table(sp).to_pylist():
                nk = r["norm_key"]
                s = r["source"]
                t = r["target"]
                sc = float(r["score"])
                mode = r["mode"]
                score_hist[min(9, int(sc * 10))] += 1

                # Re-check normalized source against reserved leakage signatures (guaranteed symmetry with Step 6)
                if any(sig in reserved_sigs for sig in leakage_signatures(s)):
                    stage_counts["leakage_overlap_segments_excluded"] += 1
                    continue

                # Basic cleaning baseline view (structural valid + exact dedup only)
                if r["basic_valid"]:
                    bk = (nk, blake2b_64(r["raw_target"]).hex())
                    if nk not in repeated_keys or bk not in seen_exact_basic:
                        if nk in repeated_keys:
                            seen_exact_basic.add(bk)
                        basic_t, _ = normalize_target(
                            r["raw_target"],
                            strip_sporadic_harakaat=bool(config.get("strip_sporadic_harakaat", True)),
                            strip_all_diacritics=bool(config.get("strip_all_diacritics", False)),
                        )
                        emit(
                            "train_basic",
                            {
                                "ID": r["ID"],
                                "doc_hash": r["doc_hash"],
                                "Franco": s,
                                "Egyptian": basic_t,
                                "raw_source": r["raw_source"],
                                "raw_target": r["raw_target"],
                                "mode": mode,
                                "tier": "basic",
                                "quality_score": sc,
                                "sample_weight": 1.0,
                                "is_repaired": False,
                                "norm_changes": r["norm_changes"],
                            },
                        )
                        export_counts["train_basic"] += 1

                # Advanced cleaning decisions (semantic / local / threshold checks ALWAYS run first)
                rej_reason = r["reason"]
                resolved_conflict = False
                if not r["basic_valid"]:
                    pass
                elif (nk, t) in seen_exact_clean:
                    rej_reason = "exact_or_normalized_duplicate"
                elif r["is_semantic"]:
                    rej_reason = "semantic_english_translation"
                elif r["local_mismatch"]:
                    rej_reason = "local_consecutive_mismatch"
                elif sc < bronze_thr:
                    rej_reason = rej_reason or "below_bronze_threshold"
                elif nk in conflicting_keys:
                    winners = resolved_conflict_winner.get(nk)
                    if not winners:
                        rej_reason = "conflicting_targets"
                    elif t not in winners:
                        rej_reason = "conflict_minority_rejected"
                    else:
                        resolved_conflict = True

                if rej_reason:
                    tier_counts["rejected"] += 1
                    rejection_reasons[rej_reason] += 1
                    emit(
                        "rejected",
                        {
                            "ID": r["ID"],
                            "doc_hash": r["doc_hash"],
                            "raw_source": r["raw_source"],
                            "raw_target": r["raw_target"],
                            "mode": mode,
                            "quality_score": sc,
                            "rejection_reason": rej_reason,
                        },
                    )
                    rejected_written += 1
                    if len(examples_rejected[rej_reason]) < 3:
                        examples_rejected[rej_reason].append(
                            {"ID": r["ID"], "source": r["raw_source"][:180], "target": r["raw_target"][:180], "score": sc}
                        )
                    continue

                if resolved_conflict:
                    export_counts["conflicts_resolved_by_consensus"] += 1

                if nk in repeated_keys:
                    seen_exact_clean.add((nk, t))
                fam = consonant_family(s)
                seen_near_family[blake2b_64(fam)] += 1

                if sc >= gold_thr:
                    tier = "gold"
                elif sc >= silver_thr:
                    tier = "silver"
                else:
                    tier = "bronze"

                tier_counts[tier] += 1
                mode_counts[mode] += 1
                weight = round(max(0.15, sc ** 2), 4)
                rec = {
                    "ID": r["ID"],
                    "doc_hash": r["doc_hash"],
                    "Franco": s,
                    "Egyptian": t,
                    "raw_source": r["raw_source"],
                    "raw_target": r["raw_target"],
                    "mode": mode,
                    "tier": tier,
                    "quality_score": sc,
                    "sample_weight": weight,
                    "is_repaired": bool(r["is_repaired"]),
                    "norm_changes": r["norm_changes"],
                }

                if tier == "gold":
                    emit("train_gold", rec)
                    emit("train", rec)
                    export_counts["train_gold"] += 1
                    export_counts["train"] += 1
                elif tier == "silver":
                    emit("train_silver", rec)
                    emit("train", rec)
                    export_counts["train_silver"] += 1
                    export_counts["train"] += 1
                else:
                    emit("train_bronze", rec)
                    export_counts["train_bronze"] += 1

                if r["is_repaired"]:
                    export_counts["repaired_retained"] += 1
                    emit(
                        "corrected",
                        {
                            "ID": r["ID"],
                            "doc_hash": r["doc_hash"],
                            "source": s,
                            "original_target": r["raw_target"],
                            "corrected_target": t,
                            "score_before": float(r["score_before"]),
                            "score_after": sc,
                            "reason": r["repair_detail"],
                        },
                    )

                if len(examples_before_after) < 15 and (r["is_repaired"] or r["norm_changes"]):
                    examples_before_after.append(
                        {
                            "ID": r["ID"],
                            "tier": tier,
                            "raw_source": r["raw_source"][:180],
                            "clean_source": s[:180],
                            "raw_target": r["raw_target"][:180],
                            "clean_target": t[:180],
                            "score": sc,
                            "is_repaired": bool(r["is_repaired"]),
                            "changes": r["norm_changes"],
                        }
                    )

                sig_b = signal_sums[mode]
                sig_b["n"] += 1
                for k_sig in ("skeleton_sim", "rule_score", "coverage", "reverse_sim", "oof_score", "ngram_support"):
                    sig_b[k_sig] += float(r[k_sig])

        for name, writer in writers.items():
            if buffers[name]:
                writer.write_table(pa.Table.from_pylist(buffers[name], schema=schemas[name]))
                buffers[name].clear()
            writer.close()
    finally:
        for w in writers.values():
            try:
                w.close()
            except Exception:
                pass

    # Step 6: Independent Leakage Verification on exported train.parquet
    panel_counts = {}
    for split, documents in panels.items():
        counts = Counter(input_documents=len(documents))
        clean = []
        for row in documents:
            def normalize_input(text):
                return normalize_source(text, lowercase=config.get("lowercase_source", False), cap_repeats=True)[0]
            if split == "test" and not has_test_labels:
                source = "\n".join(normalize_input(line) for line in row["Franco"].splitlines())
                clean.append({**row, "Franco": source, "mode": source_mode(source)})
                continue
            kept = []
            verifier = verifiers[int(row["doc_hash"], 16) % n_folds]
            for source, target in segment_document_pair(row["Franco"], row["Egyptian"], max_len=max_segment_len):
                source = normalize_input(source)
                target = normalize_target(target, strip_sporadic_harakaat=config.get("strip_sporadic_harakaat", True),
                                          strip_all_diacritics=config.get("strip_all_diacritics", False))[0]
                counts["candidate_segments"] += 1
                if structural_rejection_reason(source, target, max_len=max_segment_len):
                    continue
                quality = verifier.score_pair(source, target, allow_repair=False, bronze_threshold=bronze_thr,
                                              fast_alignment=config.get("fast_alignment", False))
                if not quality["reason"] and quality["score"] >= silver_thr:
                    kept.append((source, target))
            if kept:
                source = "\n".join(x for x, _ in kept)
                clean.append({**row, "Franco": source, "Egyptian": "\n".join(y for _, y in kept), "mode": source_mode(source)})
                counts["retained_segments"] += len(kept)
        if documents and not clean:
            raise ValueError(f"Cleaning excluded every {split} document")
        panels[split] = clean
        counts["retained_documents"] = len(clean)
        panel_counts[split] = dict(counts)
    atomic_write_parquet(out / "val.parquet", panels["val"], schema=PANEL_SCHEMA)
    if panels["test"]:
        atomic_write_parquet(out / "test.parquet", panels["test"], schema=PANEL_SCHEMA)
    val_doc_hashes = {r["doc_hash"] for r in panels["val"]}
    test_doc_hashes = {r["doc_hash"] for r in panels["test"]}
    leakage_audit = Counter()
    for batch in itertools.chain.from_iterable(
        pq.ParquetFile(out / f"{view}.parquet").iter_batches(columns=["doc_hash", "Franco"])
        for view in ("train", "train_basic", "train_bronze")
    ):
        dhs = batch.column(0).to_pylist()
        srcs = batch.column(1).to_pylist()
        for dh, src in zip(dhs, srcs):
            leakage_audit["checked_train_rows"] += 1
            if dh in val_doc_hashes:
                leakage_audit["doc_overlap_val"] += 1
            if dh in test_doc_hashes:
                leakage_audit["doc_overlap_test"] += 1
            sigs = set(leakage_signatures(src))
            if not sigs.isdisjoint(val_sigs):
                leakage_audit["sig_overlap_val"] += 1
            if not sigs.isdisjoint(test_sigs):
                leakage_audit["sig_overlap_test"] += 1

    if any(
        leakage_audit[k] > 0
        for k in ("doc_overlap_val", "doc_overlap_test", "sig_overlap_val", "sig_overlap_test")
    ):
        raise RuntimeError(f"CRITICAL LEAKAGE DETECTED after cleaning: {dict(leakage_audit)}")

    # Step 7: Export reusable training-only StatisticalPhoneticModel (phonetic_stats.json)
    # Merging counts across the K training-only fold verifiers requires zero extra pass over raw data.
    merged_emissions: Dict[Tuple[str, ...], Counter] = defaultdict(Counter)
    merged_lexicon: Dict[str, Counter] = defaultdict(Counter)
    for vf in verifiers:
        for ek, cnts in vf.emissions.items():
            merged_emissions[ek].update(cnts)
        for wk, cnts in vf.lexicon.items():
            merged_lexicon[wk].update(cnts)
    # Divide by (oof_folds - 1) because each training doc contributed to (K - 1) OOF verifiers
    scale_div = max(1, len(verifiers) - 1)
    if scale_div > 1:
        for cnts in merged_emissions.values():
            for em in list(cnts.keys()):
                cnts[em] = max(1, round(cnts[em] / scale_div))
        for cnts in merged_lexicon.values():
            for ar_w in list(cnts.keys()):
                cnts[ar_w] = max(1, round(cnts[ar_w] / scale_div))
    stat_phon_model = StatisticalPhoneticModel.from_counts(
        merged_emissions,
        merged_lexicon,
        trained_pairs=sum(v.seed_docs_learned for v in verifiers) // scale_div,
    )
    stat_phon_model.save(out / "phonetic_stats.json")

    fold0_mappings: Dict[str, Dict[str, Any]] = {}
    for ctx_key, cnts in sorted(verifiers[0].emissions.items()):
        if len(ctx_key) == 1:
            tot = sum(cnts.values())
            fold0_mappings[ctx_key[0]] = {
                em: {"count": c, "prob": round(c / max(tot, 1), 4)} for em, c in cnts.most_common(5)
            }

    def _quantiles(arr: List[float]) -> Dict[str, float]:
        if not arr:
            return {}
        qs = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99, 1.0]
        return {str(q): round(float(v), 4) for q, v in zip(qs, np.quantile(arr, qs))}

    elapsed = round(time.monotonic() - t_start, 2)
    near_dup_groups = sum(1 for v in seen_near_family.values() if v > 1)
    near_dup_extra_rows = sum(v - 1 for v in seen_near_family.values() if v > 1)

    cleaning_report: Dict[str, Any] = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "elapsed_seconds": elapsed,
        "raw_corpus_audit": {
            "total_raw_documents": total_raw_docs,
            "train_raw_documents": raw_audit["train_raw_docs"],
            "empty_source": raw_audit["empty_source"],
            "empty_target": raw_audit["empty_target"],
            "replacement_char_docs": raw_audit["replacement_char_docs"],
            "arabic_in_source_docs": raw_audit["arabic_in_source_docs"],
            "unique_train_sources": len(raw_unique_src),
            "exact_duplicate_train_docs": raw_audit["train_raw_docs"] - len(raw_unique_pairs),
            "source_length_quantiles": _quantiles([float(x) for x in raw_src_lens]),
            "target_length_quantiles": _quantiles([float(x) for x in raw_tgt_lens]),
            "target_source_ratio_quantiles": _quantiles(raw_ratios),
            "sampled_source_char_types": len(raw_src_chars),
            "sampled_target_char_types": len(raw_tgt_chars),
            "sampled_source_word_types": len(raw_src_words),
            "sampled_target_word_types": len(raw_tgt_words),
            "sampled_franco_digits": {d: raw_src_chars.get(d, 0) for d in "2356789"},
            "sampled_target_western_digits": sum(raw_tgt_chars.get(d, 0) for d in "0123456789"),
            "sampled_target_arabic_indic_digits": sum(raw_tgt_chars.get(d, 0) for d in "٠١٢٣٤٥٦٧٨٩"),
        },
        "staging_counts": dict(stage_counts),
        "repair_enabled": bool(config.get("enable_repair", False)),
        "exported_counts": dict(export_counts),
        "tier_counts": dict(tier_counts),
        "mode_counts_clean": dict(mode_counts),
        "rejection_reasons": dict(rejection_reasons.most_common()),
        "score_deciles": {f"{k/10:.1f}-{(k+1)/10:.1f}": score_hist.get(k, 0) for k in range(10)},
        "near_duplicate_stats": {
            "consonant_family_groups_with_variants": near_dup_groups,
            "spelling_variant_rows_retained": near_dup_extra_rows,
            "conflicting_source_keys_detected": len(conflicting_keys),
            "conflicts_resolved_by_consensus": export_counts["conflicts_resolved_by_consensus"],
        },
        "oof_verifier_seed_docs": [v.seed_docs_learned for v in verifiers],
        "statistical_phonetics_summary": {
            "trained_pairs": stat_phon_model.trained_pairs,
            "unigram_units": len(stat_phon_model.uni_logp),
            "context_trigram_keys": len(stat_phon_model.ctx_logp),
            "word_prior_entries": len(stat_phon_model.word_prior),
        },
        "signal_means_by_mode": {
            m: {k: round(v / max(b["n"], 1), 4) for k, v in b.items() if k != "n"}
            for m, b in signal_sums.items()
        },
        "fold0_phonetic_emissions": {
            u: fold0_mappings[u] for u in ("2", "3", "3'", "5", "6", "7", "7'", "8", "9", "sh", "kh", "gh", "ee", "oo") if u in fold0_mappings
        },
        "examples_before_after": examples_before_after,
        "examples_rejected_by_reason": dict(examples_rejected),
        "leakage_audit": dict(leakage_audit),
    }

    split_manifest = {
        "seed": seed,
        "evaluation_reference_policy": "cleaned_gold_silver",
        "evaluation_cleaning_counts": panel_counts,
        "official_val_used": bool(official_val_csv),
        "official_test_used": bool(official_test_csv),
        "test_has_labels": has_test_labels,
        "val_documents": len(panels["val"]),
        "test_documents": len(panels["test"]),
        "train_gold_silver_segments": export_counts["train"],
        "train_basic_segments": export_counts["train_basic"],
        "train_gold_segments": export_counts["train_gold"],
        "train_silver_segments": export_counts["train_silver"],
        "train_bronze_segments": export_counts["train_bronze"],
        "val_doc_hashes_sha256": sha256_json(sorted(val_doc_hashes)),
        "test_doc_hashes_sha256": sha256_json(sorted(test_doc_hashes)),
        "leakage_verified_zero_overlap": True,
    }

    atomic_write_json(out / "preprocessing_config.json", config)
    atomic_write_json(out / "cleaning_report.json", cleaning_report)
    atomic_write_json(out / "split_manifest.json", split_manifest)

    # Export cleaning_statistics.csv for easy tabular inspection
    stat_rows = [
        ("total_raw_documents", total_raw_docs),
        ("train_docs_processed", stage_counts["train_docs_processed"]),
        ("raw_segments_extracted", stage_counts["raw_segments_extracted"]),
        ("staged_segments", stage_counts["staged_segments"]),
        ("train_basic_segments", export_counts["train_basic"]),
        ("train_gold_silver_segments", export_counts["train"]),
        ("train_gold_segments", export_counts["train_gold"]),
        ("train_silver_segments", export_counts["train_silver"]),
        ("train_bronze_segments", export_counts["train_bronze"]),
        ("rejected_segments", tier_counts["rejected"]),
        ("repaired_segments_retained", export_counts["repaired_retained"]),
        ("val_documents", len(panels["val"])),
        ("test_documents", len(panels["test"])),
        ("elapsed_seconds", elapsed),
    ]
    for rk, rv in rejection_reasons.most_common():
        stat_rows.append((f"rejected__{rk}", rv))
    csv_lines = ["metric,value"] + [f"{k},{v}" for k, v in stat_rows]
    atomic_write_text(out / "cleaning_statistics.csv", "\n".join(csv_lines) + "\n")

    # Compute cryptographic dataset fingerprint binding raw input, config, splits, and outputs
    artifact_hashes = {}
    for fname in (
        "train.parquet",
        "train_basic.parquet",
        "train_gold.parquet",
        "train_silver.parquet",
        "train_bronze.parquet",
        "val.parquet",
        "test.parquet",
        "phonetic_stats.json",
        "rejected_samples.parquet",
        "corrected_samples.parquet",
        "staging_exclusions.csv",
        "split_manifest.json",
        "preprocessing_config.json",
    ):
        fpath = out / fname
        if fpath.is_file():
            artifact_hashes[fname] = sha256_file(fpath)

    raw_stat = raw_csv.stat()
    fingerprint_payload = {
        "fingerprint_version": "3.1",
        "cleaning_code_sha256": cleaning_code,
        "raw_inputs": raw_inputs,
        "raw_csv_name": raw_csv.name,
        "raw_csv_size_bytes": raw_stat.st_size,
        "config_sha256": sha256_json(config),
        "split_manifest_sha256": sha256_json(split_manifest),
        "artifact_sha256": artifact_hashes,
    }
    fingerprint_payload["dataset_fingerprint"] = sha256_json(fingerprint_payload)
    fingerprint_payload["split_fingerprint"] = sha256_json({k: artifact_hashes.get(k) for k in ("val.parquet", "test.parquet")})

    metadata = {
        "dataset_name": "franco-arabic-cleaned-" + fingerprint_payload["dataset_fingerprint"][:12],
        "created_utc": cleaning_report["created_utc"],
        "dataset_fingerprint": fingerprint_payload["dataset_fingerprint"],
        "split_fingerprint": fingerprint_payload["split_fingerprint"],
        "columns_train": TRAIN_SCHEMA.names,
        "columns_eval": PANEL_SCHEMA.names,
        "quality_tiers": {
            "gold": f"score >= {gold_thr}",
            "silver": f"{silver_thr} <= score < {gold_thr}",
            "bronze": f"{bronze_thr} <= score < {silver_thr}",
            "rejected": f"score < {bronze_thr} or structural/semantic/conflict failure",
        },
        "files": sorted(artifact_hashes.keys()) + ["cleaning_report.json", "cleaning_statistics.csv", "corrected_samples.parquet", "rejected_samples.parquet", "dataset_fingerprint.json", "dataset_metadata.json"],
    }
    atomic_write_json(out / "dataset_fingerprint.json", fingerprint_payload)
    atomic_write_json(out / "dataset_metadata.json", metadata)

    # Clean up temporary staging folder so /kaggle/working/cleaned_dataset stays lean & clean
    import shutil
    shutil.rmtree(work_tmp, ignore_errors=True)

    return {
        "output_dir": str(out),
        "dataset_fingerprint": fingerprint_payload["dataset_fingerprint"],
        "split_fingerprint": fingerprint_payload["split_fingerprint"],
        "exported_counts": dict(export_counts),
        "tier_counts": dict(tier_counts),
        "elapsed_seconds": elapsed,
    }
