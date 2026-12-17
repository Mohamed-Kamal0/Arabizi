"""Resumable single/multi-GPU fine-tuning for strictly phonetic Franco-to-Arabic transliteration.

Directly consumes the output of ``00_Advanced_Data_Cleaning.ipynb`` (``train.parquet``,
``train_gold.parquet``, ``train_silver.parquet`` — which store BOTH normalized ``Franco/Egyptian``
AND original ``raw_source/raw_target`` columns with ``quality_score`` and ``sample_weight``),
or falls back to strictly-phonetic Franco-only segments from ``prepare_data.py``.

Key guarantees:
* Strictly Franco -> Arabic phonetic transliteration (``book -> بوك``, never Latin copy, never
  Arabic-script source copying, never semantic translation).
* Target vocabulary NEVER receives Latin/non-Arabic letters; source vocabulary NEVER receives
  Arabic letters.
* Optional ``--exclude-panel-dir`` enforces zero document-level and line-level overlap with all
  evaluation panels and diagnostic phonetic probes (even across different Notebook 00 splits).
* Supports confidence weighting (``sample_weight``) and training-time Franco spelling augmentation
  (``FrancoAugmenter`` seeded from ``00``'s ``phonetic_stats.json``).
* Kaggle-resilient DDP: atomic ``latest.pt``, ``best_model.pt`` (EMA weights), frozen CTC head,
  collective deadline stop across ranks, and ``--fit-to-deadline`` cosine schedule fitting.

Launch on 2xT4:  torchrun --standalone --nproc_per_node=2 finetune.py ...
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import time
import unicodedata
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence

from ..data.augmentation import FrancoAugmenter
from ..data.faithful import _key as norm_line_key
from ..data.faithful import panel_line_keys
from ..data.statistical_phonetics import StatisticalPhoneticModel
from ..data.tokenizer import BOS_ID, EOS_ID, PAD_ID, UNK_ID, CharacterTokenizer
from ..inference.decoder import amp_is_safe, translate_documents
from ..models.factory import build_model
from .checkpoint import TopKCheckpointManager, atomic_torch_save, average_state_dicts

_AR_LETTER_RX = re.compile(r"[\u0621-\u063A\u0641-\u064A\u066E\u066F\u0671-\u06D3\u06FA-\u06FC]")
_LATIN_LETTER_RX = re.compile(r"[A-Za-z]")

# High-precision shifted semantic-translation guard applied on-the-fly in C++ (PyArrow RE2) when
# loading 00_Advanced_Data_Cleaning Parquets without rerunning expensive cleaning:
# (src_regex, semantic_tgt_regex, phonetic_exempt_regex).
_SHIFTED_SEMANTIC_RULES = (
    (r"(?i)\bbooks?\b", r"كتاب|كتب", r"بوك"),
    (r"(?i)\bcomputers?\b", r"حاسوب|الحاسوب|حاسب", r"كمبيوتر|كومبيوتر"),
    (r"(?i)\bmeetings?\b", r"اجتماع|الاجتماع", r"ميتينج|ميتنج"),
    (r"(?i)\bprojects?\b", r"مشروع|المشروع", r"بروجكت|بروجيكت"),
    (r"(?i)\b(?:program|programming)\b", r"برنامج|البرنامج|برمجة|البرمجة", r"بروجرام"),
    (r"(?i)\bstory\b", r"قصة|القصة", r"ستور"),
    (r"(?i)\bshare\b", r"شارك|تشارك|مشاركة|يشارك", r"شير"),
    (r"(?i)\bposts?\b", r"منشور|المنشور", r"بوست"),
    (r"(?i)\bfiles?\b", r"ملف|الملف", r"فايل"),
    (r"(?i)\bemails?\b", r"بريد|البريد", r"إيميل|ايميل"),
    (r"(?i)\bphones?\b", r"هاتف|الهاتف", r"فون"),
    (r"(?i)\bschools?\b", r"مدرسة|المدرسة", r"سكول"),
    (r"(?i)\bgood\s+morning\b", r"صباح\s+الخير", r"مورنينج|مورنج"),
    (r"(?i)\b(?:thank\s+you|thanks)\b", r"شكرا|شكراً", r"ثانك|سانك"),
)


def _is_arabic_letter(ch: str) -> bool:
    return bool(ch) and ch.isalpha() and unicodedata.name(ch, "").startswith("ARABIC")


def _is_non_arabic_letter(ch: str) -> bool:
    return bool(ch) and ch.isalpha() and not unicodedata.name(ch, "").startswith("ARABIC")


# ---------------------------------------------------------------------------
# Tokenizer expansion (strictly Franco source / Arabic-only target) and weight transplant
# ---------------------------------------------------------------------------
TARGET_NORM = {"mode": "raw"}


def format_target_text(text: str) -> str:
    """Apply configured target text policy ('raw' preserves original orthography; 'cleaned' normalizes)."""
    text = (text or "").replace("\r", "")
    if TARGET_NORM["mode"] == "cleaned":
        from ..data.normalization import normalize_target
        text = normalize_target(text)[0]
    return text


# Backward-compatible alias
raw_target_text = format_target_text


def count_characters(table: pa.Table, limit: int = 2_000_000) -> Tuple[Counter, Counter]:
    tok = CharacterTokenizer(["<pad>", "<bos>", "<eos>", "<unk>"], ["<pad>", "<bos>", "<eos>", "<unk>"])
    src_counts: Counter = Counter()
    tgt_counts: Counter = Counter()
    n = min(limit, table.num_rows)
    for batch in table.slice(0, n).to_batches(max_chunksize=65536):
        for s in batch.column("source").to_pylist():
            src_counts.update(tok.prepare_source_text(s))
        for t in batch.column("target").to_pylist():
            tgt_counts.update(format_target_text(t))
    return src_counts, tgt_counts


def expand_tokenizer(
    base: CharacterTokenizer,
    src_counts: Counter,
    tgt_counts: Counter,
    min_src: int = 20,
    min_tgt: int = 20,
    *,
    arabic_only_target: bool = True,
    franco_only_source: bool = True,
) -> CharacterTokenizer:
    """Append frequent unseen characters; existing ids are unchanged so weights transplant row-wise.

    Enforces strict script separation by default:
    * Target vocabulary NEVER adds Latin or other non-Arabic letters (only Arabic letters,
      diacritics, digits, punctuation).
    * Source vocabulary NEVER adds Arabic letters (strictly Franco input).
    """
    src = list(base.src_tokens)
    tgt = list(base.tgt_tokens)
    have_s, have_t = set(src), set(tgt)
    bad = {"\n", "\r", "\t", "\ufffd"}
    src += sorted(
        c for c, n in src_counts.items()
        if n >= min_src and c not in have_s and c not in bad
        and (not franco_only_source or not _is_arabic_letter(c))
    )
    tgt += sorted(
        c for c, n in tgt_counts.items()
        if n >= min_tgt and c not in have_t and c not in bad
        and (not arabic_only_target or not _is_non_arabic_letter(c))
    )
    return CharacterTokenizer(src, tgt, lowercase_source=base.lowercase_source, kind=base.kind)


def transplant_weights(model: nn.Module, old_state: Dict[str, torch.Tensor],
                       old_tok: CharacterTokenizer, new_tok: CharacterTokenizer) -> Dict[str, int]:
    """Copy every compatible tensor; extend vocabulary-indexed matrices with sensible new rows."""
    new_state = model.state_dict()
    stats = {"copied": 0, "extended": 0, "skipped": 0}
    vs_old, vt_old = old_tok.src_vocab_size, old_tok.tgt_vocab_size
    with torch.no_grad():
        for key, value in old_state.items():
            if key not in new_state:
                stats["skipped"] += 1
                continue
            target = new_state[key]
            if target.shape == value.shape:
                target.copy_(value)
                stats["copied"] += 1
                continue
            rows_old = vs_old if key.startswith("src_emb") else vt_old
            if target.dim() >= 1 and value.shape[0] == rows_old and target.shape[1:] == value.shape[1:]:
                target[:rows_old].copy_(value)
                if target.dim() == 2:
                    scale = value[4:].std().item() * 0.5
                    target[rows_old:].normal_(0.0, scale)
                else:
                    target[rows_old:].fill_(value[4:].mean().item())
                stats["extended"] += 1
            else:
                stats["skipped"] += 1
    model.load_state_dict(new_state)
    return stats


# ---------------------------------------------------------------------------
# Data loading (00_Advanced_Data_Cleaning Parquets OR fallback segments.parquet)
# ---------------------------------------------------------------------------
def _load_exclusion_sets(panel_dir: Optional[Path | str]) -> Tuple[set, set]:
    """Load document IDs and normalized line keys from all panel Parquets (+ diagnostic probes)."""
    excluded_ids: set = set()
    docs: List[Tuple[str, str]] = []
    if panel_dir:
        pdir = Path(panel_dir)
        if pdir.is_dir():
            for p in sorted(pdir.glob("*.parquet")):
                if p.stem.endswith("_franco"):
                    continue  # subset of base panel already covered
                tbl = pq.read_table(p, columns=["ID", "Franco", "Egyptian"])
                for r in tbl.to_pylist():
                    excluded_ids.add(str(r["ID"]))
                    docs.append((str(r["Franco"]), str(r["Egyptian"])))
    line_keys = panel_line_keys(docs, include_probes=True)
    return excluded_ids, line_keys


def _read_normalized_table(
    path: Path | str,
    *,
    source_col: str = "auto",
    target_col: str = "auto",
    target_norm: str = "raw",
    use_weights: bool = True,
) -> pa.Table:
    """Read either a 00_Advanced_Data_Cleaning Parquet or a faithful segments Parquet into a uniform schema."""
    pf = pq.ParquetFile(path)
    names = set(pf.schema_arrow.names)

    if {"Franco", "Egyptian"} <= names:
        # Output of 00_Advanced_Data_Cleaning.ipynb
        s_col = ("Franco" if source_col == "auto" else source_col)
        if target_col == "auto":
            t_col = "raw_target" if (target_norm == "raw" and "raw_target" in names) else "Egyptian"
        else:
            t_col = target_col
        if s_col not in names or t_col not in names:
            raise KeyError(f"{path} missing requested columns ({s_col}, {t_col}); available: {sorted(names)}")
        wanted = [s_col, t_col]
        for opt in ("ID", "tier", "quality_score", "sample_weight", "mode"):
            if opt in names and opt not in wanted:
                wanted.append(opt)
        raw = pf.read(columns=wanted)
        n = raw.num_rows
        ids = raw["ID"] if "ID" in names else pa.array([""] * n, type=pa.string())
        tiers = raw["tier"] if "tier" in names else pa.array(["cleaned"] * n, type=pa.string())
        qual = pc.cast(raw["quality_score"], pa.float32()) if "quality_score" in names else pa.array([1.0] * n, type=pa.float32())
        if use_weights and "sample_weight" in names:
            weights = pc.cast(raw["sample_weight"], pa.float32())
        else:
            weights = pa.array([1.0] * n, type=pa.float32())
        return pa.table({
            "ID": pc.cast(ids, pa.string()),
            "source": pc.cast(raw[s_col], pa.string()),
            "target": pc.cast(raw[t_col], pa.string()),
            "kind": pa.array(["franco"] * n, type=pa.string()),
            "tier": pc.cast(tiers, pa.string()),
            "quality": qual,
            "weight": weights,
        })

    if {"source", "target"} <= names:
        wanted = ["source", "target"]
        for opt in ("ID", "kind", "quality", "weight"):
            if opt in names and opt not in wanted:
                wanted.append(opt)
        raw = pf.read(columns=wanted)
        n = raw.num_rows
        ids = raw["ID"] if "ID" in names else pa.array([""] * n, type=pa.string())
        kinds = raw["kind"] if "kind" in names else pa.array(["franco"] * n, type=pa.string())
        qual = pc.cast(raw["quality"], pa.float32()) if "quality" in names else pa.array([1.0] * n, type=pa.float32())
        weights = pc.cast(raw["weight"], pa.float32()) if (use_weights and "weight" in names) else pa.array([1.0] * n, type=pa.float32())
        return pa.table({
            "ID": pc.cast(ids, pa.string()),
            "source": pc.cast(raw["source"], pa.string()),
            "target": pc.cast(raw["target"], pa.string()),
            "kind": pc.cast(kinds, pa.string()),
            "tier": pa.array(["segment"] * n, type=pa.string()),
            "quality": qual,
            "weight": weights,
        })

    raise ValueError(f"Unrecognized training Parquet schema in {path}: {sorted(names)}")


class SegmentStore:
    """Columnar segment storage supporting 00_Advanced_Data_Cleaning and segment Parquets."""

    def __init__(
        self,
        paths: Sequence[Path | str],
        max_rows: int = 0,
        seed: int = 0,
        kinds: Optional[Sequence[str]] = None,
        tiers: Optional[Sequence[str]] = None,
        min_quality: float = 0.0,
        *,
        source_col: str = "auto",
        target_col: str = "auto",
        target_norm: str = "raw",
        use_weights: bool = True,
        quality_power: float = 1.0,
        strict_franco_arabic: bool = True,
        exclude_panel_dir: Optional[Path | str] = None,
    ):
        tables = [
            _read_normalized_table(
                p, source_col=source_col, target_col=target_col,
                target_norm=target_norm, use_weights=use_weights,
            )
            for p in paths
        ]
        table = pa.concat_tables(tables).combine_chunks()
        self.filter_stats: Dict[str, int] = {"loaded": table.num_rows}

        if kinds:
            table = table.filter(pc.is_in(table["kind"], value_set=pa.array(list(kinds))))
        if tiers:
            table = table.filter(pc.is_in(table["tier"], value_set=pa.array(list(tiers))))
        if min_quality > 0:
            table = table.filter(pc.greater_equal(table["quality"], pa.scalar(float(min_quality), type=pa.float32())))
        if use_weights and abs(float(quality_power) - 1.0) > 1e-6 and table.num_rows > 0:
            pw = pc.power(pc.max_element_wise(table["weight"], pa.scalar(1e-4, type=pa.float32())), pa.scalar(float(quality_power), type=pa.float32()))
            table = table.set_column(table.schema.get_field_index("weight"), "weight", pw)

        if strict_franco_arabic and table.num_rows > 0:
            # Vectorized C++ regex guard: ZERO Arabic letters in source, ZERO Latin letters in target.
            non_empty = pc.and_(
                pc.greater(pc.utf8_length(table["source"]), 0),
                pc.greater(pc.utf8_length(table["target"]), 0),
            )
            no_ar_src = pc.invert(pc.match_substring_regex(table["source"], r"[\x{0621}-\x{063A}\x{0641}-\x{064A}\x{066E}-\x{06D3}]"))
            no_lat_tgt = pc.invert(pc.match_substring_regex(table["target"], r"[A-Za-z]"))
            before = table.num_rows
            table = table.filter(pc.and_(non_empty, pc.and_(no_ar_src, no_lat_tgt)))
            self.filter_stats["script_filtered"] = before - table.num_rows

            # Fast on-the-fly shifted semantic-translation guard (catches reordered phrases like
            # "Switch Energy Project" -> "مشروع سويتش إنيرجي" without rerunning 00 cleaning)
            if table.num_rows > 0:
                bad_sem = None
                for src_pat, sem_pat, phon_pat in _SHIFTED_SEMANTIC_RULES:
                    hit = pc.and_(
                        pc.match_substring_regex(table["source"], src_pat),
                        pc.and_(
                            pc.match_substring_regex(table["target"], sem_pat),
                            pc.invert(pc.match_substring_regex(table["target"], phon_pat)),
                        ),
                    )
                    bad_sem = hit if bad_sem is None else pc.or_(bad_sem, hit)
                if bad_sem is not None:
                    before_sem = table.num_rows
                    table = table.filter(pc.invert(bad_sem))
                    self.filter_stats["shifted_semantic_filtered"] = before_sem - table.num_rows

        if exclude_panel_dir and table.num_rows > 0:
            excluded_ids, line_keys = _load_exclusion_sets(exclude_panel_dir)
            if excluded_ids:
                before = table.num_rows
                table = table.filter(pc.invert(pc.is_in(table["ID"], value_set=pa.array(sorted(excluded_ids), type=pa.string()))))
                self.filter_stats["panel_id_excluded"] = before - table.num_rows
            if line_keys and table.num_rows > 0:
                keep_chunks = []
                dropped = 0
                for batch in table.to_batches(max_chunksize=65536):
                    srcs = batch.column("source").to_pylist()
                    tgts = batch.column("target").to_pylist()
                    mask = []
                    for s, t in zip(srcs, tgts):
                        hit = (len(s) >= 8 and norm_line_key(s) in line_keys) or (len(t) >= 25 and norm_line_key(t) in line_keys)
                        if hit:
                            dropped += 1
                        mask.append(not hit)
                    keep_chunks.append(pa.array(mask, type=pa.bool_()))
                if dropped:
                    table = table.filter(pa.chunked_array(keep_chunks)).combine_chunks()
                self.filter_stats["panel_line_excluded"] = dropped

        if max_rows and table.num_rows > max_rows:
            idx = np.sort(np.random.default_rng(seed).choice(table.num_rows, max_rows, replace=False))
            table = table.take(pa.array(idx))

        self.target_col_used = (
            "Egyptian"
            if (target_col == "Egyptian" or (target_col == "auto" and target_norm == "cleaned" and "tier" in table.column_names))
            else target_col
        )
        self.filter_stats["final"] = table.num_rows
        self.table = table
        self.lengths = np.maximum(
            pc.utf8_length(table["source"]).to_numpy(zero_copy_only=False),
            pc.utf8_length(table["target"]).to_numpy(zero_copy_only=False),
        ).astype(np.int64)
        self.kinds = Counter(table["kind"].to_pylist()) if table.num_rows < 20_000_000 else {}
        self.tiers = Counter(table["tier"].to_pylist()) if table.num_rows < 20_000_000 else {}

    def __len__(self) -> int:
        return self.table.num_rows

    def get(self, indices: Sequence[int]) -> List[Tuple[str, str, float]]:
        sub = self.table.take(pa.array(indices, type=pa.int64()))
        return list(zip(
            sub.column("source").to_pylist(),
            sub.column("target").to_pylist(),
            sub.column("weight").to_pylist(),
        ))


def make_batches(lengths: np.ndarray, *, max_tokens: int, max_batch: int, seed: int, epoch: int,
                 world_size: int) -> List[np.ndarray]:
    """Deterministic length-bucketed batches with a padded-token budget (same on every rank)."""
    rng = np.random.default_rng(seed * 1000 + epoch)
    order = rng.permutation(len(lengths))
    batches: List[np.ndarray] = []
    for start in range(0, len(order), 16384):
        chunk = order[start:start + 16384]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        lens = lengths[chunk] + 2
        i = 0
        n = len(chunk)
        while i < n:
            j = i + 1
            while j < n and (j - i + 1) * lens[j] <= max_tokens and (j - i) < max_batch:
                j += 1
            batches.append(chunk[i:j])
            i = j
    perm = rng.permutation(len(batches))
    batches = [batches[k] for k in perm]
    usable = len(batches) - len(batches) % max(1, world_size)
    return batches[:usable]


def encode_batch(
    tok: CharacterTokenizer,
    items: Sequence[Tuple[str, str, float]],
    max_len: int,
    *,
    augmenter: Optional[FrancoAugmenter] = None,
    rng: Optional[random.Random] = None,
    apply_target_norm: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    src, tgt, wts = [], [], []
    for s, t, w in items:
        if augmenter is not None and rng is not None:
            s = augmenter.augment(s, rng)
        ids, _, _ = tok.encode_source(s, max_len=max_len)
        src.append(torch.tensor(ids, dtype=torch.long))
        t_fmt = (format_target_text(t) if apply_target_norm else (t or "").replace("\r", ""))[:max_len]
        tgt.append(torch.tensor([BOS_ID] + [tok.tgt_to_id.get(c, UNK_ID) for c in t_fmt] + [EOS_ID], dtype=torch.long))
        wts.append(float(w))
    return (
        pad_sequence(src, batch_first=True, padding_value=PAD_ID),
        pad_sequence(tgt, batch_first=True, padding_value=PAD_ID),
        torch.tensor(wts, dtype=torch.float32),
    )


# ---------------------------------------------------------------------------
# Distributed helpers
# ---------------------------------------------------------------------------
def setup_dist() -> Tuple[int, int, int, torch.device]:
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        if os.environ.get("FRANCO_DDP_BACKEND") == "gloo" or not torch.cuda.is_available():
            dist.init_process_group("gloo", timeout=timedelta(hours=2))
            return rank, world, local, torch.device("cpu")
        torch.cuda.set_device(local)
        dist.init_process_group("nccl", timeout=timedelta(hours=2))
        return rank, world, local, torch.device("cuda", local)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 1, 0, device


def is_main(rank: int) -> bool:
    return rank == 0


def barrier(world: int) -> None:
    if world > 1:
        dist.barrier()


def any_flag(flag: bool, world: int, device: torch.device) -> bool:
    if world == 1:
        return flag
    t = torch.tensor([1.0 if flag else 0.0], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item() > 0)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def document_cer(refs: Sequence[str], preds: Sequence[str]) -> Dict[str, float]:
    from rapidfuzz.distance import Levenshtein
    e = c = we = wc = ex = lat = 0
    for r, p in zip(refs, preds):
        r, p = (r or "").strip(), (p or "").strip()
        e += Levenshtein.distance(r, p)
        c += len(r)
        rw, pw = r.split(), p.split()
        we += Levenshtein.distance(rw, pw)
        wc += len(rw)
        ex += r == p
        if _LATIN_LETTER_RX.search(p):
            lat += 1
    return {
        "CER": e / max(1, c),
        "WER": we / max(1, wc),
        "exact_match": ex / max(1, len(refs)),
        "latin_leakage_docs": lat,
        "char_edits": e,
        "ref_chars": c,
        "docs": len(refs),
    }


def evaluate_docs(
    model: nn.Module,
    tok: CharacterTokenizer,
    docs: Sequence[Dict[str, str]],
    device: torch.device,
    *,
    use_amp: bool,
    max_chunk_chars: int,
    batch_size: int = 64,
    copy_arabic_lines: bool = False,
) -> Dict[str, float]:
    model.eval()
    preds = translate_documents(
        model, tok, [d["Franco"] for d in docs], device, batch_size=batch_size, beam_size=1,
        use_amp=use_amp, max_chunk_chars=max_chunk_chars, copy_arabic_lines=copy_arabic_lines,
        arabic_only=True, progress=False,
    )
    return document_cer([d["Egyptian"] for d in docs], preds)


def _load_probe_csv(path: Optional[str]) -> List[Dict[str, str]]:
    if not path or not Path(path).is_file():
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip().casefold(): c for c in (reader.fieldnames or [])}
        return [
            {"ID": r[cols["id"]], "Franco": r[cols["franco"]], "Egyptian": r[cols["egyptian"]]}
            for r in reader
        ]


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------
def save_portable(
    path: Path,
    state: Dict[str, torch.Tensor],
    tok: CharacterTokenizer,
    model_config: Dict[str, Any],
    *,
    experiment_id: str,
    metrics: Dict[str, Any],
    step: int,
    decoding: Dict[str, Any],
    phonetic_stats: Optional[Dict[str, Any]] = None,
) -> None:
    atomic_torch_save({
        "checkpoint_format": "franco_v2_portable",
        "experiment_id": experiment_id,
        "model_state_dict": {k: v.detach().cpu() for k, v in state.items()},
        "tokenizer": tok.to_dict(),
        "model_config": model_config,
        "dataset_fingerprint": "cleaned_phonetic_v2",
        "split_fingerprint": "eval_ids_v1",
        "val_metrics": metrics,
        "epoch": int(step),
        "decoding_config": {
            **decoding,
            "copy_arabic_lines_default": False,
            "copy_arabic_lines": False,
            "arabic_only_output": True,
        },
        "train_word_freq": {},
        "phonetic_stats": phonetic_stats,
    }, path)


def load_init(path: Path | str) -> Dict[str, Any]:
    return torch.load(Path(path), map_location="cpu", weights_only=False)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    rank, world, _, device = setup_dist()
    main = is_main(rank)
    TARGET_NORM["mode"] = args.target_norm
    out = Path(args.out)
    if main:
        out.mkdir(parents=True, exist_ok=True)
    barrier(world)
    start_wall = time.time()
    deadline = args.deadline if args.deadline else (start_wall + args.hours * 3600 if args.hours else 0)

    torch.manual_seed(args.seed + rank)
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)

    latest_path = out / "latest.pt"
    resume_state = None
    if args.resume and latest_path.is_file():
        resume_state = torch.load(latest_path, map_location="cpu", weights_only=False)

    store = SegmentStore(
        args.segments,
        max_rows=args.max_rows,
        seed=args.seed,
        kinds=args.kinds,
        tiers=args.tiers,
        min_quality=args.min_quality,
        source_col=args.source_col,
        target_col=args.target_col,
        target_norm=args.target_norm,
        use_weights=bool(args.use_weights),
        quality_power=float(args.quality_power),
        strict_franco_arabic=bool(args.strict_franco_arabic),
        exclude_panel_dir=args.exclude_panel_dir,
    )
    if len(store) == 0:
        raise ValueError(f"SegmentStore is empty after filtering ({store.filter_stats})")

    phonetic_stats_dict: Optional[Dict[str, Any]] = None
    if args.phonetic_stats and Path(args.phonetic_stats).is_file():
        phonetic_stats_dict = StatisticalPhoneticModel.load(args.phonetic_stats).to_dict()

    if resume_state is not None:
        tok = CharacterTokenizer.from_dict(resume_state["tokenizer"])
        model_config = resume_state["model_config"]
        model = build_model(model_config, tok)
        model.load_state_dict(resume_state["model_state_dict"])
        transplant = resume_state.get("transplant", {})
        if phonetic_stats_dict is None:
            phonetic_stats_dict = resume_state.get("phonetic_stats")
    else:
        init = load_init(args.init)
        old_tok = CharacterTokenizer.from_dict(init["tokenizer"])
        model_config = dict(init["model_config"])
        if phonetic_stats_dict is None:
            phonetic_stats_dict = init.get("phonetic_stats")
        if args.expand_vocab:
            sc, tc = count_characters(store.table)
            tok = expand_tokenizer(
                old_tok, sc, tc, min_src=args.min_char_freq, min_tgt=args.min_char_freq,
                arabic_only_target=True, franco_only_source=True,
            )
        else:
            tok = old_tok
        model = build_model(model_config, tok)
        transplant = transplant_weights(model, init["model_state_dict"], old_tok, tok)
        del init
    model.to(device)

    augmenter: Optional[FrancoAugmenter] = None
    if args.augment:
        aug_kwargs = dict(
            word_swap_prob=0.08,
            phonetic_sub_prob=0.04,
            vowel_drop_prob=0.03,
            clitic_jitter_prob=0.08,
            case_jitter_prob=0.12,
            max_len=args.max_len,
        )
        if phonetic_stats_dict and phonetic_stats_dict.get("word_prior"):
            augmenter = FrancoAugmenter.from_word_priors(phonetic_stats_dict["word_prior"], **aug_kwargs)
        else:
            augmenter = FrancoAugmenter(**aug_kwargs)

    if main:
        latin_in_tgt = [c for c in tok.tgt_tokens[4:] if _is_non_arabic_letter(c)]
        print(
            f"[finetune] world={world} device={device} segments={len(store):,} "
            f"tiers={dict(store.tiers)} filter={store.filter_stats}",
            flush=True,
        )
        print(
            f"[finetune] vocab src={tok.src_vocab_size} tgt={tok.tgt_vocab_size} "
            f"latin_in_tgt={len(latin_in_tgt)} transplant={transplant} "
            f"augment={augmenter is not None} (variants={len(augmenter.variant_map) if augmenter else 0}) "
            f"target_norm={args.target_norm} target_col={args.target_col}",
            flush=True,
        )

    # Freeze auxiliary CTC head (decoder CE fine-tuning does not backprop into CTC head -> avoids DDP error)
    for name, p in model.named_parameters():
        if name.startswith("ctc_head."):
            p.requires_grad_(False)

    use_amp = bool(args.amp) and amp_is_safe(device)
    ddp_model = (
        DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
        if world > 1 else model
    )
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.dim() < 2 or "norm" in name.lower() else decay).append(p)
    optimizer = torch.optim.AdamW(
        [{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=args.lr, betas=(0.9, 0.98), eps=1e-8,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epoch_batches = make_batches(
        store.lengths, max_tokens=args.max_tokens, max_batch=args.max_batch,
        seed=args.seed, epoch=0, world_size=world,
    )
    batches_per_epoch = max(1, len(epoch_batches) // world)
    total_steps = args.max_steps or max(1, int(args.epochs * batches_per_epoch / args.grad_accum))
    warmup = max(1, int(args.warmup_steps))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total_steps - warmup))
        return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * progress)))

    ema = (
        {k: v.detach().clone().float() for k, v in model.state_dict().items() if v.is_floating_point()}
        if args.ema > 0 else None
    )

    step = 0
    epoch = 0
    cursor = 0
    fitted = False
    best_cer = float("inf")
    history: List[Dict[str, Any]] = []
    if resume_state is not None:
        try:
            optimizer.load_state_dict(resume_state["optimizer"])
        except ValueError as exc:
            if main:
                print(f"[finetune] WARNING: optimizer state not restored ({exc}); continuing with fresh moments", flush=True)
        if resume_state.get("scaler") and use_amp:
            scaler.load_state_dict(resume_state["scaler"])
        if ema is not None and resume_state.get("ema"):
            ema = {k: v.to(device).float() for k, v in resume_state["ema"].items()}
        step, epoch, cursor = resume_state["step"], resume_state["epoch"], resume_state["cursor"]
        best_cer = resume_state.get("best_cer", float("inf"))
        saved_total = int(resume_state.get("total_steps", total_steps))
        total_steps = max(saved_total, int(args.max_steps)) if args.max_steps else saved_total
        fitted = bool(resume_state.get("fitted", False))
        history = resume_state.get("history", [])
        rng = resume_state.get("rng", {}).get(str(rank))
        if rng:
            torch.set_rng_state(rng["torch"])
            np.random.set_state(rng["numpy"])
            random.setstate(rng["python"])
        if main:
            print(f"[finetune] resumed at step={step} epoch={epoch} cursor={cursor} best_cer={best_cer}", flush=True)
        del resume_state
    if ema is not None:
        ema = {k: v.to(device) for k, v in ema.items()}

    dev_docs: List[Dict[str, str]] = []
    probe_docs: List[Dict[str, str]] = []
    if args.dev and main:
        dev_docs = pq.read_table(args.dev).to_pylist()
        if args.dev_docs:
            dev_docs = dev_docs[: args.dev_docs]
    if args.probes and main:
        probe_docs = _load_probe_csv(args.probes)

    def ema_state_dict() -> Dict[str, torch.Tensor]:
        sd = model.state_dict()
        if ema is None:
            return {k: v.detach().clone() for k, v in sd.items()}
        return {k: (ema[k].to(v.dtype) if k in ema else v.detach().clone()) for k, v in sd.items()}

    eval_model = None

    def run_eval() -> Tuple[Dict[str, float], Optional[Dict[str, float]]]:
        nonlocal eval_model
        if eval_model is None:
            eval_model = build_model(model_config, tok).to(device)
        eval_model.load_state_dict(ema_state_dict())
        dev_m = evaluate_docs(
            eval_model, tok, dev_docs, device, use_amp=use_amp,
            max_chunk_chars=args.max_chunk_chars, batch_size=args.eval_batch_size,
            copy_arabic_lines=False,
        )
        probe_m = None
        if probe_docs:
            probe_m = evaluate_docs(
                eval_model, tok, probe_docs, device, use_amp=use_amp,
                max_chunk_chars=args.max_chunk_chars, batch_size=min(64, args.eval_batch_size),
                copy_arabic_lines=False,
            )
        return dev_m, probe_m

    def save_latest() -> None:
        rng_all = {str(rank): {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}}
        atomic_torch_save({
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema": {k: v.detach().cpu() for k, v in ema.items()} if ema is not None else None,
            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
            "step": step, "epoch": epoch, "cursor": cursor, "best_cer": best_cer, "history": history,
            "rng": rng_all, "tokenizer": tok.to_dict(), "model_config": model_config,
            "transplant": transplant, "args": vars(args), "total_steps": total_steps, "fitted": fitted,
            "phonetic_stats": phonetic_stats_dict,
        }, latest_path)

    decoding = {
        "beam_size": 1,
        "length_penalty": 0.6,
        "phonetic_rerank_weight": 0.0,
        "max_chunk_chars": args.max_chunk_chars,
        "copy_arabic_lines": False,
        "copy_arabic_lines_default": False,
        "arabic_only_output": True,
    }

    topk_mgr = TopKCheckpointManager(out / "topk_ckpts", k=args.swa_k) if (main and dev_docs and args.swa_k >= 2) else None

    # Baseline step-0 guard: save initial checkpoint as best if no earlier best exists yet
    if step == 0 and dev_docs and main and not (out / "best_model.pt").is_file():
        t0 = time.time()
        m0, p0 = run_eval()
        m0["step"], m0["eval_seconds"] = 0, round(time.time() - t0, 1)
        best_cer = m0["CER"]
        ema_sd0 = ema_state_dict()
        save_portable(
            out / "best_model.pt", ema_sd0, tok, model_config,
            experiment_id=args.experiment_id, metrics=m0, step=0, decoding=decoding,
            phonetic_stats=phonetic_stats_dict,
        )
        if topk_mgr is not None:
            topk_mgr.record(m0["CER"], 0, ema_sd0)
        p_msg = f" | probes CER {p0['CER']:.5f} exact {p0['exact_match']:.1%}" if p0 else ""
        print(f"[finetune] baseline step 0: dev CER {m0['CER']:.5f} WER {m0['WER']:.5f}{p_msg} ({m0['eval_seconds']}s)", flush=True)
        history.append({"step": 0, "dev": m0, **({"probes": p0} if p0 else {})})
    barrier(world)

    log_loss = 0.0
    log_tokens = 0
    log_time = time.time()
    stop = False
    micro = 0
    optimizer.zero_grad(set_to_none=True)
    fit_t0, fit_step0 = time.time(), step
    aug_rng = random.Random(args.seed + 1009 * rank)

    def fit_schedule() -> None:
        """Shrink total_steps so the cosine schedule ends before the deadline (decided once, kept on resume)."""
        nonlocal total_steps, fitted
        sec_per_step = (time.time() - fit_t0) / max(1, step - fit_step0)
        usable = (deadline - args.deadline_margin - time.time()) * 0.9
        value = torch.tensor([min(total_steps, step + max(1, int(usable / sec_per_step)))], dtype=torch.long, device=device)
        if world > 1:
            dist.broadcast(value, src=0)
        if main:
            print(f"[finetune] fit-to-deadline: {sec_per_step:.3f}s/step -> total_steps {total_steps} -> {int(value)}", flush=True)
        total_steps = int(value)
        fitted = True

    while not stop and step < total_steps:
        batches = make_batches(
            store.lengths, max_tokens=args.max_tokens, max_batch=args.max_batch,
            seed=args.seed, epoch=epoch, world_size=world,
        )
        mine = batches[rank::world]
        while cursor < len(mine):
            idx = mine[cursor]
            cursor += 1
            src, tgt, wts = encode_batch(
                tok, store.get(idx.tolist()), args.max_len,
                augmenter=augmenter, rng=aug_rng,
                apply_target_norm=(args.target_norm == "cleaned" and store.target_col_used != "Egyptian"),
            )
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            wts = wts.to(device, non_blocking=True)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:].clone()
            tgt_out[tgt_out == UNK_ID] = PAD_ID
            sync = (micro + 1) % args.grad_accum == 0
            ctx = ddp_model.no_sync() if (world > 1 and not sync) else torch.enable_grad()
            with ctx:
                with torch.amp.autocast(device.type, enabled=use_amp, dtype=torch.float16):
                    logits = ddp_model(src, tgt_in)
                per_tok = F.cross_entropy(
                    logits.float().reshape(-1, logits.size(-1)),
                    tgt_out.reshape(-1),
                    ignore_index=PAD_ID,
                    label_smoothing=args.label_smoothing,
                    reduction="none",
                ).view_as(tgt_out)
                valid_mask = tgt_out.ne(PAD_ID).float()
                tok_weights = valid_mask * wts.unsqueeze(1)
                loss = (per_tok * tok_weights).sum() / tok_weights.sum().clamp_min(1.0)
                scaler.scale(loss / args.grad_accum).backward()
            ntok = int(tgt_out.ne(PAD_ID).sum())
            log_loss += float(loss.detach()) * ntok
            log_tokens += ntok
            micro += 1
            if not sync:
                continue
            for g in optimizer.param_groups:
                g["lr"] = lr_at(step)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if args.fit_to_deadline and deadline and not fitted and step - fit_step0 >= args.fit_measure_steps:
                fit_schedule()
            if ema is not None:
                d = min(args.ema, (1 + step) / (10 + step))
                with torch.no_grad():
                    for k, v in model.state_dict().items():
                        if k in ema:
                            ema[k].mul_(d).add_(v.float(), alpha=1 - d)

            if main and step % args.log_every == 0:
                el = time.time() - log_time
                print(
                    f"[finetune] step {step}/{total_steps} epoch {epoch} batch {cursor}/{len(mine)} "
                    f"loss {log_loss / max(1, log_tokens):.4f} lr {lr_at(step):.2e} "
                    f"tok/s {log_tokens * world / max(el, 1e-6):,.0f}",
                    flush=True,
                )
                history.append({
                    "step": step, "epoch": epoch,
                    "loss": log_loss / max(1, log_tokens),
                    "lr": lr_at(step),
                    "elapsed_h": (time.time() - start_wall) / 3600,
                })
                log_loss, log_tokens, log_time = 0.0, 0, time.time()

            near_deadline = False
            if deadline and step % 25 == 0:
                near_deadline = any_flag(time.time() > deadline - args.deadline_margin, world, device)
            do_eval = step % args.eval_every == 0 or step >= total_steps or near_deadline
            if do_eval:
                if main and dev_docs:
                    t0 = time.time()
                    m, p_m = run_eval()
                    m["step"], m["eval_seconds"] = step, round(time.time() - t0, 1)
                    history.append({"step": step, "dev": m, **({"probes": p_m} if p_m else {})})
                    p_msg = f" | probes CER {p_m['CER']:.5f} exact {p_m['exact_match']:.1%}" if p_m else ""
                    print(
                        f"[finetune] eval step {step}: dev CER {m['CER']:.5f} WER {m['WER']:.5f}"
                        f"{p_msg} ({m['eval_seconds']}s)",
                        flush=True,
                    )
                    ema_sd = ema_state_dict()
                    if topk_mgr is not None:
                        topk_mgr.record(m["CER"], step, ema_sd)
                    if m["CER"] < best_cer:
                        best_cer = m["CER"]
                        save_portable(
                            out / "best_model.pt", ema_sd, tok, model_config,
                            experiment_id=args.experiment_id, metrics=m, step=step, decoding=decoding,
                            phonetic_stats=phonetic_stats_dict,
                        )
                        print(f"[finetune] new best dev CER {best_cer:.5f} saved", flush=True)
                barrier(world)
            if step % args.save_every == 0 or do_eval:
                if main:
                    save_latest()
                barrier(world)
            if near_deadline or step >= total_steps:
                stop = True
                break
        if not stop and cursor >= len(mine):
            epoch += 1
            cursor = 0
    if main:
        save_latest()
        save_portable(
            out / "last_model.pt", ema_state_dict(), tok, model_config,
            experiment_id=args.experiment_id, metrics={"best_dev_CER": best_cer}, step=step,
            decoding=decoding, phonetic_stats=phonetic_stats_dict,
        )
        swa_cer = None
        if topk_mgr is not None and len(topk_mgr.checkpoint_paths()) >= 2:
            paths = topk_mgr.checkpoint_paths()
            swa_sd = average_state_dicts(paths)
            if eval_model is None:
                eval_model = build_model(model_config, tok).to(device)
            eval_model.load_state_dict({k: v.to(device) for k, v in swa_sd.items()})
            swa_m = evaluate_docs(
                eval_model, tok, dev_docs, device, use_amp=use_amp,
                max_chunk_chars=args.max_chunk_chars, batch_size=args.eval_batch_size,
                copy_arabic_lines=False,
            )
            swa_cer = swa_m["CER"]
            swa_p = None
            if probe_docs:
                swa_p = evaluate_docs(
                    eval_model, tok, probe_docs, device, use_amp=use_amp,
                    max_chunk_chars=args.max_chunk_chars, batch_size=min(64, args.eval_batch_size),
                    copy_arabic_lines=False,
                )
            swa_m["step"] = step
            swa_m["swa_n"] = len(paths)
            p_msg = f" | probes CER {swa_p['CER']:.5f} exact {swa_p['exact_match']:.1%}" if swa_p else ""
            print(f"[finetune] SWA top-{len(paths)} soup: dev CER {swa_cer:.5f} WER {swa_m['WER']:.5f}{p_msg}", flush=True)
            save_portable(
                out / "swa_model.pt", swa_sd, tok, model_config,
                experiment_id=args.experiment_id, metrics=swa_m, step=step, decoding=decoding,
                phonetic_stats=phonetic_stats_dict,
            )
            if swa_cer < best_cer:
                best_cer = swa_cer
                save_portable(
                    out / "best_model.pt", swa_sd, tok, model_config,
                    experiment_id=args.experiment_id, metrics=swa_m, step=step, decoding=decoding,
                    phonetic_stats=phonetic_stats_dict,
                )
                print(f"[finetune] SWA improved best dev CER -> {best_cer:.5f}; promoted swa_model.pt -> best_model.pt", flush=True)
        if not (out / "best_model.pt").is_file():
            save_portable(
                out / "best_model.pt", ema_state_dict(), tok, model_config,
                experiment_id=args.experiment_id, metrics={"note": "no dev panel"}, step=step,
                decoding=decoding, phonetic_stats=phonetic_stats_dict,
            )
        summary = {
            "step": step, "total_steps": total_steps, "epoch": epoch, "best_dev_CER": best_cer,
            "swa_dev_CER": swa_cer, "finished": step >= total_steps, "hours": (time.time() - start_wall) / 3600,
            "filter_stats": store.filter_stats, "history": history,
        }
        (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[finetune] done: step={step}/{total_steps} finished={step >= total_steps} best dev CER={best_cer}", flush=True)
    barrier(world)
    if world > 1:
        dist.destroy_process_group()
    return None


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--init", type=str, help="Portable checkpoint to start from (Model 2 or Model 3 best_model.pt)")
    ap.add_argument("--segments", nargs="+", required=True,
                    help="Training Parquet file(s): 00_Advanced_Data_Cleaning train*.parquet or segments.parquet")
    ap.add_argument("--dev", type=str, default=None, help="Clean Franco->Arabic dev panel parquet (dev_franco.parquet)")
    ap.add_argument("--probes", type=str, default=None, help="Optional phonetic_probes.csv for live monitoring")
    ap.add_argument("--dev-docs", type=int, default=150)
    ap.add_argument("--exclude-panel-dir", type=str, default=None,
                    help="Panel directory whose doc IDs and long lines are strictly excluded from training")
    ap.add_argument("--phonetic-stats", type=str, default=None,
                    help="Optional phonetic_stats.json from 00_Advanced_Data_Cleaning (for augmentation & checkpoint)")
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--experiment-id", type=str, default="cleaned_phonetic_ft")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--fit-to-deadline", action="store_true",
                    help="After --fit-measure-steps, shrink the schedule so it completes before --hours/--deadline")
    ap.add_argument("--fit-measure-steps", type=int, default=200)
    ap.add_argument("--expand-vocab", type=int, default=0,
                    help="1 = add frequent Arabic-only target chars (never Latin) & Franco-only source chars (never Arabic)")
    ap.add_argument("--min-char-freq", type=int, default=20)
    ap.add_argument("--source-col", type=str, default="auto", help="auto, Franco, or raw_source")
    ap.add_argument("--target-col", type=str, default="auto", help="auto, raw_target, or Egyptian")
    ap.add_argument("--kinds", nargs="*", default=None, help="Restrict segment kinds (default: franco)")
    ap.add_argument("--tiers", nargs="*", default=None, help="Restrict 00 cleaning tiers (e.g. gold silver)")
    ap.add_argument("--min-quality", type=float, default=0.0)
    ap.add_argument("--use-weights", type=int, default=1, help="1 = weight loss by sample_weight from 00 cleaning")
    ap.add_argument("--quality-power", type=float, default=1.0, help="Exponent on sample_weight (>1 emphasizes Gold rows)")
    ap.add_argument("--swa-k", type=int, default=3, help="Top-K lowest-CER checkpoints to average for SWA soup (>=2 enables)")
    ap.add_argument("--strict-franco-arabic", type=int, default=1,
                    help="1 = enforce zero Arabic letters in source and zero Latin letters in target")
    ap.add_argument("--augment", type=int, default=0, help="1 = realistic training-time Franco spelling augmentation")
    ap.add_argument("--target-norm", choices=("raw", "cleaned"), default="raw")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.1)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--label-smoothing", type=float, default=0.05)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=12000)
    ap.add_argument("--max-batch", type=int, default=128)
    ap.add_argument("--max-len", type=int, default=320)
    ap.add_argument("--max-chunk-chars", type=int, default=240)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=20261213)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--eval-batch-size", type=int, default=64)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--hours", type=float, default=0.0, help="Wall-clock budget for this session")
    ap.add_argument("--deadline", type=float, default=0.0, help="Absolute UNIX deadline (overrides --hours)")
    ap.add_argument("--deadline-margin", type=float, default=600.0)
    return ap
