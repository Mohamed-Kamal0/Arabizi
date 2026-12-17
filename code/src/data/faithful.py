"""Strictly phonetic Franco-to-Arabic segment extraction from the original course CSV.

Primary training should reuse the output of ``00_Advanced_Data_Cleaning.ipynb`` directly
(which preserves both normalized ``Franco/Egyptian`` and original ``raw_source/raw_target``
columns with multi-signal out-of-fold phonetic scores).

When ``00_Advanced_Data_Cleaning`` output is not attached, this module provides a fast,
strictly-phonetic Franco-to-Arabic fallback extractor:
  * Pure Franco sources only (rejects Arabic-script sources and mixed-script contamination).
  * Pure Arabic-script targets only (NEVER copies Latin words verbatim into targets).
  * Rejects semantic English-to-Arabic translations (e.g., ``book -> كتاب``,
    ``meeting -> اجتماع``, ``computer -> حاسوب``, ``share -> شارك``), enforcing phonetic
    transliteration (``book -> بوك``).
  * Rejects URLs, HTML/markup spam, garbled LLM Franco, academic citations, numeric mismatches,
    and non-phonetic alignments while keeping raw unnormalized Arabic reference orthography.
  * Excludes every evaluation-panel document ID, every long line occurring in any evaluation
    panel, and every diagnostic phonetic probe.

Output columns: ID, source, target, kind, quality
  kind = franco (default strict mode)
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

from .normalization import (
    EMAIL_RX,
    HTML_TAG_RX,
    URL_RX,
    is_academic_citation,
    is_markup_or_spam,
    is_valid_source_script,
    is_valid_target_script,
    numbers_match,
)
from .phonetic import align_words_fast, segment_document_pair, skeleton_similarity, tokenize_for_alignment
from .probes import ALL_PROBES
from .semantic import detect_semantic_translation

csv.field_size_limit(1 << 30)

AR_LETTER_RX = re.compile(r"[ء-غف-يٱ-ۓ]")
LATIN_RX = re.compile(r"[A-Za-z]")
NORM_KEY_RX = re.compile(r"[\W_]+", re.UNICODE)

SEGMENT_SCHEMA = pa.schema([
    ("ID", pa.string()),
    ("source", pa.string()),
    ("target", pa.string()),
    ("kind", pa.string()),
    ("quality", pa.float32()),
])


def _key(text: str) -> bytes:
    canon = NORM_KEY_RX.sub("", text.casefold())
    return hashlib.blake2b(canon.encode("utf-8"), digest_size=8).digest()


def panel_line_keys(documents: Iterable[Tuple[str, str]], min_chars: int = 25,
                    include_probes: bool = True) -> Set[bytes]:
    """Hash every reasonably long source/target line of held-out panels (+ diagnostic probes)."""
    keys: Set[bytes] = set()
    for source, target in documents:
        for text in (source, target):
            for line in text.splitlines():
                line = line.strip()
                if len(line) >= min_chars:
                    keys.add(_key(line))
    if include_probes:
        for probe_src, _, _ in ALL_PROBES:
            if len(probe_src.strip()) >= 8:
                keys.add(_key(probe_src.strip()))
    return keys


def arabic_ratio(text: str) -> float:
    letters = sum(ch.isalpha() for ch in text)
    if not letters:
        return 0.0
    return len(AR_LETTER_RX.findall(text)) / letters


def score_pair(source: str, target: str) -> Optional[Tuple[str, float]]:
    """Return ('franco', quality) for a strictly phonetic Franco->Arabic pair, or None if rejected."""
    if not source or not target:
        return None
    # Strictly Franco -> Arabic only: zero Arabic letters in source, zero Latin letters in target.
    if AR_LETTER_RX.search(source):
        return None
    if not is_valid_source_script(source):
        return None
    if LATIN_RX.search(target) or not is_valid_target_script(target, max_latin_ratio=0.0):
        return None
    if is_markup_or_spam(source) or is_academic_citation(source):
        return None
    if URL_RX.search(target) or EMAIL_RX.search(target) or HTML_TAG_RX.search(target):
        return None
    if not numbers_match(source, target):
        return None

    n_src = sum(c.isalnum() for c in source)
    n_tgt = sum(c.isalnum() for c in target)
    if n_src < 2 or n_tgt < 1:
        return None
    ratio = n_tgt / n_src
    if not 0.35 <= ratio <= 1.60:
        return None

    sim, reason = skeleton_similarity(source, target)
    if reason is not None:
        return None

    # Reject semantic English-to-Arabic translations (e.g. book -> كتاب, meeting -> اجتماع)
    xs, spans = tokenize_for_alignment(source, target)
    ys = [m.group() for m in spans]
    if not xs or not ys:
        return None
    if max(len(xs), len(ys)) >= 4:
        wratio = len(ys) / max(len(xs), 1)
        if wratio < 0.55 or wratio > 1.65:
            return None
    alignment = align_words_fast(xs, ys)
    if not alignment:
        return None
    if detect_semantic_translation(xs, ys, alignment)["is_semantic"]:
        return None
    return "franco", float(sim)


def extract_document_segments(ident: str, source: str, target: str, max_len: int = 400) -> List[Dict[str, object]]:
    source = source.replace("\r\n", "\n").replace("\r", "\n")
    target = target.replace("\r\n", "\n").replace("\r", "\n")
    out: List[Dict[str, object]] = []
    try:
        pairs = segment_document_pair(source, target, max_len=max_len)
    except Exception:
        return out
    for s, t in pairs:
        s, t = s.strip(), t.strip()
        if not s or not t or len(s) > max_len or len(t) > max_len:
            continue
        scored = score_pair(s, t)
        if scored is None:
            continue
        out.append({"ID": ident, "source": s, "target": t, "kind": scored[0], "quality": scored[1]})
    return out


def stream_raw_csv(path: Path | str) -> Iterator[Tuple[str, str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        cols = {name.strip().casefold(): i for i, name in enumerate(header)}
        i_id = cols.get("id", 0)
        i_src = cols.get("franco", 1)
        i_tgt = cols.get("egyptian", 2)
        for row in reader:
            if len(row) <= max(i_id, i_src, i_tgt):
                continue
            yield row[i_id], row[i_src], row[i_tgt]


def _work(batch: Sequence[Tuple[str, str, str]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for ident, s, t in batch:
        out.extend(extract_document_segments(ident, s, t))
    return out


def build_faithful_segments(
    raw_csv: Path | str,
    output_dir: Path | str,
    excluded_ids: Set[str],
    panel_keys: Set[bytes],
    *,
    workers: int = 4,
    batch_docs: int = 2000,
    max_docs: Optional[int] = None,
    dedup_max: int = 2,
) -> Dict[str, object]:
    """Extract, filter, deduplicate and shard strictly phonetic Franco->Arabic segments."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("complete") and manifest.get("policy") == "strict_franco_phonetic_v2":
            return manifest
    counts: Dict[str, int] = {"docs": 0, "excluded_docs": 0, "segments": 0, "dedup_dropped": 0, "panel_overlap_dropped": 0}
    kinds: Dict[str, int] = {}
    seen: Dict[bytes, int] = {}
    writer = pq.ParquetWriter(out / "segments.partial.parquet", SEGMENT_SCHEMA, compression="zstd")

    def batches() -> Iterator[List[Tuple[str, str, str]]]:
        buf: List[Tuple[str, str, str]] = []
        for n, (ident, s, t) in enumerate(stream_raw_csv(raw_csv)):
            if max_docs and n >= max_docs:
                break
            counts["docs"] += 1
            if ident in excluded_ids:
                counts["excluded_docs"] += 1
                continue
            buf.append((ident, s, t))
            if len(buf) >= batch_docs:
                yield buf
                buf = []
        if buf:
            yield buf

    def consume(rows: List[Dict[str, object]]) -> None:
        kept = []
        for r in rows:
            s, t = str(r["source"]), str(r["target"])
            if (len(s) >= 8 and _key(s) in panel_keys) or (len(t) >= 25 and _key(t) in panel_keys):
                counts["panel_overlap_dropped"] += 1
                continue
            h = hashlib.blake2b((s + "\0" + t).encode("utf-8"), digest_size=8).digest()
            c = seen.get(h, 0)
            if c >= dedup_max:
                counts["dedup_dropped"] += 1
                continue
            seen[h] = c + 1
            kept.append(r)
            kinds[str(r["kind"])] = kinds.get(str(r["kind"]), 0) + 1
        if kept:
            writer.write_table(pa.Table.from_pylist(kept, schema=SEGMENT_SCHEMA))
            counts["segments"] += len(kept)

    try:
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                pending = []
                for b in batches():
                    pending.append(pool.submit(_work, b))
                    if len(pending) >= workers * 2:
                        consume(pending.pop(0).result())
                for f in pending:
                    consume(f.result())
        else:
            for b in batches():
                consume(_work(b))
    finally:
        writer.close()
    os.replace(out / "segments.partial.parquet", out / "segments.parquet")
    manifest = {
        "complete": True,
        "policy": "strict_franco_phonetic_v2",
        "counts": counts,
        "kinds": kinds,
        "raw_csv": str(raw_csv),
        "excluded_ids": len(excluded_ids),
        "panel_keys": len(panel_keys),
        "dedup_max": dedup_max,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
