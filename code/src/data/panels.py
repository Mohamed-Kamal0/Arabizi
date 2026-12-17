"""Fixed held-out evaluation panels rebuilt from the original course CSV by document ID.

configs/eval_panels.json stores, for every base panel, the document IDs and a hash of each
(Franco, Egyptian) pair so a different CSV version is detected instead of silently
changing the evaluation.

Primary TA-aligned panels (Franco -> Egyptian Arabic, unmodified raw references, zero Latin in target)
------------------------------------------------------------------------------------------------------
dev_franco
    Clean, line-aligned, strictly Franco -> Arabic subset of ``dev`` (227 docs, ~364k chars):
    no Arabic letters in source, no Latin letters in reference, aligned line counts, raw text untouched.
test_locked_franco
    Clean, line-aligned, strictly Franco -> Arabic subset of ``test_locked`` (555 docs, ~898k chars).
    Locked for final reporting only; never tune or select models on it.

Full raw panels (retained for transparency / diagnostics)
---------------------------------------------------------
dev, dev_big, test_locked
    Random documents from the validation pool of the earlier Kaggle runs (never trained on by Models 1-3).
ar_dev, ar_test_locked
    Legacy diagnostic panels of Arabic-script source documents from dataset.csv (NOT used for selection,
    because the TA hidden test is Franco -> Arabic only).
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

csv.field_size_limit(1 << 30)

PANEL_SCHEMA = pa.schema([("ID", pa.string()), ("Franco", pa.string()), ("Egyptian", pa.string())])
SELECTION_PANELS = ("dev_franco",)
LOCKED_PANELS = ("test_locked_franco",)

DERIVED_FRANCO_PANELS = {
    "dev_franco": "dev",
    "dev_big_franco": "dev_big",
    "test_locked_franco": "test_locked",
}

_AR_LETTER_RX = re.compile(r"[\u0621-\u063A\u0641-\u064A\u066E\u066F\u0671-\u06D3\u06FA-\u06FC]")
_LATIN_LETTER_RX = re.compile(r"[A-Za-z]")


def is_clean_franco_arabic_doc(source: str, target: str) -> bool:
    """True when a raw document is a clean, line-aligned Franco -> Arabic pair.

    Excludes corpus noise that does not belong to the TA Franco-to-Arabic phonetic task:
    Arabic-script source text, Latin letters kept verbatim in the Arabic reference, and
    truncated/line-mismatched documents. Does NOT modify source or reference text.
    """
    s = (source or "").strip()
    t = (target or "").strip()
    if not s or not t:
        return False
    if _AR_LETTER_RX.search(s):
        return False
    if _LATIN_LETTER_RX.search(t):
        return False
    sl = [ln.strip() for ln in s.splitlines() if ln.strip()]
    tl = [ln.strip() for ln in t.splitlines() if ln.strip()]
    return bool(sl) and len(sl) == len(tl)


def pair_hash(franco: str, egyptian: str) -> str:
    return hashlib.blake2b((franco + "\0" + egyptian).encode("utf-8"), digest_size=8).hexdigest()


def load_panel_spec(path: Path | str) -> Dict[str, Dict[str, str]]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["panels"]


def all_panel_ids(spec: Dict[str, Dict[str, str]]) -> set:
    return {i for panel in spec.values() for i in panel}


def _write_panel_parquet(path: Path, rows: List[Dict[str, str]]) -> None:
    tmp = path.with_suffix(".partial.parquet")
    pq.write_table(pa.Table.from_pylist(rows, schema=PANEL_SCHEMA), tmp)
    tmp.replace(path)


def build_panels(raw_csv: Path | str, spec_path: Path | str, out_dir: Path | str,
                 names: Optional[Iterable[str]] = None, verify: bool = True) -> Dict[str, Path]:
    """Single pass over the raw CSV; writes <out_dir>/<panel>.parquet (idempotent).

    Supports both base panels in ``eval_panels.json`` and derived clean Franco-only panels
    (``dev_franco``, ``dev_big_franco``, ``test_locked_franco``).
    """
    spec = load_panel_spec(spec_path)
    if names is None:
        requested = list(spec.keys()) + [d for d, b in DERIVED_FRANCO_PANELS.items() if b in spec]
    else:
        requested = list(names)

    base_needed: List[str] = []
    derived_requested: List[str] = []
    for n in requested:
        if n in DERIVED_FRANCO_PANELS:
            derived_requested.append(n)
            base = DERIVED_FRANCO_PANELS[n]
            if base not in spec:
                raise KeyError(f"Base panel {base!r} for derived panel {n!r} not in {spec_path}")
            if base not in base_needed:
                base_needed.append(base)
        else:
            if n not in spec:
                raise KeyError(f"Unknown panel {n!r}; available: {sorted(list(spec) + list(DERIVED_FRANCO_PANELS))}")
            if n not in base_needed:
                base_needed.append(n)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    base_paths = {n: out / f"{n}.parquet" for n in base_needed}
    todo = [n for n in base_needed if not base_paths[n].is_file()]
    if todo:
        wanted: Dict[str, str] = {}
        for n in todo:
            for ident in spec[n]:
                wanted[ident] = n
        rows: Dict[str, List[Dict[str, str]]] = {n: [] for n in todo}
        with open(raw_csv, encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header = [h.strip().casefold() for h in next(reader)]
            i_id, i_src, i_tgt = header.index("id"), header.index("franco"), header.index("egyptian")
            for row in reader:
                name = wanted.get(row[i_id])
                if name is None:
                    continue
                rec = {"ID": row[i_id], "Franco": row[i_src], "Egyptian": row[i_tgt]}
                if verify and pair_hash(rec["Franco"], rec["Egyptian"]) != spec[name][rec["ID"]]:
                    raise ValueError(
                        f"Document {rec['ID']} differs from the panel specification: attach the original dataset.csv"
                    )
                rows[name].append(rec)
        for n in todo:
            if len(rows[n]) != len(spec[n]):
                raise ValueError(f"Panel {n}: found {len(rows[n])} of {len(spec[n])} documents in {raw_csv}")
            rows[n].sort(key=lambda r: int(r["ID"]) if r["ID"].isdigit() else r["ID"])
            _write_panel_parquet(base_paths[n], rows[n])

    # Build any requested derived Franco-only panels deterministically from their verified base panels
    for dname in derived_requested:
        dpath = out / f"{dname}.parquet"
        if not dpath.is_file():
            base_rows = read_panel(base_paths[DERIVED_FRANCO_PANELS[dname]])
            clean_rows = [r for r in base_rows if is_clean_franco_arabic_doc(r["Franco"], r["Egyptian"])]
            _write_panel_parquet(dpath, clean_rows)

    return {n: out / f"{n}.parquet" for n in requested}


def read_panel(path: Path | str) -> List[Dict[str, str]]:
    return pq.read_table(path).to_pylist()
