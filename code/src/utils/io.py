"""Atomic file I/O, cryptographic fingerprints, configuration merging, and Kaggle dataset discovery."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.parquet as pq


def blake2b_64(text: str) -> bytes:
    """Deterministic 64-bit hash for grouping and sampling."""
    return hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return sha256_bytes(payload)


def atomic_write_text(path: Path | str, text: str) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(dest)
    return dest


def atomic_write_json(path: Path | str, data: Any, indent: Optional[int] = 2) -> Path:
    return atomic_write_text(path, json.dumps(data, ensure_ascii=False, indent=indent) + "\n")


def atomic_write_parquet(
    path: Path | str,
    records: Sequence[Dict[str, Any]],
    schema: Optional[pa.Schema] = None,
    compression: str = "zstd",
) -> Path:
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.partial.{os.getpid()}")
    table = pa.Table.from_pylist(list(records), schema=schema)
    pq.write_table(table, tmp, compression=compression)
    tmp.replace(dest)
    return dest


def deep_merge(base: Dict[str, Any], updates: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    if not updates:
        return out
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path: Path | str, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    return deep_merge(cfg, overrides)


def _find_matching_files(roots: Iterable[Path], names: Tuple[str, ...]) -> List[Path]:
    found = set()
    wanted = {n.lower() for n in names}
    for root in roots:
        if not root.exists():
            continue
        if root.is_file() and root.name.lower() in wanted:
            found.add(root.resolve())
            continue
        if root.is_dir():
            for p in root.rglob("*"):
                if p.is_file() and p.name.lower() in wanted:
                    found.add(p.resolve())
    return sorted(found)


def discover_kaggle_raw_dataset(
    explicit_csv: Optional[str | Path] = None,
    search_roots: Sequence[str | Path] = (
        "/kaggle/input/nlp-dataset-cmp27",
        "/kaggle/input",
        ".",
    ),
) -> Dict[str, Optional[Path]]:
    """Locate raw dataset.csv and optional official validation/test/template CSVs."""
    if explicit_csv:
        csv_path = Path(explicit_csv).expanduser().resolve()
        if not csv_path.is_file():
            raise FileNotFoundError(f"Explicit raw dataset CSV not found: {csv_path}")
        roots = [csv_path.parent]
    else:
        roots = [Path(r) for r in search_roots if Path(r).exists()]
        candidates = _find_matching_files(roots, ("dataset.csv", "train.csv"))
        if not candidates:
            raise FileNotFoundError(
                "Could not locate raw 'dataset.csv' (or 'train.csv').\n"
                "On Kaggle: attach dataset 'bedosaber77/nlp-dataset-cmp27' (expected under "
                "/kaggle/input/nlp-dataset-cmp27/) or pass --csv /path/to/dataset.csv."
            )
        if len(candidates) > 1:
            preferred = [p for p in candidates if "nlp-dataset-cmp27" in str(p).lower()]
            local = Path("dataset.csv").resolve()
            pool = preferred or candidates
            split_trains = [p for p in pool if p.name.lower() == "train.csv"
                            and p.parent.name.lower() == "data_splits"
                            and p.parent.parent / "dataset.csv" in pool]
            if len(split_trains) == 1 and set(pool) == {split_trains[0], split_trains[0].parent.parent / "dataset.csv"}:
                csv_path = split_trains[0]
            elif len(preferred) == 1:
                csv_path = preferred[0]
            elif local in candidates:
                csv_path = local
            else:
                raise ValueError(f"Multiple raw training files found: {candidates}. Set RAW_CSV_PATH.")
        else:
            csv_path = candidates[0]

    def partition(names):
        # Official splits belong to the selected raw dataset. Other mounts require explicit paths.
        found = [p for p in csv_path.parent.iterdir() if p.is_file() and p.name.lower() in names]
        if len(found) > 1:
            raise ValueError(f"Ambiguous evaluation files beside {csv_path}: {found}")
        return found

    val_matches = partition(("validation.csv", "val.csv", "dev.csv"))
    test_matches = partition(("test.csv",))
    template_matches = partition(("sample_submission.csv", "submission_template.csv"))

    return {
        "train_csv": csv_path,
        "val_csv": val_matches[0] if len(val_matches) == 1 else None,
        "test_csv": test_matches[0] if len(test_matches) == 1 else None,
        "template_csv": template_matches[0] if len(template_matches) == 1 else None,
    }


def discover_cleaned_dataset(
    explicit_dir: Optional[str | Path] = None,
    search_roots: Sequence[str | Path] = (
        "/kaggle/input/franco-arabic-cleaned-v1",
        "/kaggle/input",
        "/kaggle/working/cleaned_dataset",
        "/kaggle/working",
        "./cleaned_dataset",
    ),
) -> Path:
    """Locate the pre-cleaned dataset directory without ever rerunning data cleaning."""
    required = ("train.parquet", "val.parquet", "dataset_fingerprint.json", "split_manifest.json")

    def is_valid_dir(p: Path) -> bool:
        return p.is_dir() and all((p / f).is_file() for f in required)

    if explicit_dir:
        candidate = Path(explicit_dir).expanduser().resolve()
        if is_valid_dir(candidate):
            return candidate
        # Allow pointing to parent directory containing cleaned_dataset/
        nested = candidate / "cleaned_dataset"
        if is_valid_dir(nested):
            return nested.resolve()
        raise FileNotFoundError(
            f"Cleaned dataset directory is incomplete or missing required files {required}: {candidate}\n"
            "Run 00_Advanced_Data_Cleaning.ipynb once and attach its exported 'franco-arabic-cleaned-v1' dataset."
        )

    matches = set()
    for root_raw in search_roots:
        root = Path(root_raw)
        if not root.exists():
            continue
        if is_valid_dir(root):
            matches.add(root.resolve())
            continue
        if root.is_dir():
            for fp in root.rglob("dataset_fingerprint.json"):
                if is_valid_dir(fp.parent):
                    matches.add(fp.parent.resolve())

    ordered = sorted(matches)
    if not ordered:
        raise FileNotFoundError(
            "Pre-cleaned dataset not found!\n"
            "Training notebooks NEVER rerun expensive data cleaning automatically.\n"
            "How to fix on Kaggle:\n"
            "  1. Run 00_Advanced_Data_Cleaning.ipynb once to export /kaggle/working/cleaned_dataset/.\n"
            "  2. Save its Output as Kaggle dataset 'franco-arabic-cleaned-v1' (or attach the notebook output).\n"
            "  3. In this notebook, click 'Add Input' and attach 'franco-arabic-cleaned-v1'.\n"
            "  4. Or pass CLEANED_DATA_DIR / --data explicitly."
        )
    if len(ordered) > 1:
        # Prefer /kaggle/input/franco-arabic-cleaned-v1 if present, else /kaggle/working/cleaned_dataset
        for pref in ("franco-arabic-cleaned", "cleaned_dataset"):
            sub = [p for p in ordered if pref in str(p).lower()]
            if len(sub) == 1:
                return sub[0]
        raise ValueError(
            f"Multiple cleaned dataset snapshots found: {[str(p) for p in ordered]}.\n"
            "Set CLEANED_DATA_DIR (or --data) explicitly to guarantee identical splits across models."
        )
    return ordered[0]


def discover_saved_run(experiment_id, mode, current_dir):
    filename = "latest_checkpoint.pt" if mode == "resume" else "best_model.pt"
    if (Path(current_dir) / filename).is_file():
        return None
    candidates = [p.parent for p in Path("/kaggle/input").rglob(filename) if p.parent.name == experiment_id]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Attach the saved {experiment_id} run containing {filename}. Found {candidates}")
    return candidates[0]
