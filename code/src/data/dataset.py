"""Reusable cleaned dataset loader with fingerprint verification and dynamic token-bucket DDP batching."""
from __future__ import annotations

import json
import heapq
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import numpy as np
import torch
from torch.utils.data import Dataset

from ..utils.io import blake2b_64, sha256_file, sha256_json
from .augmentation import FrancoAugmenter
from .tokenizer import CharacterTokenizer, PAD_ID


def verify_cleaned_dataset(data_dir: Path | str, strict_hashes: bool = True) -> Dict[str, Any]:
    """Verify required files and cryptographic fingerprints of the reusable cleaned dataset."""
    root = Path(data_dir).resolve()
    fp_path = root / "dataset_fingerprint.json"
    sm_path = root / "split_manifest.json"
    if not fp_path.is_file() or not sm_path.is_file():
        raise FileNotFoundError(
            f"Missing dataset_fingerprint.json or split_manifest.json in {root}. "
            "Run 00_Advanced_Data_Cleaning.ipynb once and attach the exported cleaned dataset."
        )
    fp = json.loads(fp_path.read_text(encoding="utf-8"))
    sm = json.loads(sm_path.read_text(encoding="utf-8"))
    identity = {k: v for k, v in fp.items() if k not in ("dataset_fingerprint", "split_fingerprint")}
    if sha256_json(identity) != fp.get("dataset_fingerprint") or sha256_json(sm) != fp.get("split_manifest_sha256"):
        raise ValueError("Dataset identity or split manifest checksum mismatch")
    if str(fp.get("fingerprint_version")).startswith("3."):
        expected_split = sha256_json({k: fp["artifact_sha256"].get(k) for k in ("val.parquet", "test.parquet")})
        if expected_split != fp.get("split_fingerprint"):
            raise ValueError("Split fingerprint mismatch")
    if not sm.get("leakage_verified_zero_overlap", False):
        raise ValueError(f"Split manifest in {root} did not pass zero-overlap leakage verification!")
    if strict_hashes:
        for fname, expected in fp.get("artifact_sha256", {}).items():
            fpath = root / fname
            if not fpath.is_file():
                raise FileNotFoundError(f"Expected cleaned artifact missing from {root}: {fname}")
            actual = sha256_file(fpath)
            if actual != expected:
                raise ValueError(f"Checksum mismatch for {fpath}: expected {expected[:12]}, got {actual[:12]}")
    return {"fingerprint": fp, "split_manifest": sm}


class ArrowTrainingRows(Sequence):
    """Columnar backing for uncapped runs. Materialize Python strings only for the current batch."""
    def __init__(self, files, weighted):
        columns = ["ID", "Franco", "Egyptian", "mode", "tier", "quality_score", "sample_weight"]
        self.table = pa.concat_tables([pq.read_table(f, columns=columns) for f in files])
        self.weighted = weighted
        self.lengths = pc.max_element_wise(pc.utf8_length(self.table["Franco"]),
                                           pc.utf8_length(self.table["Egyptian"])).to_numpy()
        self.scores = self.table["quality_score"].to_numpy()

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        if not 0 <= index < len(self):
            raise IndexError(index)
        row = self.table.slice(index, 1).to_pylist()[0]
        return {"ID": row["ID"], "source": row["Franco"], "target": row["Egyptian"], "mode": row["mode"],
                "tier": row["tier"], "quality_score": row["quality_score"],
                "weight": row["sample_weight"] if self.weighted else 1.0}

    def __iter__(self):
        for batch in self.table.to_batches(max_chunksize=8192):
            for i, s, t, mode, tier, q, w in zip(*(c.to_pylist() for c in batch.columns)):
                yield {"ID": i, "source": s, "target": t, "mode": mode, "tier": tier,
                       "quality_score": q, "weight": w if self.weighted else 1.0}


def load_training_rows(
    data_dir: Path | str,
    variant: str = "gold_silver",
    *,
    max_rows: Optional[int] = None,
    seed: int = 42,
    use_confidence_weights: bool = False,
) -> List[Dict[str, Any]]:
    """Load training rows from pre-cleaned Parquet files without rerunning cleaning.

    Supported variants:
      - 'basic':        train_basic.parquet
      - 'gold':         train_gold.parquet
      - 'silver':       train_silver.parquet
      - 'gold_silver':  train.parquet (recommended default)
      - 'all_weighted': train.parquet + train_bronze.parquet (confidence-weighted)
    """
    root = Path(data_dir).resolve()
    files: List[Path]
    if variant == "basic":
        files = [root / "train_basic.parquet"]
    elif variant == "gold":
        files = [root / "train_gold.parquet"]
    elif variant == "silver":
        files = [root / "train_silver.parquet"]
    elif variant in ("gold_silver", "default", "advanced"):
        files = [root / "train.parquet"]
    elif variant in ("all_weighted", "all"):
        files = [root / "train.parquet"]
        bronze = root / "train_bronze.parquet"
        if bronze.is_file():
            files.append(bronze)
    else:
        raise ValueError(f"Unknown training variant {variant!r}. Choose from basic, gold, silver, gold_silver, all_weighted.")

    def iter_rows():
        cols = ["ID", "Franco", "Egyptian", "mode", "tier", "quality_score", "sample_weight"]
        for fp in files:
            if not fp.is_file():
                raise FileNotFoundError(f"Expected cleaned training file missing: {fp}")
            for batch in pq.ParquetFile(fp).iter_batches(batch_size=8192, columns=cols):
                for ident, src, tgt, mode, tier, score, weight in zip(*(c.to_pylist() for c in batch.columns)):
                    yield {"ID": ident, "source": src, "target": tgt, "mode": mode, "tier": tier,
                           "quality_score": score, "weight": weight if use_confidence_weights or variant == "all_weighted" else 1.0}

    if max_rows and max_rows > 0:
        rows = heapq.nsmallest(max_rows, iter_rows(), key=lambda r: blake2b_64(f"{seed}|{r['ID']}|{r['source'][:64]}"))
    else:
        rows = ArrowTrainingRows(files, use_confidence_weights or variant == "all_weighted")
    if not rows:
        raise ValueError(f"Training variant {variant!r} in {root} contains 0 rows.")
    return rows


def load_eval_panel(data_dir: Path | str, split: str = "val", max_rows: Optional[int] = None) -> List[Dict[str, Any]]:
    """Load frozen verbatim held-out validation or test panel."""
    root = Path(data_dir).resolve()
    path = root / f"{split}.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation panel missing: {path}")
    rows = pq.read_table(path).to_pylist()
    if max_rows is not None and 0 < max_rows < len(rows):
        rows = rows[:max_rows]
    return rows


class TransliterationDataset(Dataset):
    """PyTorch Dataset returning encoded source/target sequences, features, and sample weights."""

    def __init__(
        self,
        rows: Sequence[Dict[str, Any]],
        tokenizer: CharacterTokenizer,
        *,
        augmenter: Optional[FrancoAugmenter] = None,
        seed: int = 42,
        epoch: int = 0,
        max_src_len: int = 320,
        max_tgt_len: int = 350,
    ) -> None:
        self.rows = rows
        self.tokenizer = tokenizer
        self.augmenter = augmenter
        self.seed = seed
        self.epoch = epoch
        self.max_src_len = max_src_len
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int], List[int], List[int], float]:
        is_dummy = idx < 0
        real_idx = abs(idx) - 1 if is_dummy else idx
        row = self.rows[real_idx]
        src = row["source"]
        if self.augmenter is not None and not is_dummy:
            rng = random.Random(f"{self.seed}:{self.epoch}:{real_idx}")
            src = self.augmenter.augment(src, rng)
        src_ids, boundaries, groups = self.tokenizer.encode_source(src, max_len=self.max_src_len)
        tgt_ids = self.tokenizer.encode_target(row["target"], max_len=self.max_tgt_len)
        weight = 0.0 if is_dummy else float(row["weight"])
        return src_ids, boundaries, groups, tgt_ids, weight


def collate_transliteration(
    batch: Sequence[Tuple[List[int], List[int], List[int], List[int], float]]
) -> Dict[str, torch.Tensor]:
    src_ids, boundaries, groups, tgt_ids, weights = zip(*batch)
    def padded_tensor(rows, pad_id):
        width = max(map(len, rows))
        return torch.tensor([row + [pad_id] * (width - len(row)) for row in rows], dtype=torch.long)

    src_t = padded_tensor(src_ids, PAD_ID)
    bnd_t = padded_tensor(boundaries, 0)
    grp_t = padded_tensor(groups, 0)
    tgt_t = padded_tensor(tgt_ids, PAD_ID)
    w_t = torch.tensor(weights, dtype=torch.float32)
    return {
        "src_ids": src_t,
        "src_boundaries": bnd_t,
        "src_word_groups": grp_t,
        "tgt_ids": tgt_t,
        "weights": w_t,
    }


def build_token_bucket_batches(
    rows: Sequence[Dict[str, Any]],
    *,
    max_batch_size: int = 64,
    max_tokens: int = 8192,
    seed: int = 42,
    epoch: int = 0,
    world_size: int = 1,
    curriculum_min_score: float = 0.0,
) -> List[List[int]]:
    """Build length-bucketed, token-capped batches padded to a multiple of world_size for deadlock-free DDP."""
    rng = random.Random(seed + epoch * 997)
    if isinstance(rows, ArrowTrainingRows):
        indices = np.flatnonzero(rows.scores >= curriculum_min_score).tolist()
        lengths = rows.lengths
    else:
        indices = [i for i, r in enumerate(rows) if r["quality_score"] >= curriculum_min_score]
        lengths = [max(len(r["source"]), len(r["target"])) for r in rows]
    if not indices:
        indices = list(range(len(rows)))
    rng.shuffle(indices)

    batches: List[List[int]] = []
    mega_size = max(512, max_batch_size * 16)
    for start in range(0, len(indices), mega_size):
        chunk = indices[start : start + mega_size]
        chunk.sort(key=lengths.__getitem__)
        cur_batch: List[int] = []
        cur_max_len = 0
        for idx in chunk:
            seq_len = int(lengths[idx]) + 2
            new_max = max(cur_max_len, seq_len)
            if cur_batch and (
                len(cur_batch) >= max_batch_size or new_max * (len(cur_batch) + 1) > max_tokens
            ):
                batches.append(cur_batch)
                cur_batch = [idx]
                cur_max_len = seq_len
            else:
                cur_batch.append(idx)
                cur_max_len = new_max
        if cur_batch:
            batches.append(cur_batch)

    rng.shuffle(batches)
    # Pad batch count to exact multiple of world_size using zero-weight dummy batch (-idx - 1)
    if world_size > 1 and batches:
        rem = len(batches) % world_size
        if rem:
            dummy_idx = -batches[0][0] - 1
            for _ in range(world_size - rem):
                batches.append([dummy_idx])
    return batches
