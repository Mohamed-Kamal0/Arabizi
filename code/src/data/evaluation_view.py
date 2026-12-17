"""Create a verified evaluation view sharing the cleaned training artifacts."""
import json
import os
import shutil
from pathlib import Path
import pyarrow.parquet as pq

from .dataset import verify_cleaned_dataset
from .cleaning import stream_csv_rows
from .normalization import source_doc_key, source_mode
from ..utils.io import atomic_write_json, sha256_file, sha256_json


def original_evaluation_view(cleaned, output, raw_csvs):
    cleaned, output = Path(cleaned), Path(output)
    verified = verify_cleaned_dataset(cleaned)
    keys = {}
    for split in ("val", "test"):
        path = cleaned / (split + ".parquet")
        keys[split] = {r["doc_hash"] for r in pq.read_table(path).to_pylist()} if path.exists() else set()
    rows = {"val": {}, "test": {}}
    for path in raw_csvs:
        for ident, source, target in stream_csv_rows(path, require_target=False):
            key = source_doc_key(source).hex()
            for split in rows:
                if key in keys[split]:
                    rows[split].setdefault(key, dict(ID=ident, doc_hash=key, Franco=source, Egyptian=target, mode=source_mode(source)))
    for split in rows:
        if set(rows[split]) != keys[split]:
            raise ValueError(f"Attach original CSVs covering every retained {split} document")
    if output.exists() and any(output.iterdir()):
        return output if verify_cleaned_dataset(output)["split_manifest"].get("parent_dataset_fingerprint") == verified["fingerprint"]["dataset_fingerprint"] else _conflict()
    output.mkdir(parents=True, exist_ok=True)
    for path in cleaned.iterdir():
        if path.is_file():
            try:
                os.link(path, output / path.name)
            except OSError:
                shutil.copy2(path, output / path.name)
    # Replace linked files atomically so the parent snapshot remains immutable.
    from .cleaning import PANEL_SCHEMA
    from ..utils.io import atomic_write_parquet
    for split, found in rows.items():
        if found:
            atomic_write_parquet(output / (split + ".parquet"), list(found.values()), schema=PANEL_SCHEMA)
    manifest = dict(verified["split_manifest"])
    manifest.update(evaluation_reference_policy="original_retained_documents",
                    parent_dataset_fingerprint=verified["fingerprint"]["dataset_fingerprint"])
    atomic_write_json(output / "split_manifest.json", manifest)
    fp = dict(verified["fingerprint"])
    fp["artifact_sha256"] = {name: sha256_file(output / name) for name in fp["artifact_sha256"]}
    fp["split_manifest_sha256"] = sha256_json(manifest)
    fp.pop("dataset_fingerprint")
    fp.pop("split_fingerprint")
    fp["dataset_fingerprint"] = sha256_json(fp)
    fp["split_fingerprint"] = sha256_json({k: fp["artifact_sha256"].get(k) for k in ("val.parquet","test.parquet")})
    atomic_write_json(output / "dataset_fingerprint.json", fp)
    verify_cleaned_dataset(output)
    return output


def _conflict():
    raise ValueError("Use an empty evaluation output directory")


def franco_finetune_view(cleaned, output, raw_paths):
    """Build the 09 data view from fingerprint-matched course CSVs."""
    import tempfile
    import pyarrow as pa
    from .cleaning import PANEL_SCHEMA
    from .normalization import is_valid_source_script, is_valid_target_script
    from ..evaluation.unseen import preprocess
    from ..utils.io import atomic_write_parquet

    cleaned, output = Path(cleaned), Path(output)
    verified = verify_cleaned_dataset(cleaned)
    fp = dict(verified["fingerprint"])
    policy = "original_franco_preprocessed_v3_all_unseen"
    if output.exists():
        saved = verify_cleaned_dataset(output)["split_manifest"]
        if (saved.get("parent_dataset_fingerprint") == fp["dataset_fingerprint"]
                and saved.get("evaluation_reference_policy") == policy):
            return output
        return _conflict()
    def eligible(source, target):
        return (is_valid_source_script(source) and source_mode(source) == "franco"
                and (not target or is_valid_target_script(target)))

    checked = {}
    hashes = {}
    for split in ("val", "test"):
        if not (cleaned / f"{split}.parquet").exists():
            continue
        origin = split if split in fp["raw_inputs"] else "train"
        digest = fp["raw_inputs"][origin]
        if digest in checked:
            continue
        print(f"Locating original {origin} CSV", flush=True)
        preferred = {"val.csv", "validation.csv"} if origin == "val" else {f"{origin}.csv", "dataset.csv"}
        candidates = sorted({Path(p) for p in raw_paths}, key=lambda p: p.name.lower() not in preferred)
        for path in candidates:
            if path not in hashes:
                print(f"Checking original CSV {path}", flush=True)
                hashes[path] = sha256_file(path)
            if hashes[path] == digest:
                checked[digest] = path
                break
        if digest not in checked:
            found = ", ".join(str(p) for p in candidates) or "(no CSVs discovered)"
            raise ValueError(f"Attach the original {origin} CSV used by Notebook 00 with SHA-256 {digest}. Searched {found}. Set ORIGINAL_CSV_PATHS for files with other names.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "view"
        dest.mkdir()
        counts = {}
        for path in cleaned.iterdir():
            if not path.is_file():
                continue
            if path.name.startswith("train") and path.suffix == ".parquet":
                print(f"Filtering {path.name}", flush=True)
                original = pq.ParquetFile(path)
                kept = 0
                with pq.ParquetWriter(dest / path.name, original.schema_arrow) as writer:
                    for batch in original.iter_batches(batch_size=8192):
                        keep = []
                        for s, t in zip(batch.column("Franco").to_pylist(), batch.column("Egyptian").to_pylist()):
                            keep.append(bool(t) and eligible(s, t))
                        kept += sum(keep)
                        writer.write_batch(batch.filter(pa.array(keep)))
                counts[path.name] = kept
                print(f"Retained {kept:,} pairs in {path.name}", flush=True)
            elif path.name not in ("val.parquet", "test.parquet", "dataset_fingerprint.json", "split_manifest.json"):
                try:
                    os.link(path, dest / path.name)
                except OSError:
                    shutil.copy2(path, dest / path.name)
        if not all(counts.get(name) for name in ("train.parquet", "train_gold.parquet")):
            raise ValueError("No eligible cleaned training pairs for a fine-tuning stage")
        for split in ("val", "test"):
            if not (cleaned / f"{split}.parquet").exists():
                continue
            origin = split if split in fp["raw_inputs"] else "train"
            digest = fp["raw_inputs"][origin]
            reserved = None if origin == split else set(pq.read_table(
                cleaned / f"{split}.parquet", columns=["doc_hash"]).column(0).to_pylist())
            panel = []
            originals = {}
            for ident, raw, target in stream_csv_rows(checked[digest], require_target=split == "val"):
                key = source_doc_key(raw).hex()
                if reserved is not None and key not in reserved:
                    continue
                source = preprocess(raw)
                if target and not eligible(source, target):
                    continue
                if not target and split == "val":
                    continue
                if split == "test" and target:
                    originals[key] = raw
                panel.append(dict(ID=ident, doc_hash=key, Franco=source, Egyptian=target, mode=source_mode(source)))
            if not panel:
                raise ValueError(f"No eligible {split} examples")
            if split == "test":
                if len(originals) < 2:
                    raise ValueError("The comparison requires at least two eligible labeled original test documents. Attach the Notebook 00 snapshot with a labeled held-out test split.")
                # Compare both checkpoints on every eligible labeled held-out document.
                # This panel also belongs to the regular test split; it is not independent.
                chosen = set(originals)
                unseen = [dict(ID=r["ID"], doc_hash=r["doc_hash"], Franco=originals[r["doc_hash"]],
                               input=r["Franco"], Egyptian=r["Egyptian"]) for r in panel if r["doc_hash"] in chosen]
                atomic_write_parquet(dest / "unseen.parquet", unseen)
                counts["unseen"] = len(unseen)
            counts[split] = len(panel)
            atomic_write_parquet(dest / f"{split}.parquet", panel, schema=PANEL_SCHEMA)
        if not counts.get("unseen"):
            raise ValueError("Attach a Notebook 00 snapshot with a labeled held-out test split")
        fp["artifact_sha256"] = dict(fp["artifact_sha256"], **{"unseen.parquet": ""})
        manifest = dict(verified["split_manifest"], evaluation_reference_policy=policy,
                        parent_dataset_fingerprint=fp["dataset_fingerprint"], franco_view_counts=counts)
        atomic_write_json(dest / "split_manifest.json", manifest)
        fp["artifact_sha256"] = {name: sha256_file(dest / name) for name in fp["artifact_sha256"]}
        fp["split_manifest_sha256"] = sha256_json(manifest)
        del fp["dataset_fingerprint"], fp["split_fingerprint"]
        fp["dataset_fingerprint"] = sha256_json(fp)
        fp["split_fingerprint"] = sha256_json({k: fp["artifact_sha256"].get(k) for k in ("val.parquet", "test.parquet")})
        atomic_write_json(dest / "dataset_fingerprint.json", fp)
        verify_cleaned_dataset(dest)
        dest.rename(output)
    return output
