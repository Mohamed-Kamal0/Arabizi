"""One-time data preparation from the original course dataset.csv (idempotent, cached).

Builds
  <out>/panels/<name>.parquet      fixed evaluation panels (IDs + hashes in configs/eval_panels.json)
                                   including clean Franco->Arabic panels: dev_franco, test_locked_franco
  <out>/segments/segments.parquet  (optional fallback when 00_Advanced_Data_Cleaning output is not
                                   attached) strictly phonetic Franco->Arabic raw segments with zero
                                   overlap against any evaluation panel or diagnostic probe.

    python prepare_data.py --raw-csv /kaggle/input/.../dataset.csv --out /kaggle/working/data --panels-only
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import pyarrow.parquet as pq

from src.data.faithful import build_faithful_segments, panel_line_keys
from src.data.panels import all_panel_ids, build_panels, load_panel_spec

HERE = Path(__file__).resolve().parent


def prepare(raw_csv: str, out: str, spec: str = str(HERE / "configs" / "eval_panels.json"),
            workers: int = 0, max_docs: int = 0, segments: bool = True) -> dict:
    out_dir = Path(out)
    t0 = time.time()
    paths = build_panels(raw_csv, spec, out_dir / "panels")
    print(f"[prepare] panels ready ({time.time() - t0:.0f}s): {', '.join(paths)}", flush=True)
    result = {"panels": {k: str(v) for k, v in paths.items()}}
    if segments:
        docs = []
        for name, p in paths.items():
            if not name.endswith("_franco"):
                docs += [(r["Franco"], r["Egyptian"]) for r in pq.read_table(p).to_pylist()]
        excluded = all_panel_ids(load_panel_spec(spec))
        keys = panel_line_keys(docs, include_probes=True)
        workers = workers or max(1, min(8, (os.cpu_count() or 2)))
        manifest = build_faithful_segments(raw_csv, out_dir / "segments", excluded, keys, workers=workers,
                                           max_docs=max_docs or None)
        print(f"[prepare] segments ready ({time.time() - t0:.0f}s): {json.dumps(manifest.get('kinds'))}", flush=True)
        result["segments"] = str(out_dir / "segments" / "segments.parquet")
        result["segments_manifest"] = manifest
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--spec", default=str(HERE / "configs" / "eval_panels.json"))
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--max-docs", type=int, default=0, help="Smoke tests only")
    ap.add_argument("--panels-only", action="store_true")
    args = ap.parse_args()
    prepare(args.raw_csv, args.out, args.spec, args.workers, args.max_docs, not args.panels_only)


if __name__ == "__main__":
    main()
