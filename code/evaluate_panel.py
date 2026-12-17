"""Evaluate checkpoint(s) on a fixed panel with the official metric (strip, corpus CER / WER)
and phonetic compliance diagnostics (Latin leakage, semantic-translation violations).

Restartable: predictions are appended shard by shard to <out>/predictions.partial.jsonl, so a crash
or CUDA OOM loses at most one shard; rerunning the same command continues. Decoding runs in this
process only, so run it in a fresh process after training (the notebooks do).

    python evaluate_panel.py --models best_model.pt --panel dev_franco --raw-csv /path/dataset.csv --out eval/dev_franco
    python evaluate_panel.py --models best_model.pt --csv configs/phonetic_probes.csv --out eval/probes
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.data.panels import build_panels
from src.evaluation.official import category_breakdown, official_metrics, phonetic_audit
from src.inference.pipeline import Transliterator

HERE = Path(__file__).resolve().parent


def load_rows(args) -> list:
    if args.panel:
        panel_dir = Path(args.panel_dir or Path(args.out).parent / "_panels")
        paths = build_panels(args.raw_csv, args.spec, panel_dir, names=[args.panel])
        return pq.read_table(paths[args.panel]).to_pylist()
    csv.field_size_limit(1 << 30)
    with open(args.csv, encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = {c.strip().casefold(): c for c in reader.fieldnames}
        return [{"ID": r[cols["id"]], "Franco": r[cols["franco"]], "Egyptian": r.get(cols.get("egyptian", ""), "")}
                for r in reader]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--panel", help="Panel name (dev_franco, test_locked_franco, dev, test_locked, ...)")
    src.add_argument("--csv", help="Labeled CSV with ID, Franco, Egyptian")
    ap.add_argument("--raw-csv", help="Original course dataset.csv (needed with --panel)")
    ap.add_argument("--spec", default=str(HERE / "configs" / "eval_panels.json"))
    ap.add_argument("--panel-dir", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=int(os.environ.get("FRANCO_EVAL_LIMIT", "0")),
                    help="Evaluate only the first N documents (smoke tests)")
    ap.add_argument("--shard", type=int, default=64, help="Documents per saved shard")
    ap.add_argument("--beam", type=int, default=None)
    ap.add_argument("--length-penalty", type=float, default=None)
    ap.add_argument("--phonetic-rerank-weight", type=float, default=None)
    ap.add_argument("--phonetic-stats", default=None, help="Optional phonetic_stats.json from 00 cleaning")
    ap.add_argument("--chunk", type=int, default=None, help="max_chunk_chars (default: checkpoint's)")
    ap.add_argument("--copy-arabic", type=int, choices=(0, 1), default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--weights", type=float, nargs="+", default=None)
    ap.add_argument("--amp", type=int, choices=(0, 1), default=None)
    ap.add_argument("--arabic-only", type=int, choices=(0, 1), default=None,
                    help="1 (default) never emits non-Arabic letters; 0 is for diagnostics only")
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    if args.panel and not args.raw_csv:
        ap.error("--panel needs --raw-csv")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args)
    if args.limit:
        rows = rows[: args.limit]
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    engine = Transliterator.load(
        args.models, device,
        phonetic_stats_path=args.phonetic_stats,
        beam_size=args.beam, length_penalty=args.length_penalty,
        phonetic_rerank_weight=args.phonetic_rerank_weight,
        max_chunk_chars=args.chunk, copy_arabic_lines=args.copy_arabic,
        batch_size=args.batch_size, use_amp=args.amp, arabic_only=args.arabic_only, weights=args.weights,
    )
    config = {"models": [str(m) for m in args.models], "panel": args.panel, "csv": args.csv, "n": len(rows),
              **engine.describe()}
    cfg_path = out / "eval_config.json"
    partial = out / "predictions.partial.jsonl"
    if cfg_path.is_file() and json.loads(cfg_path.read_text(encoding="utf-8")) != config:
        partial.unlink(missing_ok=True)
    cfg_path.write_text(json.dumps(config, indent=1, ensure_ascii=False), encoding="utf-8")

    done = {}
    if partial.is_file():
        for line in partial.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["ID"]] = rec["prediction"]
    todo = [r for r in rows if r["ID"] not in done]
    print(f"[eval] {len(rows)} documents, {len(done)} already predicted; {engine.describe()}", flush=True)
    t0 = time.time()
    with partial.open("a", encoding="utf-8") as fh:
        for i in range(0, len(todo), args.shard):
            chunk = todo[i:i + args.shard]
            preds = engine.translate([r["Franco"] for r in chunk])
            for r, p in zip(chunk, preds):
                done[r["ID"]] = p
                fh.write(json.dumps({"ID": r["ID"], "prediction": p}, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[eval] {len(done)}/{len(rows)} ({time.time() - t0:.0f}s)", flush=True)
            if device.type == "cuda":
                torch.cuda.empty_cache()

    srcs = [r["Franco"] for r in rows]
    preds = [done[r["ID"]] for r in rows]
    table = pa.table({"ID": [r["ID"] for r in rows], "Franco": srcs,
                      "Egyptian": [r["Egyptian"] for r in rows], "prediction": preds})
    pq.write_table(table, out / "predictions.parquet")
    audit = phonetic_audit(srcs, preds)
    result = {"config": config, "decode_seconds_this_run": round(time.time() - t0, 1), "phonetic_audit": audit}
    if all(r["Egyptian"] for r in rows):
        refs = [r["Egyptian"] for r in rows]
        result["official"] = official_metrics(refs, preds)
        result["categories"] = category_breakdown(srcs, refs, preds)
        print(
            f"[eval] CER {result['official']['CER']:.5f}  WER {result['official']['WER']:.5f}  "
            f"latin_docs={audit['latin_leakage_docs']}  sem_viol={audit['semantic_violation_tokens']}",
            flush=True,
        )
    (out / "metrics.json").write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
