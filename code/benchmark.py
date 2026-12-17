"""Evaluate the same documents with the same decoder for each retained checkpoint."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from src.inference.pipeline import Transliterator
from src.evaluation.official import official_metrics

ROOT = Path(__file__).resolve().parents[1]


def score(path, rows, batch):
    started = time.monotonic()
    engine = Transliterator.load(
        [path], beam_size=3, length_penalty=0.6, max_chunk_chars=240,
        pack_context=True, copy_arabic_lines=False, arabic_only=True,
        phonetic_rerank_weight=0.0, batch_size=batch, use_amp=False, context_rescore=False,
    )
    print(path.name, engine.device, len(rows), "documents", flush=True)
    pred = engine.translate([" ".join(source.split()) for _, source, _ in rows])
    scores = official_metrics([ref for _, _, ref in rows], pred)
    scores.update(model=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  parameters=sum(p.numel() for p in engine.models[0].parameters()),
                  source_vocab=engine.tokenizer.src_vocab_size,
                  target_vocab=engine.tokenizer.tgt_vocab_size,
                  elapsed_seconds=round(time.monotonic()-started, 2))
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="*", type=Path)
    parser.add_argument("--batch", type=int, default=28)
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/"benchmark")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    docs = json.loads((ROOT/"data"/"report_panel.json").read_text(encoding="utf-8"))
    if not docs or len({row[0] for row in docs}) != len(docs):
        raise ValueError("The reporting panel is empty or has duplicate IDs")
    args.out.mkdir(exist_ok=True, parents=True)
    original = sorted((ROOT/"experiments"/"models").glob("*.pt"))
    for model in args.models or [*original, ROOT/"models"/"best_model.pt"]:
        result = score(model, docs, args.batch)
        print(result, flush=True)
        (args.out/f"{model.stem}.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
