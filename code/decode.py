"""Beam decoding, context comparisons, and document-level validation."""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from formats import valid, CONVERSIONS
from src.data.phonetic import fast_edit_distance
from src.inference.pipeline import Transliterator


def score(rows, result, mode="indic"):
    c = CONVERSIONS[mode]
    refs = [r.strip() for _, _, r in rows]
    hyps = [result[i].strip().translate(c) for i, _, _ in rows]
    edits = [fast_edit_distance(a, b) for a, b in zip(refs, hyps)]
    words = sum(len(a.split()) for a in refs)
    chars = sum(map(len, refs))
    return {"CER": sum(edits)/chars, "WER": sum(fast_edit_distance(a.split(), b.split())
            for a, b in zip(refs, hyps))/words, "exact": edits.count(0)/len(rows),
            "edits": sum(edits), "chars": chars, "docs": len(rows)}


def comparison(rows, candidate, baseline, mode):
    table = CONVERSIONS[mode]
    delta = np.array([fast_edit_distance(ref, candidate[k].translate(table))
                      - fast_edit_distance(ref, baseline[k].translate(table)) for k, _, ref in rows])
    lengths = np.array([len(r) for _, _, r in rows])
    sample = np.random.default_rng(31).integers(len(rows), size=(1500, len(rows)))
    values = delta[sample].sum(1)/lengths[sample].sum(1)
    return dict(delta=float(delta.sum()/lengths.sum()), better=int((delta < 0).sum()),
                worse=int((delta > 0).sum()), probability_better=float((values < 0).mean()),
                interval_95=np.quantile(values, [.025, .975]).tolist())


def context_choice(engine, texts, primary, old):
    """Re-evaluate changed stretches with the new weights and surrounding words."""
    from src.inference.context_rescore import alternatives, apply_changes, log_scores
    canonical = CONVERSIONS["western"]
    a, b = [[p.translate(canonical) for p in group] for group in [primary, old]]
    pairs, changes = alternatives(texts, a, b)
    if not changes:
        return a
    batch = 64 if engine.settings.use_amp else 8
    while True:
        try:
            ll = log_scores(engine, pairs, batch)
            break
        except torch.cuda.OutOfMemoryError:
            if batch <= 2:
                raise
            batch //= 2
            torch.cuda.empty_cache()
    return apply_changes(a, changes, ll, margin=0.15)


def predict(base, sources, packed, beam, file, until, *, previous=None, batch_size=None, block=384):
    torch.set_num_threads(1)
    engine = Transliterator.load([base], beam_size=beam, pack_context=packed,
              length_penalty=0.6, max_chunk_chars=240, arabic_only=True,
              context_rescore=False, phonetic_rerank_weight=0.0, copy_arabic_lines=False)
    engine.settings.batch_size = batch_size or (96 if engine.settings.use_amp else 28)
    elapsed = 0.
    ids = list(sources)
    with Path(file).open("w", encoding="utf8") as stream:
        for pos in range(0, len(ids), block):
            if time.time() >= until:
                break
            keys = ids[pos:pos+block]
            texts = [sources[k] for k in keys]
            start = time.time()
            values = engine.translate(texts)
            # Recover individual empty or obviously truncated responses in full precision.
            retry = [i for i, (s, p) in enumerate(zip(texts, values))
                     if not valid(p) or (len(s) > 100 and not 0.46 < len(p)/len(s) < 1.32)]
            if retry:
                amp, pack = engine.settings.use_amp, engine.settings.pack_context
                engine.settings.use_amp, engine.settings.pack_context = False, not packed
                fixed = engine.translate([texts[i] for i in retry])
                engine.settings.use_amp, engine.settings.pack_context = amp, pack
                for i, v in zip(retry, fixed):
                    if valid(v):
                        values[i] = v
                    elif previous is not None:
                        values[i] = previous[keys[i]]
                    else:
                        raise ValueError(f"Invalid output on {keys[i]}")
            base_seconds = time.time()-start
            alt = values
            if previous is not None:
                alt = context_choice(engine, texts, values, [previous[k] for k in keys])
            elapsed += time.time()-start
            record = {"keys": keys, "pred": values, "seconds": time.time()-start,
                      "base_seconds": base_seconds, "chars": sum(map(len, texts))}
            if previous is not None:
                record["context"] = [r if valid(r) else p for p, r in zip(values, alt)]
            stream.write(json.dumps(record, ensure_ascii=False)+"\n")
            stream.flush()
            print(f"{Path(file).stem} {pos+len(keys)}/{len(ids)}, {elapsed:.1f}s", flush=True)


def gather(files):
    preds, ctx, rates, base_rates = {}, {}, [], []
    for path in files:
        if not path.exists():
            continue
        seconds = base = chars = 0
        with path.open(encoding="utf8") as f:
            for line in f:
                if not line.endswith("\n"):
                    break
                data = json.loads(line)
                preds.update(zip(data["keys"], data["pred"], strict=True))
                if "context" in data:
                    ctx.update(zip(data["keys"], data["context"], strict=True))
                seconds += data["seconds"]
                base += data["base_seconds"]
                chars += data["chars"]
        if chars:
            rates.append(seconds/chars)
            base_rates.append(base/chars)
    return preds, ctx, max(rates, default=math.inf), max(base_rates, default=math.inf)
