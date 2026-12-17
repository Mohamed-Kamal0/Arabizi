"""Match source distribution using the course training pairs. Only Franco is read from test."""
import csv
import json
import random
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np

from formats import CONVERSIONS
from src.data.normalization import normalize_source, basic_unicode_clean
from src.data.phonetic import skeleton_similarity

ROOT = Path(__file__).resolve().parent
LIMIT = 256
DTYPE = np.dtype([("src", "<u2", LIMIT), ("tgt", "<u2", LIMIT),
                  ("n", "<u2"), ("priority", "<f4"), ("matched", "u1")])
TERMS = re.compile("[a-z0-9']+")
STOP = re.compile(r"(?<=[.!?؟;؛]) +")
CLAUSE = re.compile(r"(?<=[,،:]) +")
LATIN = re.compile("[a-zA-Z]")
WEST = re.compile("[0-9]")
AR = re.compile("[ء-ي]")
AR_NUMBER = re.compile("[٠-٩]")
BAD = re.compile(r"""[^\u0600-\u06ff0-9 .!:'"();,?%»…–—-]""")
MARK = str.maketrans("،؛؟", ",;?")
SPLIT = re.compile(r"[,.!?;:]+(?= |$)")


def flat(s):
    return " ".join(s.split())


def documents(path):
    csv.field_size_limit(1 << 28)
    with Path(path).open(encoding="utf-8-sig", newline="") as fp:
        rows = csv.reader(fp)
        if next(rows) != ["ID", "Franco", "Egyptian"]:
            raise ValueError("Attach the original dataset.csv")
        yield from rows


def units(source, target):
    """Prefer sentence pairs. Resynchronise at the next full stop if clause counts differ."""
    a, b = STOP.split(source), STOP.split(target)
    if len(a) != len(b):
        return
    for s, t in zip(a, b):
        if max(len(s), len(t)) <= LIMIT - 2:
            yield s, t
        else:
            x, y = CLAUSE.split(s), CLAUSE.split(t)
            if len(x) == len(y):
                for u, v in zip(x, y):
                    yield (u, v) if max(len(u), len(v)) <= LIMIT - 2 else ("", "")
            else:
                yield "", ""


def passages(source, target, width):
    # Empty pairs and missing sections break context. Never truncate one side of a pair.
    a = b = ""
    for s, t in units(source, target):
        if not s or not t or max(len(a)+len(s), len(b)+len(t)) + 1 > width:
            if a and b:
                yield a, b
            a = b = ""
        if s and t and 0.45 < len(t) / len(s) < 1.55:
            a = (a+" "+s).strip()
            b = (b+" "+t).strip()
        else:
            if a and b:
                yield a, b
            a = b = ""
    if a and b:
        yield a, b


def lexicon(sources):
    cnt = Counter(w for s in sources for w in TERMS.findall(s.lower()) if len(w) >= 5)
    # Near-singletons are more informative than function words or memorised boilerplate.
    return {w: min(2.0, (len(w)-3)/3) / (1 + f/12)**0.5 for w, f in cnt.items() if f <= 90}


def build(raw, test, token, output, spec, *, smoke=False, deadline=float("inf")):
    output = Path(output)
    started = time.time()
    rng = random.Random(103)
    blocked = set().union(*spec.values())
    selection = (set(spec["dev_big"]) | set(spec["dev"])) - set(spec["test_locked"])
    bad_source = re.compile("[^"+re.escape("".join(sorted(set("".join(test.values())) | {" "})))+"]")
    test_docs = {s.lower() for s in test.values()}
    weights = lexicon(test.values())
    heldout, pool = [], []
    for i, (ident, s, t) in enumerate(documents(raw)):
        if i % 4000 == 0 and time.time() >= deadline:
            raise TimeoutError("Time limit while reading dataset.csv")
        if ident in blocked and ident not in selection:
            continue
        s = flat(s)
        if not s or bad_source.search(s) or not LATIN.search(s):
            continue
        if LATIN.search(t) or not AR.search(t):
            continue
        t = flat(t)
        if BAD.search(t) or not 0.58 < len(t)/len(s) < 1.16:
            continue
        if s.lower() in test_docs:
            continue
        native = not WEST.search(t)
        if ident in selection:
            if native:
                heldout.append((ident, s, t))
        elif native or rng.random() < 0.31:
            pool.append((ident, s, t, native))
        if smoke and len(pool) >= 150 and len(heldout) >= 4:
            break
    if not heldout or not pool:
        raise ValueError("No matched data. Check the original course CSV and evaluation IDs.")
    rng.shuffle(heldout)
    rng.shuffle(pool)
    # Source-only strata are deliberately kept disjoint from training by document and sentence.
    seen_docs = test_docs | {s.lower() for _, s, _ in heldout}
    protect = {part.lower() for _, s, _ in heldout for part in STOP.split(s) if len(part) >= 35}
    protect.update(part.lower() for text in test.values() for part in STOP.split(text) if len(part) >= 70)
    print(f"Scan {time.time()-started:.0f}s, {len(pool):,} candidates, {len(heldout)} development documents", flush=True)
    with (output/"dev.json").open("w", encoding="utf8") as f:
        json.dump(heldout, f, ensure_ascii=False)
    # Both experts retain the original checkpoint's vocabulary and numeric training convention.
    # Use one canonical digit representation in optimisation and apply the requested script on export.
    xmap = {ord(c): i for i, c in enumerate(token["src_tokens"]) if len(c) == 1}
    ymap = {ord(c): i for i, c in enumerate(token["tgt_tokens"]) if len(c) == 1}
    if max(*xmap.values(), *ymap.values()) >= 65535:
        raise ValueError("Expected the Stage 2 character tokenizer")
    def encode(text, table):
        return [1] + [table.get(ord(c), 3) for c in text] + [2]
    def write_pairs(stream, items, training):
        buf = np.zeros(1024, dtype=DTYPE)
        count = matched = docs = 0
        for i, (ident, s, t, native) in enumerate(items):
            if i % 128 == 0 and training:
                if time.time() >= deadline or (smoke and count >= 160):
                    break
                if i % 16384 == 0:
                    print(f"Packing {i:,}/{len(items):,} documents, {count:,} windows", flush=True)
            if training:
                key = s.lower()
                if ident in blocked or key in seen_docs:
                    continue
                seen_docs.add(key)
                if any(part.lower() in protect for part in STOP.split(s) if len(part) >= 35):
                    continue
            docs += 1
            width = rng.choice([132, 182, 224, 244]) if training else 200
            for a, b in passages(s, t, width):
                if len(a) < 24 or not 0.5 < len(b)/len(a) < 1.25:
                    continue
                if SPLIT.findall(a) != SPLIT.findall(b.translate(MARK)):
                    continue
                if training:
                    sim, reject = skeleton_similarity(a, b)
                    if reject or sim < 0.78:
                        continue
                x = encode(normalize_source(a, lowercase=token["lowercase_source"])[0], xmap)
                y = encode(basic_unicode_clean(b).translate(CONVERSIONS["western"]), ymap)
                n = max(len(x), len(y))
                if n > LIMIT or 3 in y or 3 in x:
                    continue
                hits = sum(weights.get(w, 0) for w in set(TERMS.findall(a.lower())) if len(w) >= 5)
                row = buf[count % len(buf)]
                row["src"][:len(x)] = x
                row["tgt"][:len(y)] = y
                row["n"] = n
                row["priority"] = 1 + min(4.0, 80*hits/max(75, len(a)))
                row["matched"] = native
                count += 1
                matched += native
                if count % len(buf) == 0:
                    buf.tofile(stream)
                    buf.fill(0)
        buf[:count % len(buf)].tofile(stream)
        return dict(docs=docs, windows=count, matched=matched)
    with (output/"validation.bin").open("wb") as f:
        val = write_pairs(f, [(k, s, t, True) for k, s, t in heldout], False)
    with (output/"train.bin").open("wb") as f:
        train = write_pairs(f, pool, True)
    if not val["windows"] or not train["matched"]:
        raise ValueError("No aligned windows. Verify time budget, dataset and character vocabulary.")
    stats = dict(train=train, validation=val, blocked_ids=len(blocked), test_words=len(weights),
                 seconds=round(time.time()-started, 2))
    (output/"dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)
    return stats
