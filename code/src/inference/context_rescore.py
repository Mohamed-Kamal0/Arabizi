"""Re-evaluate local disagreements under wider contexts using the same trained model.

No targets are used here. Align source and prediction at punctuation marks and compare
whole candidate log probabilities by teacher forcing. This avoids running a second
autoregressive ensemble for all characters.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Sequence

import torch
from rapidfuzz.distance import Levenshtein
from torch.nn.utils.rnn import pad_sequence

from .decoder import _prepare_src_tensors, non_arabic_letter_ids
from ..data.tokenizer import PAD_ID, UNK_ID, BOS_ID

_PUNCT = re.compile(r'[.!?;,:،؛؟]+(?=\s)')
_ASCII = str.maketrans("،؛؟", ",;?")


def anchors(source: str, target: str) -> list[tuple[int, int]]:
    """Monotone (source, target) cuts after shared phrase boundaries."""
    left, right = [list(_PUNCT.finditer(s)) for s in (source, target)]
    a, b = [[m.group()[-1].translate(_ASCII) for m in ms] for ms in (left, right)]
    boundaries = [(0, 0)]
    for op, i, end, j, _ in Levenshtein.opcodes(a, b):
        if op != "equal":
            continue
        for k in range(end - i):
            x, y = left[i+k].end(), right[j+k].end()
            if abs(x * len(target) / max(len(source), 1) - y) < 90:
                boundaries.append((x, y))
    boundaries.append((len(source), len(target)))
    return boundaries


def windows(cuts, i, j):
    """Keep an edit away from context edges where possible."""
    candidates = []
    for left, (s, t) in enumerate(cuts):
        if t > i:
            break
        if i - t > 270:
            continue
        for u, v in cuts[left+1:]:
            if u - s > 284 or v - t > 270:
                break
            if v < j or not (0.55 <= (v-t) / (u-s) <= 1.23):
                continue
            imbalance = max(0, 32 - min(i-t, v-j)) if s and v != cuts[-1][1] else 0
            candidates.append((s, u, t, v, imbalance))
    used = set()
    for size in (175, 98, 252):
        if candidates:
            s, u, t, v, _ = min(candidates, key=lambda c: abs(c[1]-c[0]-size) + c[4]*2)
            if (s, u) not in used:
                used.add((s, u))
                yield s, u, t, v


@dataclass
class Change:
    doc: int
    start: int
    end: int
    text: str
    comparisons: list[tuple[int, int]]


def alternatives(sources: Sequence[str], base: Sequence[str], other: Sequence[str]):
    pairs, changes = {}, []

    def index(s, t):
        return pairs.setdefault((s.strip(), t.strip()), len(pairs))

    for d, (src, a, b) in enumerate(zip(sources, base, other, strict=True)):
        if a == b:
            continue
        cuts = anchors(src, a)
        spans = []
        for op, i, j, k, l in Levenshtein.opcodes(a, b):
            if op == "equal":
                continue
            if spans and i - spans[-1][1] < 5:
                i, _, k, _ = spans.pop()
            spans.append((i, j, k, l))
        for i, j, k, l in spans:
            if max(j-i, l-k) > 36:
                continue
            comparisons = []
            for s, u, t, v in windows(cuts, i, j):
                ref, hyp = a[t:v], a[t:i]+b[k:l]+a[j:v]
                if ref.strip() and hyp.strip() and ref.strip() != hyp.strip():
                    comparisons.append((index(src[s:u], ref), index(src[s:u], hyp)))
            if comparisons:
                changes.append(Change(d, i, j, b[k:l], comparisons))
    return list(pairs), changes


@torch.inference_mode()
def log_scores(engine, pairs: list[tuple[str, str]], batch_size=32):
    """Return length-unnormalized log P(target | source) including EOS."""
    tok, device = engine.tokenizer, engine.device
    order = sorted(range(len(pairs)), key=lambda i: max(map(len, pairs[i])))
    scores = [0.0] * len(pairs)
    banned = [BOS_ID, PAD_ID, UNK_ID] + non_arabic_letter_ids(tok)
    for start in range(0, len(order), batch_size):
        rows = order[start:start+batch_size]
        src, bounds, groups = _prepare_src_tensors(tok, [pairs[i][0] for i in rows], device)
        target = pad_sequence([torch.tensor(tok.encode_target(pairs[i][1])) for i in rows],
                              batch_first=True, padding_value=PAD_ID).to(device)
        model = engine.models[0]
        with torch.amp.autocast(device.type, enabled=engine.settings.use_amp, dtype=torch.float16):
            logits = model(src, target[:, :-1], bounds, groups).float()
        logits[..., banned] = -torch.inf
        ids = target[:, 1:]
        ll = logits.log_softmax(-1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        ll = ll.masked_fill(ids.eq(PAD_ID), 0).sum(-1).tolist()
        for i, score in zip(rows, ll):
            scores[i] = score
    return scores


def apply_changes(base, changes, scores, margin=0.25):
    selected = [[] for _ in base]
    for edit in changes:
        deltas = [scores[j]-scores[i] for i, j in edit.comparisons]
        delta = sum(deltas) / len(deltas)
        if math.isfinite(delta) and delta > margin:
            selected[edit.doc].append(edit)
    result = []
    for text, edits in zip(base, selected):
        for e in reversed(edits):
            text = text[:e.start] + e.text + text[e.end:]
        result.append(text)
    return result
