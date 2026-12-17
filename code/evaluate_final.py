"""Recheck selection scores or regenerate the short sentences discussed in the report."""
import argparse
import json
import re
from pathlib import Path

from rapidfuzz.distance import Levenshtein

from predict import ROOT, DEFAULT, load, predict
from prepare import units
from src.evaluation.official import official_metrics


def examples(rows):
    selected = []
    for doc, s, t in rows:
        pair = next(((a, b) for a, b in units(s, t)
                     if 30 <= len(a) <= 87 and 20 <= len(b) <= 82 and re.search("[a-zA-Z]", a)), None)
        if pair:
            selected.append([doc, *pair])
        if len(selected) == 24:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sentences", action="store_true")
    parser.add_argument("--model", type=Path, default=DEFAULT)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--out", type=Path, default=ROOT/"runs")
    opt = parser.parse_args()
    rows = json.loads((ROOT/"data"/"selection_panel.json").read_text(encoding="utf8"))
    if opt.sentences:
        rows = examples(rows)
    engine = load(opt.model, "cpu" if opt.cpu else None, opt.batch_size)
    preds = predict(engine, [s for _, s, _ in rows])
    metrics = official_metrics([t for _, _, t in rows], preds)
    output = {"metrics": metrics, "examples": [
        dict(ID=k, Franco=s, reference=t, prediction=p, edits=Levenshtein.distance(t.strip(), p.strip()))
        for (k, s, t), p in zip(rows, preds)]}
    opt.out.mkdir(parents=True, exist_ok=True)
    name = "sentence_examples.json" if opt.sentences else "selection_scores.json"
    (opt.out/name).write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
