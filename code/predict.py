"""Run the selected PyTorch model on an Arabizi sentence or on a competition file."""
from pathlib import Path
import argparse
import copy
import sys

import torch

from formats import CONVERSIONS, read_csv, save, valid
from src.inference.pipeline import Transliterator

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "models" / "best_model.pt"


def load(checkpoint=DEFAULT, device=None, batch=None):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = Transliterator.load([checkpoint], device=torch.device(device) if device else None)
    engine.settings.batch_size = batch or (96 if engine.settings.use_amp else 16)
    return engine


def predict(engine, texts, digits=None):
    inputs = [" ".join(s.split()) for s in texts]
    if not all(inputs):
        raise ValueError("Enter a nonempty sentence.")
    outputs = engine.translate(inputs)
    retry = [i for i, (s, p) in enumerate(zip(inputs, outputs))
             if not valid(p) or (len(s) > 100 and not 0.46 < len(p)/len(s) < 1.32)]
    if retry:
        fallback = copy.copy(engine)
        fallback.settings = copy.copy(engine.settings)
        fallback.settings.use_amp = False
        fallback.settings.pack_context = not engine.settings.pack_context
        for i, value in zip(retry, fallback.translate([inputs[i] for i in retry])):
            if not valid(value):
                raise ValueError(f"No valid prediction at batch index {i}")
            outputs[i] = value
    if len(outputs) != len(inputs):
        raise RuntimeError("Incomplete model output")
    policy = digits or engine.payload.get("competition", {}).get("digits", "as_decoded")
    return [p.translate(CONVERSIONS[policy]) for p in outputs]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", "--models", type=Path, default=DEFAULT)
    choice = ap.add_mutually_exclusive_group(required=True)
    choice.add_argument("--text")
    choice.add_argument("--test-csv", type=Path)
    ap.add_argument("--template-csv", type=Path)
    ap.add_argument("--out", type=Path, default=Path("predictions.csv"))
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--cpu", action="store_true")
    args = ap.parse_args()
    engine = load(args.model, "cpu" if args.cpu else None, args.batch_size)
    if args.text is not None:
        sys.stdout.reconfigure(encoding="utf-8")
        print(predict(engine, [args.text])[0])
        return
    test = read_csv(args.test_csv, "Franco")
    ids = list(test)
    order = list(read_csv(args.template_csv, "Egyptian", template=True)) if args.template_csv else ids
    if set(order) != set(ids):
        raise ValueError("Template and test IDs differ")
    if args.out.resolve() == ROOT/"submission.csv" and (ROOT/"results/franco10_state.json").exists():
        raise ValueError("This is the preserved Kaggle submission. Choose a separate output file.")
    if args.out.resolve() in {args.test_csv.resolve(), args.model.resolve(),
                              args.template_csv.resolve() if args.template_csv else None}:
        raise ValueError("Choose an output path distinct from the inputs")
    predictions = {}
    for start in range(0, len(ids), 192):
        keys = ids[start:start+192]
        predictions.update(zip(keys, predict(engine, [test[k] for k in keys])))
        print(f"{len(predictions):,} / {len(test):,}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, order, predictions)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
