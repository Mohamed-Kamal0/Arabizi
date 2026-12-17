"""Adapt the raw-target checkpoint and evaluate the candidate that produced submission 7."""
import argparse
import json
import time
from pathlib import Path

import torch

from formats import read_csv
from prepare import build
from run import average, finish, start
from rescue import export_model
from predict import load, predict
from src.evaluation.official import official_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--init", type=Path, required=True, help="Stage 2 selected_cleaned_raw_ft/best_model.pt")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--test", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--minutes", type=float, default=110, help="Time per branch, excluding data preparation and validation")
    ap.add_argument("--smoke", action="store_true", help="Use a small sample and three updates per branch")
    opt = ap.parse_args()
    if opt.minutes <= 0:
        ap.error("Training minutes must be positive")
    work = opt.out.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        ap.error("Choose an empty output folder for a new training run")
    torch.set_num_threads(2)
    devices = max(1, min(2, torch.cuda.device_count()))
    tok = torch.load(opt.init, map_location="cpu", weights_only=True)["tokenizer"]
    spec = json.loads((Path(__file__).parent/"configs"/"eval_panels.json").read_text(encoding="utf8"))
    build(opt.raw, read_csv(opt.test, "Franco"), tok, work, spec["panels"], smoke=opt.smoke)
    branches = ["matched", "rare"]
    for i in range(0, 2, devices):
        end = time.time() + (180 if opt.smoke else opt.minutes * 60)
        jobs = [start(work, rank, kind+"_job", task="train", ckpt=str(opt.init.resolve()),
                      out=str(work), kind=kind, initial=True, until=end, smoke=opt.smoke)
                for rank, kind in enumerate(branches[i:i+devices])]
        if any(finish(jobs, end + 300)):
            raise RuntimeError("A training worker failed. Inspect the previous log.")
    mean = work/"mean.pt"
    average([work/"matched.pt", work/"rare.pt"], mean)
    rows = json.loads((work/"dev.json").read_text(encoding="utf8"))[:224]
    if opt.smoke:
        rows = [(k, s[:50], t[:40]) for k, s, t in rows[:2]]
    scores = {}
    for name, packed in [("mean", False), ("rare", False), ("matched", False), ("mean", True)]:
        engine = load(work/(name+".pt"))
        engine.settings.pack_context = packed
        outputs = predict(engine, [s for _, s, _ in rows], "indic")
        raw = official_metrics([t for _, _, t in rows], outputs)
        label = name + ("_packed" if packed else "")
        scores[label] = dict(CER=raw["CER"], WER=raw["WER"], exact=raw["exact_match"],
                             edits=raw["char_edits"], chars=raw["ref_chars"], docs=raw["documents"],
                             packed=packed, checkpoint=name)
        print(label, scores[label], flush=True)
        del engine
    winner = min(scores, key=lambda k: scores[k]["edits"])
    info = scores[winner]
    export_model(work/(info["checkpoint"]+".pt"), work/"best_model.pt", info)
    (work/"expert_metrics.json").write_text(json.dumps({"winner":winner,"candidates":scores}, indent=2))
    print("Selected", winner, work/"best_model.pt")


if __name__ == "__main__":
    main()
