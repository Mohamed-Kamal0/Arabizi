"""Check the frozen submission, selected weights, development records and demo output."""
import argparse
import hashlib
import json
import tempfile
import zipfile
from pathlib import Path

import torch

from formats import read_csv, valid
from predict import DEFAULT, ROOT, load, predict


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_average(archive, final):
    # Compare tensor values because different torch.save files may encode identical weights.
    manifest = read(Path(__file__).with_name("manifest.json"))
    with tempfile.TemporaryDirectory() as temp, zipfile.ZipFile(archive) as z:
        parents = []
        for branch in ("matched.pt", "rare.pt"):
            path = Path(temp) / branch
            path.write_bytes(z.read(branch))
            check(sha(path) == manifest["files"][branch], f"Unexpected {branch}")
            data = torch.load(path, map_location="cpu", weights_only=True)
            check(data["tokenizer"] == final["tokenizer"], "Tokenizer mismatch")
            parents.append(data["model_state_dict"])
        a, b = parents
        weights = final["model_state_dict"]
        check(a.keys() == b.keys() == weights.keys(), "Model keys differ")
        for key, tensor in a.items():
            mean = tensor.lerp(b[key], 0.5) if tensor.is_floating_point() else tensor
            check(torch.equal(mean, weights[key]), f"Weight mismatch in {key}")
        print("Verified every tensor against the two original branches.")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--parents", type=Path, help="Optional original franco_resume10.zip")
    ap.add_argument("--examples", action="store_true", help="Compare three short test predictions on CPU")
    opt = ap.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state = read(ROOT/"results/franco10_state.json")
    panel = read(ROOT/"data/selection_panel.json")
    report = read(ROOT/"data/report_panel.json")
    check(not ({d[0] for d in panel} & {d[0] for d in report}), "Panel IDs overlap")
    ids = list(read_csv(ROOT/"data/sample_submission.csv", "Egyptian", template=True))
    test = read_csv(ROOT/"data/test.csv", "Franco")
    preds = read_csv(ROOT/"submission.csv", "Egyptian")
    check(len(ids) == 5668 and ids == list(preds) == list(test), "Unexpected ID order or size")
    check(all(valid(p) for p in preds.values()), "Blank, multiline or non-Arabic prediction")
    check(sha(ROOT/"submission.csv") == state["submission_sha256"], "Wrong submission file")
    check(state["best"] == "r00_mean_packed", "Unexpected selected candidate")
    winner = state["rounds"][0]["candidates"][state["best"]]
    check(len(panel) == winner["docs"] and sum(len(t.strip()) for _, _, t in panel) == winner["chars"],
          "Wrong selection panel")
    check(winner["CER"] == state["best_CER"] == winner["edits"]/winner["chars"], "CER mismatch")
    print(f"Verified {len(preds):,} predictions and the Kaggle submission SHA-256.")
    for name in ("model_05", "model_09", "best_model"):
        folder = ROOT if name == "best_model" else ROOT/"experiments"
        path = folder/"models"/(name+".pt")
        metrics = read(folder/"results"/(name+".json"))
        check(sha(path) == metrics["sha256"], f"Wrong file for {name}")
        check(metrics["documents"] == len(report), "Wrong reporting panel")
    engine = load(DEFAULT, device="cpu")
    comp = engine.payload["competition"]
    check(comp["dev"]["CER"] == winner["CER"] and comp["digits"] == "indic", "Wrong checkpoint metadata")
    check(engine.settings.pack_context and engine.settings.beam_size == 3, "Wrong decoder")
    if opt.parents:
        check_average(opt.parents, engine.payload)
    output = predict(engine, ["ana 3ayez aroo7 el gam3a bokra"])[0]
    check(valid(output) and "الجامعة" in output, "Demo smoke test failed")
    print("Verified checkpoint hashes and CPU inference.")
    if opt.examples:
        sample = sorted(ids, key=lambda i: len(test[i]))[:3]
        result = predict(engine, [test[i] for i in sample])
        for i, p in zip(sample, result):
            check(p == preds[i], f"Prediction mismatch on {i}")
        print("Exact agreement on IDs", ", ".join(sample))


if __name__ == "__main__":
    main()
