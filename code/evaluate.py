"""Evaluate a saved portable checkpoint (or ensemble) on validation or held-out test splits."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from src.data.dataset import load_eval_panel, verify_cleaned_dataset
from src.data.statistical_phonetics import StatisticalPhoneticModel
from src.evaluation.error_analysis import export_confusion_csv, export_predictions_csv, run_error_analysis
from src.inference.decoder import translate_documents
from src.training.checkpoint import load_portable_model
from src.utils.io import atomic_write_json, discover_cleaned_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, nargs="+", required=True, help="One or more best_model.pt checkpoints (ensemble if >1)")
    parser.add_argument("--data", type=Path, default=None, help="Cleaned dataset directory (auto-discovered if omitted)")
    parser.add_argument("--split", choices=("val", "test"), default="val", help="Evaluation split")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for evaluation JSON/CSV")
    parser.add_argument("--beam", type=int, default=None, help="Beam size (defaults to checkpoint's tuned beam_size)")
    parser.add_argument("--length-penalty", type=float, default=None, help="Length penalty alpha")
    parser.add_argument("--phonetic-rerank", type=float, default=None, help="Phonetic consistency rerank weight")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--strategy", choices=("autoregressive", "ctc_greedy"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    data_dir = discover_cleaned_dataset(args.data)
    verified = verify_cleaned_dataset(data_dir)
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")

    if args.split == "test" and not verified["split_manifest"].get("test_has_labels"):
        raise ValueError("Hidden test has no references. Use predict.py to create a submission.")
    models = []
    tokenizer = None
    first_payload = None
    for mp in args.models:
        m, tok, payload = load_portable_model(mp, device)
        if any(payload.get(k) != verified["fingerprint"][k] for k in ("dataset_fingerprint", "split_fingerprint")):
            raise ValueError(f"Checkpoint and evaluation snapshot differ: {mp}")
        if tokenizer is None:
            tokenizer = tok
            first_payload = payload
        else:
            if tok.to_dict() != tokenizer.to_dict():
                raise ValueError(f"Ensemble checkpoint {mp} has an incompatible tokenizer!")
        models.append(m)

    assert tokenizer is not None and first_payload is not None
    dec_cfg = first_payload.get("decoding_config", {})
    beam = args.beam if args.beam is not None else int(dec_cfg.get("beam_size", 4))
    lp = args.length_penalty if args.length_penalty is not None else float(dec_cfg.get("length_penalty", 0.6))
    pr = args.phonetic_rerank if args.phonetic_rerank is not None else float(dec_cfg.get("phonetic_rerank_weight", 0.0))

    phon_model = None
    if first_payload.get("phonetic_stats"):
        phon_model = StatisticalPhoneticModel.from_dict(first_payload["phonetic_stats"])
    elif (Path(data_dir) / "phonetic_stats.json").is_file():
        phon_model = StatisticalPhoneticModel.load(Path(data_dir) / "phonetic_stats.json")

    panel = load_eval_panel(data_dir, split=args.split)
    t0 = time.monotonic()
    preds = translate_documents(
        models, tokenizer, [r["Franco"] for r in panel], device,
        strategy=args.strategy or dec_cfg.get("strategy", "autoregressive"), batch_size=args.batch_size, beam_size=beam, length_penalty=lp,
        phonetic_rerank_weight=pr, phonetic_model=phon_model,
    )
    elapsed = time.monotonic() - t0
    records = [
        {"ID": r.get("ID", str(i)), "mode": r.get("mode", "unknown"), "source": r["Franco"], "reference": r["Egyptian"], "prediction": p}
        for i, (r, p) in enumerate(zip(panel, preds))
    ]
    analysis = run_error_analysis(records, train_word_freq=first_payload.get("train_word_freq", {}))
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(
        args.out / f"{args.split}_evaluation.json",
        {
            "split": args.split,
            "checkpoints": [str(p) for p in args.models],
            "dataset_fingerprint": verified["fingerprint"]["dataset_fingerprint"],
            "decoding": {"strategy": args.strategy or dec_cfg.get("strategy", "autoregressive"), "beam_size": beam, "length_penalty": lp, "phonetic_rerank_weight": pr},
            "elapsed_seconds": round(elapsed, 3),
            **analysis,
        },
    )
    export_predictions_csv(args.out / f"{args.split}_predictions.csv", records)
    export_confusion_csv(args.out / f"{args.split}_confusions.csv", analysis["top_confusions"])
    print(json.dumps(analysis["overall"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
