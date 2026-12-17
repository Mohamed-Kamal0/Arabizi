"""Paired evaluation on original held-out Egyptian transliteration documents."""
from pathlib import Path

import pandas as pd
import torch

from ..data.normalization import normalize_source
from ..inference.decoder import translate_documents
from ..training.checkpoint import load_portable_model
from .metrics import compute_corpus_metrics


def preprocess(text):
    return "\n".join(normalize_source(line)[0] for line in text.splitlines())


def evaluate_unseen(checkpoint, folder, label, panel_path):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, _ = load_portable_model(checkpoint, device)
    table = pd.read_parquet(panel_path)
    inputs = table["input"].tolist()
    refs = table["Egyptian"].tolist()
    with torch.inference_mode():
        preds = translate_documents(model, tokenizer, inputs, device, beam_size=3)
    table["prediction"] = preds
    table.to_csv(folder / f"{label}_predictions.csv", index=False, encoding="utf-8-sig")
    scores = compute_corpus_metrics(refs, preds, with_edit_rates=False)
    pd.Series(scores).to_json(folder / f"{label}_metrics.json", indent=2)
    return scores
