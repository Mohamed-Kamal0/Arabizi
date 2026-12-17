"""Export a submission-ready checkpoint: PyTorch default format (torch.save dict), tokenizer and decoding
settings embedded, plus model_card.json with hashes, sizes and the evaluation results passed in.

    python export_model.py --model runs/x/best_model.pt --out final/ --beam 1 --chunk 240 \
        --metrics eval/x/dev_franco/metrics.json eval/x/test_locked_franco/metrics.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch

from src.data.statistical_phonetics import StatisticalPhoneticModel

HERE = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def export(
    model: Path,
    out: Path,
    *,
    beam: int | None = None,
    chunk: int | None = None,
    copy_arabic: int | None = 0,
    arabic_only: int | None = 1,
    length_penalty: float | None = None,
    phonetic_rerank_weight: float | None = None,
    phonetic_stats: Path | None = None,
    metrics: list[Path] | None = None,
    name: str = "franco_to_egyptian_arabic",
    set_experiment_id: str | None = None,
) -> Path:
    payload = torch.load(model, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "tokenizer", "model_config"):
        if key not in payload:
            raise ValueError(f"{model} is not a portable model checkpoint (missing {key})")
    dec = dict(payload.get("decoding_config") or {})
    if beam is not None:
        dec["beam_size"] = int(beam)
    if chunk is not None:
        dec["max_chunk_chars"] = int(chunk)
    if length_penalty is not None:
        dec["length_penalty"] = float(length_penalty)
    if phonetic_rerank_weight is not None:
        dec["phonetic_rerank_weight"] = float(phonetic_rerank_weight)
    if copy_arabic is not None:
        dec["copy_arabic_lines_default"] = bool(copy_arabic)
        dec["copy_arabic_lines"] = bool(copy_arabic)
    if arabic_only is not None:
        dec["arabic_only_output"] = bool(arabic_only)
    dec.setdefault("max_chunk_chars", 240)
    dec.setdefault("arabic_only_output", True)
    dec.setdefault("copy_arabic_lines_default", False)
    dec.setdefault("copy_arabic_lines", False)
    payload["decoding_config"] = dec
    if phonetic_stats and Path(phonetic_stats).is_file():
        payload["phonetic_stats"] = StatisticalPhoneticModel.load(phonetic_stats).to_dict()
    if set_experiment_id:
        payload["experiment_id"] = set_experiment_id
    payload.pop("optimizer", None)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / "best_model.pt"
    tmp = ckpt.with_suffix(".partial")
    torch.save(payload, tmp)
    tmp.replace(ckpt)
    tok = payload["tokenizer"]
    n_params = sum(v.numel() for v in payload["model_state_dict"].values())
    latin_in_tgt = [c for c in tok["tgt_tokens"][4:] if c.isascii() and c.isalpha()]
    card = {
        "name": name,
        "source_checkpoint": str(model),
        "experiment_id": payload.get("experiment_id"),
        "architecture": payload["model_config"].get("arch"),
        "model_config": payload["model_config"],
        "parameters_in_state_dict": int(n_params),
        "source_vocab_size": len(tok["src_tokens"]),
        "target_vocab_size": len(tok["tgt_tokens"]),
        "latin_letters_in_target_vocab": len(latin_in_tgt),
        "decoding_config": dec,
        "file": ckpt.name,
        "sha256": sha256(ckpt),
        "size_bytes": ckpt.stat().st_size,
        "format": "torch.save dict (PyTorch default .pt); load with src.training.checkpoint.load_portable_model",
        "inference": "python predict.py --models best_model.pt --test-csv test.csv --out submission.csv",
        "metric": "official: strip() both sides; corpus CER = total edits / total reference chars; WER on whitespace tokens",
        "task_policy": "strictly Franco -> Egyptian Arabic phonetic transliteration (e.g. book -> بوك)",
        "results": {},
    }
    for m in metrics or []:
        if not Path(m).is_file():
            continue
        data = json.loads(Path(m).read_text(encoding="utf-8"))
        cfg = data.get("config", {})
        label = cfg.get("panel") or Path(cfg.get("csv") or m).stem
        entry = dict(data.get("official") or {})
        if data.get("phonetic_audit"):
            entry["latin_leakage_docs"] = data["phonetic_audit"]["latin_leakage_docs"]
            entry["semantic_violation_tokens"] = data["phonetic_audit"]["semantic_violation_tokens"]
        card["results"][f"{label} (beam {cfg.get('decoding', {}).get('beam_size')})"] = entry
    (out / "model_card.json").write_text(json.dumps(card, indent=1, ensure_ascii=False), encoding="utf-8")
    return ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--beam", type=int)
    ap.add_argument("--chunk", type=int)
    ap.add_argument("--copy-arabic", type=int, choices=(0, 1), default=0)
    ap.add_argument("--arabic-only", type=int, choices=(0, 1), default=1)
    ap.add_argument("--length-penalty", type=float)
    ap.add_argument("--phonetic-rerank-weight", type=float)
    ap.add_argument("--phonetic-stats", type=Path)
    ap.add_argument("--metrics", type=Path, nargs="*", default=[])
    ap.add_argument("--name", default="franco_to_egyptian_arabic")
    ap.add_argument("--set-experiment-id", default=None)
    a = ap.parse_args()
    ckpt = export(
        a.model, a.out, beam=a.beam, chunk=a.chunk, copy_arabic=a.copy_arabic,
        arabic_only=a.arabic_only, length_penalty=a.length_penalty,
        phonetic_rerank_weight=a.phonetic_rerank_weight, phonetic_stats=a.phonetic_stats,
        metrics=a.metrics, name=a.name, set_experiment_id=a.set_experiment_id,
    )
    print(f"Exported {ckpt} ({ckpt.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
