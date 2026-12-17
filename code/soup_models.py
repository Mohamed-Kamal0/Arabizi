"""Weighted parameter averaging (Model Soup / SWA) of compatible portable checkpoints.

Produces a single portable checkpoint with zero inference slowdown:
    python soup_models.py --models stage1/best_model.pt stage2/best_model.pt --weights 0.4 0.6 --out soup.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch


def soup_checkpoints(
    model_paths: Sequence[Path | str],
    out_path: Path | str,
    *,
    weights: Optional[Sequence[float]] = None,
    name: Optional[str] = None,
) -> Path:
    paths = [Path(p) for p in model_paths]
    if len(paths) < 2:
        raise ValueError("Provide at least 2 checkpoints to average.")
    w_list: List[float] = list(weights) if weights else [1.0] * len(paths)
    if len(w_list) != len(paths) or any(w <= 0 for w in w_list):
        raise ValueError(f"Expected {len(paths)} positive weights, got {w_list}")
    tot = float(sum(w_list))
    norm_w = [float(w) / tot for w in w_list]

    base = torch.load(paths[0], map_location="cpu", weights_only=False)
    base_tok = base["tokenizer"]
    base_cfg = base["model_config"]
    base_sd = base["model_state_dict"]
    acc: Dict[str, torch.Tensor] = {
        k: (v.float() * norm_w[0] if v.is_floating_point() else v.clone())
        for k, v in base_sd.items()
    }

    for p, alpha in zip(paths[1:], norm_w[1:]):
        ck = torch.load(p, map_location="cpu", weights_only=False)
        if ck["tokenizer"] != base_tok:
            raise ValueError(f"Tokenizer mismatch between {paths[0]} and {p}; cannot weight-average.")
        sd = ck["model_state_dict"]
        for k, v in sd.items():
            if k not in acc or acc[k].shape != v.shape:
                raise ValueError(f"Parameter shape mismatch on {k} between {paths[0]} and {p}")
            if v.is_floating_point():
                acc[k] += v.float() * alpha

    merged = {
        k: (acc[k].to(base_sd[k].dtype) if base_sd[k].is_floating_point() else base_sd[k].clone())
        for k in base_sd
    }
    payload = {
        "checkpoint_format": base.get("checkpoint_format", "franco_v2_portable"),
        "experiment_id": name or base.get("experiment_id", "model_soup"),
        "model_state_dict": merged,
        "tokenizer": base_tok,
        "model_config": base_cfg,
        "decoding_config": dict(base.get("decoding_config") or {}),
        "phonetic_stats": base.get("phonetic_stats"),
        "soup_sources": [str(p) for p in paths],
        "soup_weights": norm_w,
    }
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".partial")
    torch.save(payload, tmp)
    tmp.replace(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--weights", nargs="+", type=float, default=None)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--name", type=str, default=None)
    args = ap.parse_args()
    out = soup_checkpoints(args.models, args.out, weights=args.weights, name=args.name)
    print(f"Saved souped checkpoint ({len(args.models)} models) -> {out}", flush=True)


if __name__ == "__main__":
    main()
