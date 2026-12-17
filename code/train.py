"""Unified single-GPU / DDP training CLI for all Franco-to-Arabic neural architectures."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.training.trainer import run_experiment
from src.utils.io import discover_cleaned_dataset, load_config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Path to model config JSON")
    parser.add_argument("--data", type=Path, default=None, help="Pre-cleaned dataset dir (auto-discovered if omitted)")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for checkpoints & standardized results")
    parser.add_argument(
        "--mode",
        choices=("finetune", "short_finetune", "one_session", "smoke", "fast", "pilot", "alignment_pilot", "refinement_pilot", "recommended", "max_perf"),
        default="recommended",
        help="Execution budget preset",
    )
    parser.add_argument("--experiment-id", type=str, default=None, help="Optional unique experiment identifier")
    parser.add_argument("--variant", type=str, default=None, help="Override data variant (basic/gold/silver/gold_silver/all_weighted)")
    parser.add_argument("--epochs", type=int, default=None, help="Override Stage-1 epochs")
    parser.add_argument("--augment", action="store_true", help="Enable realistic data-driven Franco augmentation")
    parser.add_argument("--resume", action="store_true", help="Resume from out/latest_checkpoint.pt if present")
    parser.add_argument("--init-from", type=Path, default=None, help="Initialize weights from an existing best_model.pt")
    parser.add_argument("--eval-test", action="store_true", help="Also evaluate held-out test.parquet (use ONLY after finalizing model!)")
    parser.add_argument("--cpu", action="store_true", help="Force CPU execution")
    parser.add_argument("--finalize-only", action="store_true", help="Load the saved run and export final validation results without further training")
    args = parser.parse_args()
    if args.finalize_only:
        args.resume = True

    data_dir = discover_cleaned_dataset(args.data)
    overrides = {}
    if args.experiment_id:
        overrides["experiment_id"] = args.experiment_id
    if args.variant:
        overrides.setdefault("data", {})["variant"] = args.variant
    if args.augment:
        overrides.setdefault("data", {})["augment"] = True
    if args.epochs is not None:
        overrides.setdefault("training", {})["epochs"] = args.epochs

    cfg = load_config(args.config)
    result = run_experiment(
        data_dir=data_dir,
        out_dir=args.out,
        config=cfg,
        mode=args.mode,
        resume=args.resume,
        force_cpu=args.cpu,
        eval_test=args.eval_test,
        init_from_checkpoint=args.init_from,
        cli_overrides=overrides or None,
        finalize_only=args.finalize_only,
    )
    if result:
        print(json.dumps(result["validation"], indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
