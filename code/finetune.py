"""CLI: resumable fine-tuning on faithful raw segments (see src/training/finetune.py).

Single GPU:  python finetune.py --init best_model.pt --segments segments.parquet --dev dev.parquet --out run
Two GPUs:    torchrun --standalone --nproc_per_node=2 finetune.py ...same arguments...
Resume:      add --resume (the same --out directory must contain latest.pt)
"""
from src.training.finetune import build_arg_parser, run


if __name__ == "__main__":
    run(build_arg_parser().parse_args())
