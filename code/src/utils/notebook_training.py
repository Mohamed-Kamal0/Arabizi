"""Common launcher for the Kaggle training notebooks."""
import gc
import os
import signal
import time
import shutil
import subprocess
import sys
from pathlib import Path

import torch

from .io import discover_saved_run


def run_transformer_notebook(code_dir, data_dir, cfg_path, output_dir, experiment_id, mode,
                             variant, gpu_count, resume_from=None, cleaning_ablation=False, session_deadline=None, init_from=None):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    # Baseline inference in this notebook can leave most of GPU 0 reserved.
    # Child training/evaluation processes cannot reuse the parent's CUDA cache.
    gc.collect()
    if torch.cuda.is_initialized():
        torch.cuda.empty_cache()
    mode_key = "recommended" if mode in ("resume", "inference_only") else mode
    if mode in ("resume", "inference_only") and not resume_from:
        resume_from = discover_saved_run(experiment_id, mode, out_path)
    if resume_from:
        previous = Path(resume_from)
        if previous.resolve() != out_path.resolve():
            for item in previous.iterdir():
                dest = out_path / item.name
                if item.is_file() and not dest.exists():
                    shutil.copy2(item, dest)
                elif item.name == "top_k_checkpoints" and item.is_dir():
                    shutil.copytree(item, dest, dirs_exist_ok=True)
    if mode == "inference_only":
        cmd = [sys.executable, str(code_dir / "evaluate.py"), "--models", str(out_path / "best_model.pt"),
               "--data", str(data_dir), "--split", "val", "--out", str(out_path)]
        subprocess.run(cmd, cwd=code_dir, check=True)
        return out_path

    variants = [(experiment_id, variant, out_path)]
    if cleaning_ablation:
        for tier in ("basic", "gold"):
            name = f"{experiment_id}_{tier}"
            variants.append((name, tier, out_path.parent / name))
    for name, tier, dest in variants:
        cmd = [sys.executable]
        if gpu_count >= 2:
            cmd += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpu_count}"]
        cmd += [str(code_dir / "train.py"), "--config", str(cfg_path), "--data", str(data_dir),
                "--out", str(dest), "--mode", mode_key, "--experiment-id", name, "--variant", tier]
        if mode == "resume" or (dest / "latest_checkpoint.pt").is_file():
            cmd.append("--resume")
        elif init_from is not None:
            cmd.extend(["--init-from", str(init_from)])
        print("Launching", " ".join(cmd), flush=True)
        env = dict(os.environ)
        env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
        env.setdefault("TORCH_NCCL_HEARTBEAT_TIMEOUT_SEC", "3600")
        if session_deadline is None:
            subprocess.run(cmd, cwd=code_dir, env=env, check=True)
            continue
        remaining = session_deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Session budget exhausted before launching training.")
        # Reserve 15 minutes before the hard kill so training/evaluation finalize and flush cleanly.
        soft_deadline = session_deadline - 900.0 if remaining > 1800.0 else session_deadline
        env["FRANCO_SESSION_DEADLINE"] = str(soft_deadline)
        with subprocess.Popen(cmd, cwd=code_dir, env=env, start_new_session=True) as job:
            try:
                status = job.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                os.killpg(job.pid, signal.SIGTERM)
                try:
                    job.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(job.pid, signal.SIGKILL)
                print("Session time limit reached. Inspect saved checkpoints and validation scope.", flush=True)
                break
            if status:
                raise subprocess.CalledProcessError(status, cmd)
    return out_path
