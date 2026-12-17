"""Helpers shared by the raw-target training stages (input discovery, subprocess runs, parallel evaluation).

Every heavy step runs in a fresh subprocess so a CUDA OOM or crash never takes the notebook kernel
down, GPU memory is fully released between steps, and logs stream into the notebook output.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))  # env overrides allow local dry runs
WORKING = Path(os.environ.get("KAGGLE_WORKING_DIR", "/kaggle/working"))
CODE_DIR = Path(__file__).resolve().parents[2]


def find_files(patterns: Sequence[str], roots: Iterable[Path] = (INPUT,)) -> List[Path]:
    out: List[Path] = []
    for root in roots:
        if root.is_dir():
            for pat in patterns:
                out.extend(sorted(root.rglob(pat)))
    seen, uniq = set(), []
    for p in out:
        if p.resolve() not in seen:
            seen.add(p.resolve())
            uniq.append(p)
    return uniq


def find_prepared_data() -> Optional[Path]:
    """A previously prepared strict-phonetic fallback segments directory, if any."""
    for manifest in find_files(["segments/manifest.json"]):
        root = manifest.parent.parent
        info = json.loads(manifest.read_text(encoding="utf-8"))
        if info.get("complete") and info.get("policy") == "strict_franco_phonetic_v2" and (root / "panels").is_dir():
            return root
    return None


def gpu_count() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:  # pragma: no cover
        return 0


def run(cmd: Sequence[str], *, env: Optional[Dict[str, str]] = None, log: Optional[Path] = None,
        check: bool = True) -> int:
    """Run a command in CODE_DIR, streaming its output to the notebook (and optionally a log file)."""
    full_env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", **(env or {})}
    print("$", " ".join(map(str, cmd)), flush=True)
    fh = open(log, "a", encoding="utf-8") if log else None
    proc = subprocess.Popen(list(map(str, cmd)), cwd=CODE_DIR, env=full_env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    assert proc.stdout is not None
    for line in proc.stdout:
        if "Warning" in line and "warn(" in line:
            continue
        print(line, end="", flush=True)
        if fh:
            fh.write(line)
    rc = proc.wait()
    if fh:
        fh.close()
    if check and rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(map(str, cmd))}")
    return rc


def prepare_data(raw_csv: Path, out: Path, panels_only: bool = True) -> Path:
    """Build fixed verified evaluation panels (dev_franco, test_locked_franco, dev, test_locked).

    When ``panels_only=False`` and no ``00_Advanced_Data_Cleaning`` output is attached, also builds
    strictly-phonetic Franco-only fallback segments.
    """
    attached = None if panels_only else find_prepared_data()
    if attached is not None:
        print("Using attached prepared data:", attached, flush=True)
        return attached
    cmd = [sys.executable, "prepare_data.py", "--raw-csv", raw_csv, "--out", out]
    if panels_only:
        cmd.append("--panels-only")
    run(cmd)
    return out


def finetune(args: Sequence[str], *, out: Path, gpus: Optional[int] = None, log_name: str = "train.log") -> int:
    """torchrun on all GPUs (DDP) or plain python on one; the script itself resumes from out/latest.pt."""
    gpus = gpu_count() if gpus is None else gpus
    out.mkdir(parents=True, exist_ok=True)
    if gpus > 1:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={gpus}",
               "finetune.py", *args, "--out", out, "--resume"]
    else:
        cmd = [sys.executable, "finetune.py", *args, "--out", out, "--resume"]
    return run(cmd, log=out / log_name)


def seed_resume(out: Path, experiment_dir_name: str) -> None:
    """Copy latest.pt / best_model.pt from an attached earlier run of this notebook so training resumes."""
    if (out / "latest.pt").is_file():
        return
    for latest in find_files([f"{experiment_dir_name}/latest.pt"]):
        out.mkdir(parents=True, exist_ok=True)
        for name in ("latest.pt", "best_model.pt", "train_summary.json"):
            src = latest.parent / name
            if src.is_file():
                shutil.copy2(src, out / name)
        print("Resuming from attached run", latest.parent, flush=True)
        return


def eval_job(models: Sequence[Path | str], panel: str, out: Path, *, raw_csv: Path, panel_dir: Path,
             extra: Sequence[object] = ()) -> List[str]:
    return [sys.executable, "evaluate_panel.py", "--models", *map(str, models), "--panel", panel,
            "--raw-csv", str(raw_csv), "--panel-dir", str(panel_dir), "--out", str(out), *map(str, extra)]


def eval_csv_job(models: Sequence[Path | str], csv_path: Path | str, out: Path,
                 extra: Sequence[object] = ()) -> List[str]:
    return [sys.executable, "evaluate_panel.py", "--models", *map(str, models), "--csv", str(csv_path),
            "--out", str(out), *map(str, extra)]


def run_parallel(jobs: Sequence[Sequence[str]], gpus: Optional[int] = None, log_dir: Optional[Path] = None) -> None:
    """Run independent evaluation jobs, one per GPU at a time, each in its own process."""
    visible = gpu_count() if gpus is None else gpus
    gpus = max(1, visible)
    batch_tag = time.strftime("%H%M%S")
    pending = list(enumerate(jobs))
    running: Dict[int, tuple] = {}
    failures = []
    log_dir = log_dir or (WORKING / "logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    while pending or running:
        for gpu in range(gpus):
            if gpu not in running and pending:
                idx, cmd = pending.pop(0)
                log = log_dir / f"eval_{batch_tag}_job{idx:03d}.log"
                env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
                if visible > 0:
                    env["CUDA_VISIBLE_DEVICES"] = str(gpu)
                print(f"[gpu{gpu}] start job {idx}: {' '.join(cmd[2:])}", flush=True)
                fh = open(log, "w", encoding="utf-8")
                running[gpu] = (idx, subprocess.Popen(list(cmd), cwd=CODE_DIR, env=env, stdout=fh,
                                                      stderr=subprocess.STDOUT), fh, log, time.time())
        time.sleep(5)
        for gpu, (idx, proc, fh, log, t0) in list(running.items()):
            if proc.poll() is not None:
                fh.close()
                tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-2:]
                print(f"[gpu{gpu}] job {idx} exit {proc.returncode} in {time.time() - t0:.0f}s | {' | '.join(tail)}",
                      flush=True)
                if proc.returncode != 0:
                    failures.append((idx, str(log)))
                del running[gpu]
    if failures:
        raise RuntimeError(f"Evaluation jobs failed (logs): {failures}. Rerun the cell: finished shards are kept.")


def collect_metrics(root: Path) -> List[Dict[str, object]]:
    rows = []
    for m in sorted(root.rglob("metrics.json")):
        data = json.loads(m.read_text(encoding="utf-8"))
        if "official" not in data:
            continue
        cfg = data["config"]
        audit = data.get("phonetic_audit") or {}
        franco_cat = (data.get("categories") or {}).get("franco") or {}
        rows.append({
            "run": m.parent.relative_to(root).as_posix(),
            "panel": cfg.get("panel") or Path(cfg.get("csv") or "csv").stem,
            "docs": cfg.get("n"),
            "CER": data["official"]["CER"],
            "WER": data["official"]["WER"],
            "exact": data["official"]["exact_match"],
            "franco_CER": franco_cat.get("CER"),
            "latin_docs": audit.get("latin_leakage_docs", 0),
            "sem_viol": audit.get("semantic_violation_tokens", 0),
            "beam": cfg["decoding"]["beam_size"],
            "rerank": cfg["decoding"].get("phonetic_rerank_weight", 0.0),
            "chunk": cfg["decoding"]["max_chunk_chars"],
            "experiment_id": cfg.get("experiment_id"),
        })
    return rows
