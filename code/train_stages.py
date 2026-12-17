"""Reproduce the raw-target adaptation and selection on Kaggle, one stage per session."""
from pathlib import Path
import argparse
import json
import os
import sys
import pandas as pd

from src.utils import kaggle_env as K

CODE_DIR = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", choices=[1, 2], required=True, type=int)
    ap.add_argument("--init", type=Path, required=True, help="09 weights for stage 1 or the stage 1 output for stage 2")
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--cleaned", type=Path, required=True, help="The cleaned_dataset folder from Notebook 00")
    ap.add_argument("--hours", type=float)
    opt = ap.parse_args()
    initial = opt.init.resolve(strict=True)
    RAW_CSV = opt.raw.resolve(strict=True)
    CLEANED_DIR = opt.cleaned.resolve(strict=True)
    TRAIN_PARQUET = CLEANED_DIR / "train.parquet"
    PHONETIC_STATS = CLEANED_DIR / "phonetic_stats.json"
    os.chdir(CODE_DIR)
    PANEL_DIR = K.prepare_data(RAW_CSV, K.WORKING / "data", panels_only=True) / "panels"
    if opt.stage == 1:
        APPROACH = {
            "experiment_id": "selected_cleaned_raw_ft",
            "train_hours": 11.0,
            "target-norm": "raw",
            "target-col": "auto",
            "expand-vocab": 1,
            "use-weights": 1,
            "augment": 1,
            "strict-franco-arabic": 1,
            "lr": 0.0001,
            "min-lr-ratio": 0.1,
            "warmup-steps": 500,
            "label-smoothing": 0.04,
            "ema": 0.999,
            "max-tokens": 12000,
            "max-batch": 128,
            "max-len": 320,
            "max-chunk-chars": 240,
            "dev-docs": 150,
            "eval-every": 2500,
            "save-every": 1000,
            "log-every": 200,
            "epochs": 2
        }
        TRAIN_HOURS = opt.hours or APPROACH["train_hours"]
        APPROACH.pop("train_hours")
        # ---- Train (DDP on 2xT4, FP16, resumable, deadline-aware, monitored on dev_franco + phonetic_probes) ----
        init = initial
        print("Initializing from:", init)
        EXP = APPROACH.pop("experiment_id")
        OUT = K.WORKING / "stage1" / EXP
        K.seed_resume(OUT, EXP)

        args = [
            "--init", init,
            "--segments", TRAIN_PARQUET,
            "--dev", PANEL_DIR / "dev_franco.parquet",
            "--probes", CODE_DIR / "configs" / "phonetic_probes.csv",
            "--exclude-panel-dir", PANEL_DIR,
            "--experiment-id", EXP,
            "--hours", TRAIN_HOURS,
            "--fit-to-deadline",
            "--amp", 1,
        ]
        if PHONETIC_STATS and PHONETIC_STATS.is_file():
            args += ["--phonetic-stats", PHONETIC_STATS]
        for k, v in APPROACH.items():
            args += [f"--{k}"] + ([str(x) for x in v] if isinstance(v, list) else [str(v)])

        summary = OUT / "train_summary.json"
        if summary.is_file() and json.loads(summary.read_text()).get("finished"):
            print("Training already finished:", summary)
        else:
            K.finetune(args, out=OUT)
        print(json.dumps({k: v for k, v in json.loads(summary.read_text()).items() if k != "history"}, indent=1))
        print("Stage 1 output", OUT / "best_model.pt")
        return

    STAGE1_BEST = initial
    WORK_S2 = K.WORKING / "work_nb01" / "nb01_stage2_full"
    OUT = K.WORKING / "runs" / "selected_cleaned_raw_ft"
    EXP = "selected_cleaned_raw_ft"
    STAGE2_HOURS = opt.hours or 3.5
    STAGE2_ARGS = {
        "target-norm": "raw",
        "target-col": "auto",
        "expand-vocab": 0,
        "use-weights": 1,
        "quality-power": 1.25,
        "min-quality": 0.0,
        "augment": 0,
        "strict-franco-arabic": 1,
        "lr": 1.5e-05,
        "min-lr-ratio": 0.1,
        "warmup-steps": 200,
        "label-smoothing": 0.02,
        "ema": 0.999,
        "swa-k": 3,
        "max-tokens": 12000,
        "max-batch": 128,
        "max-len": 320,
        "max-chunk-chars": 240,
        "dev-docs": 150,
        "eval-every": 1500,
        "save-every": 1000,
        "log-every": 200,
        "epochs": 1
    }
    # ---- Stage 2: Smooth Full-Corpus Polish (ALL 6.21M Gold+Silver, lr 1.5e-5 -> 1.5e-6, augment=0, SWA) ----
    print("Stage 2 segments:", TRAIN_PARQUET, f"({TRAIN_PARQUET.stat().st_size / 1e6:.1f} MB)")
    K.seed_resume(WORK_S2, "nb01_stage2_full")

    args2 = [
        "--init", STAGE1_BEST, "--segments", TRAIN_PARQUET,
        "--dev", PANEL_DIR / "dev_franco.parquet", "--probes", CODE_DIR / "configs" / "phonetic_probes.csv",
        "--exclude-panel-dir", PANEL_DIR, "--experiment-id", "nb01_gold_internal",
        "--hours", STAGE2_HOURS, "--fit-to-deadline", "--amp", 1,
    ]
    if PHONETIC_STATS and PHONETIC_STATS.is_file():
        args2 += ["--phonetic-stats", PHONETIC_STATS]
    for k, v in STAGE2_ARGS.items():
        args2 += [f"--{k}", str(v)]

    s2_sum = WORK_S2 / "train_summary.json"
    if s2_sum.is_file() and json.loads(s2_sum.read_text()).get("finished"):
        print("Stage 2 already finished:", s2_sum)
    else:
        K.finetune(args2, out=WORK_S2)
    print(json.dumps({k: v for k, v in json.loads(s2_sum.read_text()).items() if k != "history"}, indent=1))
    # ---- Build zero-overhead Model Soups (Stage 1 + Stage 2) and benchmark on dev_franco ----
    SOUP_DIR = K.WORKING / "work_nb01" / "soups"
    SOUP_DIR.mkdir(parents=True, exist_ok=True)
    S2_BEST = WORK_S2 / "best_model.pt"
    S2_SWA = WORK_S2 / "swa_model.pt"
    S2_PICK = S2_SWA if S2_SWA.is_file() else S2_BEST

    K.run([sys.executable, "soup_models.py", "--models", STAGE1_BEST, S2_BEST,
           "--weights", "0.5", "0.5", "--name", "nb01_soup_tmp", "--out", SOUP_DIR / "soup_50_50.pt"])
    K.run([sys.executable, "soup_models.py", "--models", STAGE1_BEST, S2_PICK,
           "--weights", "0.3", "0.7", "--name", "nb01_soup_tmp", "--out", SOUP_DIR / "soup_30_70.pt"])

    cands = {
        "stage1": STAGE1_BEST,
        "stage2_best": S2_BEST,
        "soup_50_50": SOUP_DIR / "soup_50_50.pt",
        "soup_30_70": SOUP_DIR / "soup_30_70.pt",
    }
    if S2_SWA.is_file():
        K.run([sys.executable, "soup_models.py", "--models", STAGE1_BEST, S2_SWA,
               "--weights", "0.5", "0.5", "--name", "nb01_soup_tmp", "--out", SOUP_DIR / "soup_swa_50_50.pt"])
        cands["stage2_swa"] = S2_SWA
        cands["soup_swa_50_50"] = SOUP_DIR / "soup_swa_50_50.pt"

    EVAL = K.WORKING / "eval" / EXP
    jobs = [
        K.eval_job([ckpt], "dev_franco", EVAL / f"{name}_b3", raw_csv=RAW_CSV, panel_dir=PANEL_DIR,
                   extra=["--beam", 3, "--chunk", 240, "--copy-arabic", 0, "--arabic-only", 1])
        for name, ckpt in cands.items()
    ]
    jobs.append(
        K.eval_job([STAGE1_BEST, S2_BEST], "dev_franco", EVAL / "ens_s1_s2_b3",
                   raw_csv=RAW_CSV, panel_dir=PANEL_DIR,
                   extra=["--beam", 3, "--chunk", 240, "--copy-arabic", 0, "--arabic-only", 1])
    )
    K.run_parallel(jobs)

    def dev_cer(tag):
        return json.loads((EVAL / tag / "metrics.json").read_text(encoding="utf-8"))["official"]["CER"]

    best_single_name = min(cands, key=lambda n: dev_cer(f"{n}_b3"))
    BEST_SINGLE = cands[best_single_name]
    print(f"Winning single/soup checkpoint on dev_franco (beam=3): {best_single_name} (CER={dev_cer(best_single_name + '_b3'):.4%})")

    # ---- Fine decoding sweep on winning single/soup checkpoint ----
    DECODE_GRID = [
        ("lp04_b3", ["--beam", 3, "--chunk", 240, "--length-penalty", 0.4, "--phonetic-rerank-weight", 0.0]),
        ("rw05_b3", ["--beam", 3, "--chunk", 240, "--length-penalty", 0.6, "--phonetic-rerank-weight", 0.05]),
        ("lp04_rw05_b3", ["--beam", 3, "--chunk", 240, "--length-penalty", 0.4, "--phonetic-rerank-weight", 0.05]),
        ("rw10_b3", ["--beam", 3, "--chunk", 240, "--length-penalty", 0.6, "--phonetic-rerank-weight", 0.10]),
    ]
    djobs = []
    for dtag, extra in DECODE_GRID:
        ex = list(extra) + ["--copy-arabic", 0, "--arabic-only", 1]
        if "--phonetic-rerank-weight" in ex and float(ex[ex.index("--phonetic-rerank-weight") + 1]) > 0 and PHONETIC_STATS and PHONETIC_STATS.is_file():
            ex += ["--phonetic-stats", PHONETIC_STATS]
        djobs.append(K.eval_job([BEST_SINGLE], "dev_franco", EVAL / f"win_{dtag}", raw_csv=RAW_CSV, panel_dir=PANEL_DIR, extra=ex))
    K.run_parallel(djobs)

    all_tags = [(f"{best_single_name}_b3", 3, 240, 0.6, 0.0)] + [
        (f"win_{t}", int(ex[1]), int(ex[3]), float(ex[5]), float(ex[7])) for t, ex in DECODE_GRID
    ]
    best_tag, WIN_BEAM, WIN_CHUNK, WIN_LP, WIN_RW = min(all_tags, key=lambda it: dev_cer(it[0]))
    print(f"Best decoding config on dev_franco: tag={best_tag} | CER={dev_cer(best_tag):.4%} | beam={WIN_BEAM} chunk={WIN_CHUNK} lp={WIN_LP} rw={WIN_RW}")
    # ---- Export winning single/soup checkpoint to runs/selected_cleaned_raw_ft/best_model.pt & run full audit ----
    win_args = ["--beam", WIN_BEAM, "--chunk", WIN_CHUNK, "--length-penalty", WIN_LP,
                "--phonetic-rerank-weight", WIN_RW, "--copy-arabic", 0, "--arabic-only", 1]
    if WIN_RW > 0 and PHONETIC_STATS and PHONETIC_STATS.is_file():
        win_args += ["--phonetic-stats", PHONETIC_STATS]

    K.run_parallel([
        K.eval_job([BEST_SINGLE], "dev", EVAL / "win_dev_full", raw_csv=RAW_CSV, panel_dir=PANEL_DIR, extra=win_args),
        K.eval_csv_job([BEST_SINGLE], "configs/phonetic_probes.csv", EVAL / "win_phonetic_probes", extra=win_args),
        K.eval_csv_job([BEST_SINGLE], "configs/unseen_sentences.csv", EVAL / "win_unseen12", extra=win_args),
    ])

    export_cmd = [
        sys.executable, "export_model.py", "--model", BEST_SINGLE, "--out", OUT,
        "--beam", WIN_BEAM, "--chunk", WIN_CHUNK, "--length-penalty", WIN_LP,
        "--phonetic-rerank-weight", WIN_RW, "--copy-arabic", 0, "--arabic-only", 1,
        "--name", EXP, "--set-experiment-id", EXP,
        "--metrics", EVAL / best_tag / "metrics.json",
        EVAL / "win_dev_full" / "metrics.json",
        EVAL / "win_phonetic_probes" / "metrics.json",
        EVAL / "win_unseen12" / "metrics.json",
    ]
    if PHONETIC_STATS and PHONETIC_STATS.is_file():
        export_cmd += ["--phonetic-stats", PHONETIC_STATS]
    K.run(export_cmd)

    FINAL_BEST = OUT / "best_model.pt"

    df_tab = pd.DataFrame(K.collect_metrics(EVAL)).sort_values(["panel", "CER"])
    df_tab.to_csv(OUT / "nb01_comparison.csv", index=False)
    print(df_tab)
    print(pd.read_parquet(EVAL / "win_phonetic_probes" / "predictions.parquet")[["ID", "Franco", "Egyptian", "prediction"]])

    print("Stage 2 output", FINAL_BEST)


if __name__ == "__main__":
    main()
