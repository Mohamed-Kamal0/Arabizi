# Egyptian Arabizi to Arabic · Team 17

The final model is **`models/best_model.pt`**. It produced the predictions in **`submission.csv`**, the exact file originally downloaded as `submission (7).csv`. The demo uses this checkpoint automatically.

Read [the project report](report/Team_17_Final_Report.pdf) for a worked example, training details, results and error analysis.

## Try the demo

Use Python 3.11 to 3.13. Run the following commands from the extracted project directory. On Windows, you can also double-click `Start_Demo.cmd` after installing the dependencies.

```shell
python -m pip install -r code/requirements.txt
python code/demo.py
```

Type `ana 3ayez aroo7 el gam3a bokra` and click **Transliterate**. The expected output is **أنا عايز أروح الجامعة بكرة**. The demo works offline on a CPU once the dependencies are installed. Launch it through `python code/demo.py` (or `Start_Demo.cmd`) rather than `streamlit run code/app.py` directly so PyTorch loads on the main thread before Streamlit starts.

## Verify the hand-in and make predictions

```shell
python code/verify.py --examples
python code/predict.py --text "3andy meeting el sa3a 7" --cpu
python code/predict.py --test-csv data/test.csv --template-csv data/sample_submission.csv --out runs/submission.csv
```

The verifier checks all 5,668 submission IDs, the original Kaggle checksum, the saved model hashes and three short test predictions. The last command generates a fresh CSV in `runs/`. A GPU is recommended for the full test file. Numerical differences across devices can change close beam-search choices. The original competition file remains in the project root.

## Evaluate the results

The winning run was `r00_mean_packed`. Its selection score was 8,520 character edits in 302,376 reference characters. The 224 development documents exclude references with Western digits. The winning checkpoint converts output digits to Arabic-Indic form.

```shell
python code/benchmark.py
```

This runs the final model and both earlier experiments on a separate set of 96 documents. It uses three beams, packed context, full precision and the digits produced by the decoder before conversion. It writes new measurements to `runs/benchmark/`. The included report panel was sampled using Python's `random.Random(17).sample` from the 555 documents in `test_locked_franco` sorted by integer ID.

Use `python code/evaluate_final.py` to run the 224-document development evaluation. Use `python code/evaluate_final.py --sentences --cpu --batch-size 12` to regenerate the 24 diagnostic examples. These commands write to `runs/`.

The recorded Kaggle metrics and submission checksum are in `results/franco10_state.json`. The two evaluation sets are in `data/`. The hidden competition references were unavailable.

## Reproduce the training procedure on Kaggle

The final continuation notebook (with saved Kaggle outputs) is [11_Final_CNN_Continuation.ipynb](notebooks/11_Final_CNN_Continuation.ipynb). The earlier pipeline notebooks are in [experiments/notebooks](experiments/notebooks). Attach `code.zip` to each session where required; rebuild it with `python code/package_code.py` after editing any source files under `code/`. The original course file `dataset.csv` is needed only to train from raw data and is excluded from the upload ZIP.

For prediction only, run `python code/predict.py --test-csv data/test.csv --template-csv data/sample_submission.csv --out runs/submission.csv` with `models/best_model.pt` attached.

| Step | Notebook or script | Saved outputs? | Inputs and outcome |
|---|---|---|---|
| 1 · 00 | `experiments/notebooks/00-advanced-data-cleaning.ipynb` | Yes (12 outputs) | Attach `dataset.csv`. Produces the cleaned dataset folder (`train.parquet`, `train_gold.parquet`, `val.parquet`, `phonetic_stats.json`). |
| 2a · 05a (from scratch) | `experiments/notebooks/character-cnn-with-cleaned.ipynb` | Yes (8 outputs) | `recommended` mode (`RESUME_FROM_DIR = None`, random initialization, no pretrained weights) on the cleaned data. Because the planned 19-epoch schedule over ~6.2M segments was too large for one Kaggle session (epoch 1 took 6.62 hours / 20,292 steps, 3.3624% CER on 51,652 cleaned validation rows), training was stopped early in epoch 2 and saved as `experiments/models/model_05_base.pt` ([Kaggle notebook](https://www.kaggle.com/code/mohamedkamal00/character-cnn-with-cleaned)). |
| 2b · 05 (fine-tune) | `experiments/notebooks/fine-tuning-from-the-best-cleaned-character-cnn.ipynb` | Yes (63 outputs) | Fine-tunes strictly from our own `model_05_base.pt` checkpoint (same tokenizer and dataset/split fingerprint) on the same cleaned data to produce `experiments/models/model_05.pt` (2.8418% CER on 51,652 cleaned rows; 5.4056% CER on the 96-doc report panel). |
| 3 · 09 | `experiments/notebooks/fine-tune-05-on-cleaned-franco-to-arabic-pairs.ipynb` | Source only | Fine-tunes `model_05.pt` for Experiment 09 (Franco-view variant used as the Kaggle parent of Stage 1; the saved `experiments/models/model_09.pt` benchmark checkpoint was produced from the same setup with original references, `8.3125%` CER on 1,024 rows / `5.3679%` CER on the 96-doc report panel). |
| 4 · Stage 1 & 2 | `experiments/notebooks/final-model.ipynb` (or `code/train_stages.py --stage 1` / `--stage 2`) | Yes (9 outputs) | Covers raw-target fine-tuning on 6,213,259 retained segments: Stage 1 (72,200 steps, 8.88 h; `results/stage1.json`, reused automatically when attached) and Stage 2 low-LR continuation (22,925 steps, 3.07 h; `results/stage2.json`) plus the 30/70 weight soup (`4.3884%` CER on 227 dev docs; `4.3859%` with `length_penalty=0.4`). |
| 5 · Experts & final | `notebooks/11_Final_CNN_Continuation.ipynb` (or `code/train_experts.py`) | Yes (7 outputs) | Trains/recovers the `matched` and `rare` branches from Stage 2, averages them 50/50, selects `r00_mean_packed` (`2.8177%` CER on 224 dev docs), and writes `submission.csv` (5,668 rows). If re-running `11_Final_CNN_Continuation.ipynb` after December 16, 2026, set `STOP_CAIRO = None`. |

> **No pretrained models or external data:** Every checkpoint in this lineage starts from random initialization in Experiment 05a (`model_sources: []`, trained exclusively on the competition dataset via Experiment 00). Subsequent "fine-tuning" steps resume strictly from our own earlier checkpoints.

These stages run in separate Kaggle GPU sessions (T4 ×2). A fresh training run may differ slightly from the saved run because training is time-limited. The current cleaning pipeline explicitly reserves the IDs used in the reporting and selection panels. Use a consistent dataset fingerprint throughout a fresh training run.

To reproduce Stages 1, 2, or the `matched`/`rare` branch training from the command line, run `python code/train_stages.py --stage 1 --init ... --raw ... --cleaned ...`, `python code/train_stages.py --stage 2 ...`, or `python code/train_experts.py --init ... --raw ... --test ... --out ...`. The original `matched` and `rare` branch weights and training cache stay in Team 17's private `franco_resume10` input; to check the exact weight average against that archive, run `python code/verify.py --parents /path/to/franco_resume10.zip`.

## Experiments

The `experiments/` folder holds the notebooks listed above (`experiments/notebooks/`), the earlier checkpoints `model_05_base.pt`, `model_05.pt`, and `model_09.pt` (`experiments/models/`), and their training histories, run spec, and validation records (`experiments/results/`). Only the selected final model (`best_model.pt`) lives in `models/`.
