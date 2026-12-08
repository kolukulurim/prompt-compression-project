"""Run the whole notebook once per experiment ("run"), each time with that run's settings.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

relevance_classifier.ipynb keeps every setting in one cell (Section 0). This script uses papermill to run the
notebook from top to bottom once for every run in RUNS below, with that run's settings swapped in. Each run
saves its executed notebook to experiments/<run>.ipynb (updated after every cell, so you can open it while
it's running) and adds one row to results/experiments.csv (Section 10 of the notebook). Runs that already have
a row are skipped, so after an interruption you just start the script again.

    py -3.12 run_experiments.py              # every run below, in order
    py -3.12 run_experiments.py r2_bs16      # selected runs only
    py -3.12 run_experiments.py --fresh      # new sweep: first move the old results and best model to backups

The notebook runs on the Jupyter kernel "prompt-optimizer-nlp" (see the README). Set NB_KERNEL to use
another one, e.g. NB_KERNEL=python3.

Output (written by the notebook it runs): experiments/<run>.ipynb, one row per run in results/experiments.csv,
results/runs/<run>_answers.csv, <run>_dev_answers.csv and <run>_accuracy_vs_tokens.png, the answer caches
results/e2e_cache_*.jsonl, and the best MiniLM so far in models/minilm-hotpotqa-best/.
Where it fits: the top of the main pipeline. It runs the whole notebook (data, baselines, MiniLM training, answer
test, report) once for every run setting.
"""
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import papermill as pm

# The runs, in order. Each one lists only the settings it changes; everything else keeps the default of the
# notebook's Section 0 configuration cell.
RUNS = {
    # 1. Five MiniLM training runs, all 4 epochs, with different batch sizes, learning rates and input lengths.
    #    (r5_4epochs ran earlier with the same settings as r1_baseline, so there's no separate r5 here.)
    "r1_baseline":        dict(TRAIN_BATCH_SIZE=32, LEARNING_RATE=2e-5, EPOCHS=4, MAX_LENGTH=256),
    "r2_bs16":            dict(TRAIN_BATCH_SIZE=16, LEARNING_RATE=2e-5, EPOCHS=4, MAX_LENGTH=256),
    "r3_bs64_lr4e-5":     dict(TRAIN_BATCH_SIZE=64, LEARNING_RATE=4e-5, EPOCHS=4, MAX_LENGTH=256),
    "r4_len384":          dict(TRAIN_BATCH_SIZE=32, LEARNING_RATE=2e-5, EPOCHS=4, MAX_LENGTH=384),
    "r7_bs64_lr3e-5_4ep": dict(TRAIN_BATCH_SIZE=64, LEARNING_RATE=3e-5, EPOCHS=4, MAX_LENGTH=256, WARMUP_FRAC=0.15),
    # 2. A second answering LLM (reader). It reuses the best MiniLM from above without training, so only the
    #    reader changes. Qwen3-4B needs more GPU memory than SmolLM3 (12.6 GB at its peak), so it gets a hard
    #    14 GB limit and smaller generation batches.
    "r6_qwen3_4b":        dict(TRAIN_MINILM=False, LLM_NAME="Qwen/Qwen3-4B-Instruct-2507", GPU_MAX_GB=14.0,
                               GEN_MAX_BATCH_TOKENS=4096),
    # 3. Madhumita's hard-negative MiniLM (train_relevance_classifier.py, linked with link_hard_negative_model.py),
    #    through the same end-to-end test with SmolLM3. It isn't trained here, so it never replaces the best model.
    "r8_hard_negatives":  dict(TRAIN_MINILM=False, MINILM_DIR="models/minilm-hard-negatives/best"),
    # 4. Two more readers, set up like r6, with thinking off and the memory fixes of reader_memory_fixes.py.
    #    Gemma 4 keeps a big lookup table in CPU RAM so it fits on the GPU. Nemotron gets smaller batches (3,072
    #    tokens): without the mamba_ssm kernels its Mamba layers pad every prompt to a multiple of 256 tokens,
    #    so short prompts take more memory than their length suggests.
    "r9_gemma4_e4b":      dict(TRAIN_MINILM=False, LLM_NAME="google/gemma-4-E4B-it", GPU_MAX_GB=14.0,
                               GEN_MAX_BATCH_TOKENS=4096),
    "r10_nemotron3_nano_4b": dict(TRAIN_MINILM=False, LLM_NAME="nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16",
                                  GPU_MAX_GB=14.0, GEN_MAX_BATCH_TOKENS=3072),
}

ROOT = Path(__file__).resolve().parent  # the repository folder
NOTEBOOK = ROOT / "relevance_classifier.ipynb"  # the notebook every run executes
KERNEL = os.environ.get("NB_KERNEL", "prompt-optimizer-nlp")  # the Jupyter kernel it runs on
EXPERIMENTS_CSV = ROOT / "results" / "experiments.csv"  # one row per finished run
BEST_DIR = ROOT / "models" / "minilm-hotpotqa-best"  # the best MiniLM so far


# Runs that already have a row in results/experiments.csv (these are skipped)
def finished_runs():
    return set(pd.read_csv(EXPERIMENTS_CSV)["run"]) if EXPERIMENTS_CSV.exists() else set()


# --fresh: move the old results and best model aside, so a new sweep starts clean
def start_fresh():
    # Keep the old report and best model as backups instead of deleting them (both are git-ignored)
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    for path in (EXPERIMENTS_CSV, BEST_DIR):
        if path.exists():
            backup = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")
            path.rename(backup)
            print(f"moved {path.relative_to(ROOT)} to {backup.relative_to(ROOT)}")


# 125 seconds -> "2.1 min"
def minutes(seconds):
    return f"{seconds / 60:.1f} min"


if __name__ == "__main__":
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")  # plain HTTP downloads; Xet transfers hung on this machine
    args = sys.argv[1:]
    if "--fresh" in args:
        args.remove("--fresh")
        start_fresh()
    (ROOT / "experiments").mkdir(exist_ok=True)
    names = args or list(RUNS)  # the runs named on the command line, or all of them
    sweep_t0 = time.time()
    for i, name in enumerate(names, 1):
        if name in finished_runs():
            print(f"[{i}/{len(names)}] skip {name}: already in results/experiments.csv")
            continue
        run_t0 = time.time()
        print(f"[{i}/{len(names)}] {name} started at {datetime.now():%H:%M} | {RUNS[name]}", flush=True)
        # The bar shows the notebook's cells; every cell's output is in experiments/<run>.ipynb
        pm.execute_notebook(NOTEBOOK, ROOT / "experiments" / f"{name}.ipynb",
                            parameters={"RUN_NAME": name, **RUNS[name]},
                            kernel_name=KERNEL, cwd=str(ROOT), log_output=False, progress_bar=True)
        print(f"[{i}/{len(names)}] {name} done in {minutes(time.time() - run_t0)} | "
              f"sweep so far {minutes(time.time() - sweep_t0)}", flush=True)
    print(f"All runs done in {minutes(time.time() - sweep_t0)}")
