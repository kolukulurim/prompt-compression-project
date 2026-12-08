"""Make Madhumita's hard-negative MiniLM usable by the notebook and Anupama's evaluator.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

train_relevance_classifier.py saves its model together with its own report files. The notebook (with
TRAIN_MINILM = False and MINILM_DIR set to that model) and Anupama's evaluator expect a best_run.json next to
the model instead, like the one in models/minilm-hotpotqa-best. This script writes that file from the training
reports, with the setting names the notebook uses. It never overwrites an existing best_run.json.

    py -3.12 link_hard_negative_model.py --training-dir models/minilm-hard-negatives --run-name r8_hard_negatives

Output: best_run.json inside the trained model folder (ours: models/minilm-hard-negatives/best/).
Where it fits: step 5 of Madhumita's pipeline, the bridge back to the main pipeline. After it,
`run_experiments.py r8_hard_negatives` tests her model end to end in the notebook.
"""
import argparse
import json
from pathlib import Path


# Read the training reports and write best_run.json next to the best model
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--training-dir", required=True, help="--output-dir of train_relevance_classifier.py")
    parser.add_argument("--run-name", required=True, help="name the notebook reports as minilm_from_run")
    parser.add_argument("--split-config", default="data/model_pairs/split_config.json",
                        help="written by prepare_relevance_data.py")
    parser.add_argument("--eval-batch-size", type=int, default=512, help="notebook scoring batch size")
    args = parser.parse_args()

    # The training reports and split settings this file is built from
    training_dir = Path(args.training_dir)
    best_dir = training_dir / "best"
    report = json.loads((training_dir / "training_report.json").read_text(encoding="utf-8"))
    best_epoch = json.loads((training_dir / "best_epoch.json").read_text(encoding="utf-8"))
    provenance = json.loads((training_dir / "input_provenance.json").read_text(encoding="utf-8"))
    split = json.loads(Path(args.split_config).read_text(encoding="utf-8"))
    config = report["config"]
    if not (best_dir / "config.json").is_file():
        parser.error(f"No saved model in {best_dir}")

    best_run = {
        # The keys the notebook checks (the split) and copies (the MiniLM settings), with its names
        "run": args.run_name,
        "dev_metric": best_epoch["dev"]["all_gold_at_k"],  # dev top-k, the measure the notebook ranks runs by
        "SEED": split["seed"],
        "SAMPLE_FRAC": split["sample_frac"],
        "TEST_FRAC": split["test_frac"],
        "DEV_FRAC": split["dev_frac"],
        "MAX_LENGTH": report["max_length"],
        "TRAIN_BATCH_SIZE": config["batch_size"],
        "EVAL_BATCH_SIZE": args.eval_batch_size,
        "EPOCHS": config["epochs"],
        "LEARNING_RATE": config["learning_rate"],
        "WARMUP_FRAC": config["warmup_fraction"],
        "TRAIN_FRAC": 1.0,  # every training pair is used
        "BEST_METRIC_K": config["selection_k"],
        "TRAIN_MINILM": True,  # a trained checkpoint, as Anupama's evaluator requires
        # Where the model came from
        "best_epoch": best_epoch["epoch"],
        "trained_with": "train_relevance_classifier.py",
        "base_model": provenance["base_model"],
        "training_seed": config["seed"],
        "hard_negatives": {key: provenance.get(key) for key in
                           ("method", "mined_count", "hard_negative_weight", "mined_hard_negatives")},
    }
    # Save it next to the model, never over an existing one
    path = best_dir / "best_run.json"
    if path.exists():
        parser.error(f"{path} already exists; it is not overwritten")
    path.write_text(json.dumps(best_run, indent=2), encoding="utf-8")
    print(json.dumps(best_run, indent=2))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
