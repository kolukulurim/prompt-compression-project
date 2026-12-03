# HotpotQA prompt compression with two Qwen readers

The evaluator runs separately from `relevance_classifier.ipynb` and `run_experiments.py`. Put `evaluate_qwen_hotpot.py` and `qwen_hotpot_data.py` in the repository root. The evaluator reads the saved answers of the best run in `results/experiments.csv` to verify split reconstruction and writes new results under `results/qwen_hotpot_1500/`. The folder name holds the number of test questions (`N_TEST` in `qwen_hotpot_data.py`). The earlier runs are in `results/qwen_hotpot/` (300 questions) and `results/qwen_hotpot_500/` (500 questions).

## Before running

Use the same CUDA-capable Python environment for the entire run. With a CUDA build of PyTorch installed, install the project requirements and add Sentence Transformers.

```bash
py -3.12 -m pip install -r requirements.txt   # includes sentence-transformers; tested with transformers 5.17.0 and sentence-transformers 6.1.0
py -3.12 -c "import torch; print(torch.cuda.is_available()); print(torch.version.cuda)"
```

The commands use `py -3.12`, as in the main README; on Linux/macOS use `python3.12`. Get the complete `models/minilm-hotpotqa-best/` directory from the machine that ran the best run recorded in `results/experiments.csv`. It should include `best_run.json`, the model config, the tokenizer files, and fine-tuned weights. The repository records this checkpoint as best on dev and excludes its weights. Give `rank` the folder path with `--checkpoint` if it lives elsewhere. The evaluator checks the run, split settings, and files and fingerprints the checkpoint. It uses the checkpoint's own token limit (`MAX_LENGTH` in `best_run.json`: 384 for the current best run, `r4_len384`) and the original notebook's question–passage input format.

The notebook's own `r6_qwen3_4b` run uses a different Qwen model, `Qwen/Qwen3-4B-Instruct-2507`, with the same `r4_len384` cross-encoder but the notebook's prompt and scoring, so its answers are a separate result.

## Run the experiment

Execute the stages in order from the repo root. Each reader command runs one model and exits before the next model loads. Ranking can use CPU with `--device cpu`. If using that option, apply it consistently across ranking stages since timings are hardware-specific.

```bash
py -3.12 evaluate_qwen_hotpot.py prepare
py -3.12 evaluate_qwen_hotpot.py rank --split pilot
py -3.12 evaluate_qwen_hotpot.py pilot --model qwen25
py -3.12 evaluate_qwen_hotpot.py pilot --model qwen3
```

The pilot uses the first three sampled dev questions and the longest sampled dev context by character count, four questions in the reconstructed sample. It covers all six template/selector combinations at k=2, plus full and oracle contexts with the Direct template. Inspect the two `pilot_*_summary.json` files for peak allocated and reserved VRAM, prompt size, and output-cap hits. The two pilot CSVs contain the original generations, extracted answers, selected paragraph indices, and scores. The output cap starts at 64 tokens. If the cap cuts off otherwise valid answers, repeat both pilot runs with a larger `--max-new-tokens` and use the same value for both dev commands and the freeze step. Repetitions that run into the cap are recorded separately from EOS-terminated completions.

```bash
py -3.12 evaluate_qwen_hotpot.py rank --split dev
py -3.12 evaluate_qwen_hotpot.py dev --model qwen25
py -3.12 evaluate_qwen_hotpot.py dev --model qwen3
py -3.12 evaluate_qwen_hotpot.py freeze
```

The dev stage saves 1,200 answers from 100 dev questions (`N_DEV`). The freeze step requires all 1,200, picks a shared template and records its full wording and output cap. Selection uses the mean EM across the four equally sized model/selector combinations, with mean F1 and then declared template order as tiebreakers. A freeze is immutable within an output directory.

```bash
py -3.12 evaluate_qwen_hotpot.py rank --split test
py -3.12 evaluate_qwen_hotpot.py test --model qwen25
py -3.12 evaluate_qwen_hotpot.py test --model qwen3
py -3.12 evaluate_qwen_hotpot.py report
```

The test stage saves 36,000 answers, with 18,000 per reader (1,500 questions × 12 conditions). Each completed ranking and generation is committed to SQLite. Rerun an interrupted command to continue with the same settings, software and hardware. Global `--out PATH` goes before the stage name and selects an independent run directory; the default is `results/qwen_hotpot_1500`. Keep a single command active against an output directory. Stages that add data refuse to run in a folder made with different code, so after changing either `.py` file use a new `--out`. `report` still works in such a folder and recomputes its metrics from the saved answers.

## What to check in the outputs

| File | Contents |
|---|---|
| `question_ids.json` and `prepared.json` | Reconstructed split IDs, the fixed dev and test samples, the pilot IDs, and the versioned dataset and prompt configuration |
| `paragraph_overlap.csv` and `overlap_summary.json` | Per-question and aggregate title and normalized text overlap with all project training contexts |
| `selector_scores.json` | Ten scores and ranked indices per selector and question, top-k indices in original context order, truncation, and uncached ranking time |
| `*_selection.csv` and `*_selector_diagnostics.json` | Selection recall and all-gold rates by k and overlap stratum, plus truncation counts |
| `run_configuration.json` and `frozen.json` | Model and tokenizer revisions, checkpoint hashes, exact chat and instruction templates, precision, hardware, software, and generation settings |
| `dev_template_results.csv` | Per-template EM and F1 across all four configurations and for each configuration |
| `test_answers.csv` and `test_aggregate.csv` | Raw and extracted answers, scores, prompt tokens, fixed and broken answers, latency, and overlap-stratified metrics |
| `primary_comparisons.csv` | Exact paired McNemar tests, Holm adjustment across four k=2 comparisons, and pointwise 95% paired bootstrap intervals for EM differences |
| `accuracy_vs_token_reduction.png` and `interpretation.md` | Complete k curves with full-context and oracle reference points, plus a short results interpretation |

`evaluation.sqlite3` and the files that `prepare` and `rank` rebuild (`prepared.json`, `question_ids.json`, `paragraph_overlap.csv`, `selector_scores.json`) are git-ignored; the other outputs can be committed.

The test sample is the first 1,500 questions of the notebook's seeded test order. Questions with fewer than 10 supplied paragraphs are replaced by the next eligible IDs in the same order; `prepared.json` lists them under `historical_test_replacements`. The first 300 questions of this order were used to choose the notebook's earlier prompt. The template here is chosen on dev only. The earlier 300-question run kept 295 of those IDs, and its overlap counts for 0, 1 and 2 gold paragraph texts seen in project training were 33, 102 and 165.

The dense selector uses normalized vectors and dot products to compute cosine similarity. Its exact title-plus-body embeddings are cached across repeated passages. The cross-encoder scores each of the ten question–paragraph pairs separately, in one batch. The selectors are independent. The dense selector was pretrained for retrieval and the cross-encoder was fine-tuned on project examples, so training and architecture both differ. Both reader models belong to the Qwen family.

Latency is measured at batch size one with a warmup and GPU synchronization, excluding loading and dataset setup. Selector latency bypasses score and embedding caches. Reader latency covers prompt rendering, tokenization, generation, and decoding. Total latency is the sum of these independently measured stages for selected contexts. Full-context latency is reader latency. Oracle has no deployable end-to-end latency. Token reduction uses summed actual prompt tokens relative to the same model and questions in full context. Qwen3 uses its official chat template with thinking disabled and greedy decoding for experimental control. The answer-extraction rule removes tokenizer special tokens and trims whitespace. Additional generated prose stays in the scored answer. An answer counts as an abstention when it is "Insufficient evidence", ignoring case, quotes and a final full stop. The earlier run missed Qwen3's "Insufficient evidence." answers this way; the counts are recomputed from the saved answer text, so rerunning `report` fixes them.
