# Prompt Compression with Relevance Maintainer

NLP (CS6120) project by **Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur**. Long prompts are expensive and mostly noise. We train a **relevance classifier** that scores each context paragraph against the question, so a prompt can be cut to its top-*k* paragraphs **without losing what is needed to answer it**.

**Main result** (1,500-question run on 2026-12-01, HotpotQA, best MiniLM `r4_len384`): the fine-tuned MiniLM keeps both gold paragraphs in its top 2 for **90.0%** of test questions (BM25: 25.9%). Cutting the prompt to those 2 paragraphs removes **76–77% of the tokens** and **raises** answer accuracy for three of our four readers, on 1,500 test and 1,500 dev questions, all significant after correction (McNemar + Holm): SmolLM3-3B 49.8% → 55.8% EM on test (+6.0), Qwen3-4B +3.7 and Gemma 4 E4B +8.7. The best reader is **Nemotron 3 Nano 4B**: 77.1% with the full prompt, only 1 point below its oracle, so distractors barely hurt it and its top 2 costs 2.4 points on test (3.1 on dev). Its top 4 matches the full prompt with **59% fewer tokens**, at 77.9%, the best test EM of any compressed prompt (only its oracle, at 78.1%, does better). Each correct answer costs **4–5× fewer prompt tokens** at k = 2. Anupama's evaluator finds +9.9 and +11.7 points with two Qwen readers. Madhumita's hard-negative training reaches the same level (90.3% dev top-2 vs 90.5%), but not higher.

## Overview

| Section | Content |
|---|---|
| 0 | **Experiment configuration:** every setting in one papermill `parameters` cell, plus the `⏱` cell timer |
| 1–2 | Install dependencies, download and inspect HotpotQA |
| 3–4 | Whole dataset (97,852 questions), **80/20 train/test split by question** with a 5% dev set held out of train, expanded into paragraph pairs |
| 5 | Baseline: TF-IDF + logistic regression |
| 6 | Export 66 random questions to Excel for manual review |
| 7 | Baseline: BM25 ranking |
| 8 | Fine-tune the `cross-encoder/ms-marco-MiniLM-L-6-v2` cross-encoder, compare all models, compression demo |
| 9 | **End-to-end test:** a local LLM (`SmolLM3-3B`, or another reader per run) answers 1,500 test questions from full, oracle, random, BM25 and MiniLM prompts (k = 1–5). Exact Match / F1 against tokens saved, with McNemar significance tests |
| 9b | The same tests on the dev questions |
| 10 | **Report:** every setting, metric and timing → `results/experiments.csv`; only the best MiniLM is kept |
| 11 | **Wrap-up:** key numbers for every run, the four readers side by side and Anupama's evaluator, two summary charts and a short summary of the findings. It only reads saved results, so it can run on its own |

Everything is in [`relevance_classifier.ipynb`](relevance_classifier.ipynb). [`run_experiments.py`](run_experiments.py) runs the whole notebook once per hyper-parameter setting. Anupama's separate evaluator, [`evaluate_qwen_hotpot.py`](evaluate_qwen_hotpot.py), compares our fine-tuned MiniLM with a dense selector using two Qwen readers (see *Results*). Madhumita's hard-negative pipeline ([`relevance_model.py`](relevance_model.py) and the scripts next to it) trains the same MiniLM with extra weight on the most convincing distractors (see *Hard-negative mining*).

### Pipeline at a glance

1. **Data** (Sections 1–4): HotpotQA's distractor setting, split by question into train / dev / test, then one row per (question, paragraph) pair.
2. **Baselines** (Sections 5, 7): TF-IDF + logistic regression, and BM25.
3. **Relevance model** (Section 8): fine-tune the MiniLM cross-encoder. `run_experiments.py` runs the notebook once per setting and keeps the model with the best dev top-2.
4. **Compression and answer test** (Sections 9, 9b): keep each question's top-k paragraphs, let a reader LLM answer, and compare EM / F1 and prompt tokens with the full prompt (McNemar tests).
5. **Report** (Sections 10–11): one row per run in `results/experiments.csv`, then the wrap-up and charts.

Two side pipelines use the same split:

- **Madhumita's hard negatives:** `prepare_relevance_data.py` → `mine_hard_negatives.py` → `train_relevance_classifier.py` → `evaluate_relevance_classifier.py` → `link_hard_negative_model.py`, then the notebook tests her model as `r8_hard_negatives`.
- **Anupama's evaluator:** `evaluate_qwen_hotpot.py` compares our MiniLM with a dense retriever, using two Qwen readers.

## Metrics

**(A) Relevance model:** does it keep the right paragraphs?

| Metric | What it tells us |
|---|---|
| **Accuracy** | Share of paragraphs classified correctly. Misleading on its own: 80% are distractors, so dropping everything scores 80%. |
| **Precision** | Of the paragraphs kept, the share that were needed. Higher → more compression. |
| **Recall** | Of the paragraphs needed, the share that were kept. Higher → the evidence survives. Matters most: a dropped paragraph can make the answer impossible, an extra one only costs tokens. |
| **F1** | Balance of precision and recall. |
| **ROC-AUC** | Ranking quality without a threshold (0.5 = random, 1.0 = perfect). |
| **All gold in top-k** | Share of questions with every gold paragraph in the top k of 10. **Our main compression metric**: k = 2 keeps 20% of the context. |

**(B) End-to-end:** does the LLM still answer correctly from the compressed prompt, and how much smaller is it?

| Metric | Meaning |
|---|---|
| **EM / answer F1** | Exact Match, and word-overlap partial credit, against the gold answer (not the classification F1 above). |
| **Token reduction** | Share of prompt tokens removed compared with the full prompt. |
| **EM retained** | Condition EM ÷ full-prompt EM. Above 100% = the compressed prompt scored higher. |
| **Answer preservation** | Of the questions the full prompt got right, the share still right after compression. |
| **Wrong → right / right → wrong** | Questions the compressed prompt got right where the full prompt was wrong, and the other way round. |
| **Tokens per correct answer** | Prompt tokens ÷ correct answers. Lower is better. |
| **p-value / 95% CI** | McNemar's test on the same questions: is an EM difference bigger than luck, and in what range does the real change probably lie? |

A good compressor shows **high token reduction with high answer preservation and few answers going right → wrong**.

---

## Approach

```
                 ┌──────────────────────── OUR PROJECT ─────────────────────────┐
question  ──┐    │                                                              │
            ├──► │  Relevance model scores every paragraph against the question │
10 paragraphs┘   │  → keep the top-k (e.g. k = 2) → put them back in order      │
                 └───────────────────────────────┬──────────────────────────────┘
                                                 │  compressed prompt (~76% fewer tokens)
                                                 ▼
                                   Answering LLM reads it → writes the answer
```

There are two separate models: the **relevance model** we train (it only scores paragraphs), and the **answering LLM** (Section 9) that reads the compressed prompt.

### Data and splits (Sections 1–4)

- [HotpotQA](https://huggingface.co/datasets/hotpotqa/hotpot_qa), `distractor` config: each question comes with **10 paragraphs, 2 gold and 8 distractors** picked for word overlap with the question. A paragraph is relevant if its title is in `supporting_facts`. The supporting sentences average ~56 words against ~887 for the full context (~138 for the two gold paragraphs), so **only about 6% of each prompt is the actual evidence**.
- Two question types:
  - **Comparison** ("Which airport is in Maine, A or B?"): both entities are in the question, so word matching finds them.
  - **Bridge** ("What nationality was James Henry Miller's wife?"): the second-hop paragraph (about Peggy Seeger) never mentions Miller. This is the hard case.
- `train` (90,447) + `validation` (7,405) = 97,852 questions, split **80/20 by question**, with **5% of train held out as dev**: ≈74.4k train, ≈3.9k dev, ≈19.6k test. The seed is fixed (`SEED = 42`), so every run uses the same questions. Dev is never used for training: it picks the best run and repeats the tests as a second check (Section 9b).
- Each question becomes one `(qid, question, paragraph, label)` row per paragraph, usually 10 (a few questions have fewer): 739,809 train, 39,017 dev and 194,541 test pairs, 20% positive.

### Baselines (Sections 5, 7)

- **TF-IDF + logistic regression:** element-wise product of the question and paragraph TF-IDF vectors (uni/bigrams, fitted on train only) plus their cosine similarity, `class_weight="balanced"`. Word overlap only.
- **BM25:** unsupervised (`k1 = 1.5`, `b = 0.75`), with IDF computed over the whole dataset. Scored on the test questions like the other models, and on the whole dataset as a check.

### Manual review sheet (Section 6)

`data/hotpotqa_66_manual_review.xlsx` holds 66 random questions with their evidence sentences, all 10 paragraphs tagged **★ RELEVANT** or *distractor*, and an empty `notes` column. The notebook never overwrites it.

### MiniLM cross-encoder (Section 8)

`cross-encoder/ms-marco-MiniLM-L-6-v2` is already trained for query–passage relevance on MS MARCO, small (6 layers, ~22M parameters) and fast. Speed matters because a compressor scores every chunk of every prompt.

1. **Zero-shot test**: how much MS MARCO training helps on its own.
2. **Fine-tuning** on ~740k pairs: weighted BCE (`pos_weight` ≈ 4), AdamW (LR 2e-5), 10% warm-up then linear decay, gradient clipping, bf16 + TF32.
3. **Comparison** with TF-IDF and BM25 on the same test questions, plus the dev score used to pick the best run.
4. **Compression demo** on one real prompt.

Ranking is evaluated by keeping the top *k* of 10 paragraphs and checking that **both** gold paragraphs survived.

### End-to-end answer test (Sections 9, 9b)

"All gold in top-k" is a proxy, so we also check whether the answer is still right. For 1,500 test questions, and again for 1,500 dev questions (`N_EVAL_QUESTIONS`), the **same LLM gets the same instruction** with different contexts.

| Condition | Context | Purpose |
|---|---|---|
| `full` | all 10 paragraphs | reference |
| `oracle` | the 2 gold paragraphs | ceiling |
| `random@k` | k random paragraphs | floor |
| `bm25@k` | BM25's top k | word-overlap baseline |
| `minilm@k` | MiniLM's top k | **our model** |

Each `@k` runs at k = 1–5: 17 conditions × 1,500 questions = 25,500 answers per question set. With 1,500 questions the 95% CI of an EM difference is about ±2–2.5 points, so gains of 2–3 points can still be uncertain.

**Answering LLM.** `HuggingFaceTB/SmolLM3-3B`, local, bf16, greedy decoding, thinking mode off, and `/system_override` to keep the date out of the prompt. It replaced `Qwen/Qwen3-4B-Instruct-2507` (run 0), which ran out of memory on a 16 GB card. With the memory fixes below, three more readers run on the same prompts: Qwen3-4B (`r6_qwen3_4b`), Gemma 4 E4B (`r9_gemma4_e4b`) and Nemotron 3 Nano 4B (`r10_nemotron3_nano_4b`), all with thinking off.

**Prompt wording.** In an early check on the first 300 test questions, SmolLM3 took our first instruction too literally and answered "yes" / "no" to 168 questions that weren't yes/no questions. We A/B tested three versions:

| Instruction | Oracle EM | Oracle F1 | Full EM | Full F1 | Wrong yes/no (oracle) |
|---|---|---|---|---|---|
| original ("a short phrase, yes, or no") | 28.3% | 32.6% | 36.0% | 47.2% | 168 |
| "if yes/no question, yes/no; otherwise a short phrase" | 57.7% | 67.7% | 45.0% | 56.8% | 31 |
| **"shortest phrase from the context; yes/no only for yes/no questions"** (used) | **58.3%** | **70.2%** | **48.0%** | **58.2%** | **7** |

*The A/B test used 300 test questions (the first 300 of the 1,500), so the wording was picked on test data. The dev check in Section 9b (questions never used for the A/B) gives similar results, so the choice does not seem to have inflated the test numbers.*

**GPU memory.** Run 0 crashed with CUDA OOM when Windows started spilling VRAM into system RAM. The fixes:
- **Token-budget batching:** a batch closes at `GEN_BATCH_SIZE` (16) prompts or `GEN_MAX_BATCH_TOKENS` (16,384; 4,096 for Qwen3-4B and Gemma 4, 3,072 for Nemotron) tokens, whichever comes first.
- **Hard VRAM cap:** free VRAM at start-up minus `GPU_HEADROOM_GB` (1 GB), or `GPU_MAX_GB` if lower (14 GB for the three larger readers). PyTorch never goes over it, so VRAM can't spill.
- **Automatic retry:** a batch that runs out of memory is split in half and retried.

**Caching.** Answers are cached in `results/e2e_cache_<model>.jsonl`, keyed by a hash of the prompt and the generation settings. A prompt is generated once across all runs, and interrupted runs resume. The settings include the `transformers` version, so a library upgrade regenerates every answer.

**Scoring** uses the official HotpotQA EM / F1 with standard answer normalisation.

### Hyper-parameter sweep (Section 10, `run_experiments.py`)

[`run_experiments.py`](run_experiments.py) uses [papermill](https://papermill.readthedocs.io) to run the whole notebook once per setting. Every run of the current sweep trains for 4 epochs (the previous sweep used 1–2) and answers 1,500 questions per set:

| Run | Batch | LR | Epochs | Max len | Status |
|---|---|---|---|---|---|
| `r1_baseline` | 32 | 2e-5 | 4 | 256 | done |
| `r2_bs16` | 16 | 2e-5 | 4 | 256 | done |
| `r3_bs64_lr4e-5` | 64 | 4e-5 | 4 | 256 | done |
| **`r4_len384`** | 32 | 2e-5 | 4 | 384 | **done, best on dev** |
| `r7_bs64_lr3e-5_4ep` | 64 | 3e-5 | 4 | 256 (warm-up 15%) | done |
| `r6_qwen3_4b` | best run's MiniLM, reader `Qwen3-4B-Instruct-2507` | | | | done |
| `r8_hard_negatives` | Madhumita's hard-negative MiniLM (`MINILM_DIR`), reader SmolLM3-3B | | | | done (see *Hard-negative mining*) |
| `r9_gemma4_e4b` | best run's MiniLM, reader `google/gemma-4-E4B-it` | | | | done |
| **`r10_nemotron3_nano_4b`** | best run's MiniLM, reader `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | | | | **done, best reader** |
| `r5_4epochs` (reference) | 32 | 2e-5 | 4 | 256 | done earlier with 1,300 questions |

`r5_4epochs` has the same settings as `r1_baseline` and ran earlier with 1,300 questions. `r1_baseline` repeats it, so this sweep has no separate r5 run. The sweep first ran on 2026-11-28 and again on 2026-11-30, both with 500 questions per set, then a third time on 2026-12-01 with 1,500 questions and every sweep MiniLM retrained. Each time it started with `--fresh` (see *Setup*), which moves the old rows and best model to backups (`results/experiments.backup_<date>.csv`). So every run in `results/experiments.csv` uses 1,500 questions, and the best model was picked among the new runs.

All runs share the same split, 1,500 evaluation questions per set, k = 1–5 and SmolLM3-3B as the reader, except `r6_qwen3_4b`, `r9_gemma4_e4b` and `r10_nemotron3_nano_4b`. These three do not train: they reuse the best MiniLM (`TRAIN_MINILM = False`) and only swap the reader, under a 14 GB VRAM limit, with the same prompts and thinking off. `r8_hard_negatives` does not train either: it reuses the saved model in `MINILM_DIR`, Madhumita's checkpoint, and keeps SmolLM3 as the reader.

Two memory fixes in [`reader_memory_fixes.py`](reader_memory_fixes.py) apply only to Gemma 4 and Nemotron, so the other readers run exactly as before:

- **Attention:** this Windows build of PyTorch has no flash-attention kernel. For an unpadded prompt, SDPA's grouped-query mode then falls back to building the full attention matrix (5.5 GB for a 3,900-token prompt). The fix repeats the key/value heads first, so SDPA uses its memory-efficient kernel.
- **Mamba layers (Nemotron):** transformers' PyTorch fallback needs 18 GB for one 1,500-token prompt. With `mamba_ssm` installed, its two Triton kernels (the chunk scan and the state update) are used instead. `mamba_ssm` normally needs a CUDA build, but these two kernels don't, so it is installed without one (optional lines in `requirements.txt`). Without it, the fix does the same maths with `einsum`. All three versions (the fallback, the `einsum` scan and the kernels) give the same results up to bf16 rounding: on 80 test prompts the kernels and the `einsum` scan gave the same answer for 79. The kernels are faster and need less memory (see *Compute and run times*); `r10_nemotron3_nano_4b` ran with them.

Gemma 4 E4B also keeps its 2.8B-parameter per-layer embedding table in CPU RAM (Section 9), so only about 5.1B of its 7.9B parameters go to the GPU (9.6 GB of VRAM). Nemotron uses 3,072-token batches, because without the kernels its Mamba layers pad every prompt in a batch to a multiple of 256 tokens.

Each run writes `experiments/<run>.ipynb`, one row in `results/experiments.csv`, and `results/runs/<run>_answers.csv`, `<run>_dev_answers.csv` and `<run>_accuracy_vs_tokens.png`.

**Model selection:** each run's MiniLM is compared with the best so far on **dev** top-2 (`models/minilm-hotpotqa-best/best_run.json`). The winner is kept and the rest deleted. Test never influences the choice.

### Hard-negative mining (Madhumita)

Most of the paragraphs MiniLM still misses belong to bridge questions, where a distractor looks more relevant than the second gold paragraph (see the BM25 example in Section 7). Madhumita's pipeline trains the same MiniLM to pay extra attention to exactly those convincing distractors, the *hard negatives*. It runs as separate scripts next to the notebook. Mining never changes a label: a mined hard negative is always one of HotpotQA's own distractors. Extra negatives from outside the data are only accepted after a person has reviewed them (`--hard-negatives`).

| Step | Script | What it does |
|---|---|---|
| 1 | [`prepare_relevance_data.py`](prepare_relevance_data.py) | Writes the notebook's exact train / dev / test split (same seed and steps) as JSONL pairs, without training anything |
| 2 | [`mine_hard_negatives.py`](mine_hard_negatives.py) | For each of N random training questions (`--questions`), picks the distractor that scores highest, by word overlap or by a trained MiniLM (`--checkpoint`). `--strategy random` picks random distractors as a control |
| 3 | [`train_relevance_classifier.py`](train_relevance_classifier.py) | Fine-tunes MiniLM with 3× loss weight on the mined distractors (`--hard-negative-weight`), and keeps the epoch with the best dev top-2, never test |
| 4 | [`evaluate_relevance_classifier.py`](evaluate_relevance_classifier.py) | Scores a saved checkpoint on dev or test: all gold in top-k, precision, recall, F1 and a split by question type. It refuses to run if the questions overlap the checkpoint's training split |
| – | [`budget_compressor.py`](budget_compressor.py) | Keeps the best-scoring paragraphs that fit a token budget, instead of a fixed k |
| 5 | [`link_hard_negative_model.py`](link_hard_negative_model.py) | Writes `best_run.json` next to the trained checkpoint, so the notebook (`TRAIN_MINILM = False` with `MINILM_DIR`) and Anupama's evaluator can use it |

[`relevance_model.py`](relevance_model.py) holds the shared model, training and metric code. Three test files cover the pipeline with 23 offline tests.

```bash
py -3.12 prepare_relevance_data.py --output-dir data/model_pairs
py -3.12 mine_hard_negatives.py --train-pairs data/model_pairs/train.jsonl --output data/hard_negatives_20k.jsonl --checkpoint models/minilm-hotpotqa-best --questions 20000 --device cuda
py -3.12 train_relevance_classifier.py --train-pairs data/model_pairs/train.jsonl --dev-pairs data/model_pairs/dev.jsonl --mined-hard-negatives data/hard_negatives_20k.jsonl --output-dir models/minilm-hard-negatives --epochs 4 --device cuda
py -3.12 link_hard_negative_model.py --training-dir models/minilm-hard-negatives --run-name r8_hard_negatives
py -3.12 evaluate_relevance_classifier.py --checkpoint models/minilm-hard-negatives/best --pairs data/model_pairs/test.jsonl --split test --output-dir results/r8_hard_negatives_test --device cuda
py -3.12 run_experiments.py r8_hard_negatives   # the notebook's end-to-end test with this model
py -3.12 -m pytest -q test_relevance_model.py test_hard_negative_pipeline.py test_budget_compressor.py
```

- **Our settings:** 20,000 random training questions (27% of them). Each one gives its hardest distractor as scored by our best MiniLM, read at its own `MAX_LENGTH` from `best_run.json`. 57 of those questions have no distractor, so there are 19,943 hard negatives. Training uses 3× weight on them, 4 epochs on the GPU, batch 32, LR 2e-5 and `MAX_LENGTH = 256`. That matches `r1_baseline` (her script trains in fp32 instead of bf16), so the hard negatives are the main change. These are also the scripts' defaults; the device defaults to the GPU when there is one.
- Everything for this model uses one name, `r8_hard_negatives`: the run in `run_experiments.py`, the `run` in its `best_run.json` and the `results/r8_hard_negatives_*` evaluation folders. The model itself goes to `models/minilm-hard-negatives/best`.
- Every script refuses to overwrite an earlier output, so each run needs a new output path. The pair exports and mined files are large (`train.jsonl` is several hundred MB) and are git-ignored.

**Result** (trained for the Nov 30 run, end-to-end test from the 1,500-question run on 2026-12-01). Dev top-2 rose every epoch (87.9%, 89.2%, 89.9%, 90.3%), so epoch 4 was kept.

| Model | Dev top-2 | Test top-2 | Test top-3 | Test top-2, bridge / comparison | Top-2 misses, bridge / comparison | EM `minilm@2` test / dev |
|---|---|---|---|---|---|---|
| `r1_baseline` (same settings, no hard negatives) | 90.45% | 89.77% | 95.93% | 87.42% / 99.53% | 1,985 / 18 | 55.9% / 55.7% |
| **`r4_len384`** (best) | **90.50%** | **89.97%** | **95.94%** | 87.68% / 99.50% | 1,944 / 19 | 55.8% / 55.3% |
| `r8_hard_negatives` (Madhumita) | 90.27% | 89.59% | 95.79% | 87.19% / 99.58% | 2,022 / 16 | 55.8% / 55.4% |

*Top-k on the notebook's 3,915 dev and 19,571 test questions; EM on the 1,500-question sets with SmolLM3-3B. Her own evaluation script gives 90.32% dev and 89.58% test top-2 for the same checkpoint (`results/r8_hard_negatives_dev/` and `_test/`). The small gap comes from scoring in fp32 there and bf16 in the notebook. Her model was not retrained for the 1,500-question run, so its top-k values are unchanged.*

- **The hard negatives did not improve the ranking.** Against `r1_baseline`, its twin without them, dev top-2 is 0.18 points lower (7 of 3,915 questions) and test top-2 0.18 points lower (35 of 19,571). Bridge questions, the target, have slightly more misses (2,022 vs 1,985); comparison questions slightly fewer.
- **End to end it matches the other runs.** `minilm@2` raises EM from 49.8% to 55.8% on test (+6.0 points, 95% CI +3.6 to +8.4, Holm p < 0.001) and from 50.5% to 55.4% on dev (+4.9, p < 0.001). Against `r1_baseline` directly, the two models score differently on only 23 of the 1,500 test questions at k = 2 (11 better, 12 worse, McNemar p = 1.0) and on 19 of the 1,500 dev questions (7 better, 12 worse, p = 0.36).
- **Likely reason:** the notebook's fine-tuning already trains on every distractor of every training question, so the hardest one is already in the data. A 3× weight on one distractor for 27% of the questions changes little. Mining more than one per question, a higher weight, or distractors from other questions are the obvious next things to try.

---

## Results

All numbers come from `results/experiments.csv` (best run `r4_len384`, 1,500 evaluation questions per set) unless a note says otherwise. They come from the 1,500-question run on 2026-12-01 (Python 3.12.10, transformers 5.17.0), which ran every sweep run, `r6_qwen3_4b`, `r8_hard_negatives`, `r9_gemma4_e4b`, Anupama's evaluator and `r10_nemotron3_nano_4b` in one go. Each run's executed notebook is in `experiments/<run>.ipynb`; the saved outputs of [`relevance_classifier.ipynb`](relevance_classifier.ipynb) are from `r4_len384`. The results of `r5_4epochs` (1,300 questions) and of the previous sweep are kept further down.

### Relevance models (19,571 test questions)

| Model | Top-2 | Top-3 | Top-4 | Top-5 | ROC-AUC | Accuracy | Precision | Recall | F1 | Dev top-2 |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 19.1% | 29.4% | 37.8% | 44.9% | 0.642 | 0.658 | 0.306 | 0.555 | 0.395 | 18.5% |
| BM25 (unsupervised) | 25.9% | 37.6% | 45.0% | 51.2% | 0.667 | – | – | – | – | 25.4% |
| MiniLM zero-shot (MS MARCO only) | 44.2% | 58.1% | 66.2% | 71.7% | 0.813 | 0.724 | 0.404 | 0.776 | 0.531 | 43.1% |
| **MiniLM fine-tuned** | **90.0%** | **95.9%** | **97.8%** | **98.9%** | **0.991** | **0.962** | **0.896** | **0.919** | **0.908** | **90.5%** |

*Top-k = share of questions with both gold paragraphs in the top k of 10. Classification metrics are for the relevant class at p ≥ 0.5; BM25 has no probability. Dev = the 3,915 dev questions. On the whole dataset (97,852 questions) BM25 scores 25.6% / 37.1% / 44.8% / 51.0%, ROC-AUC 0.666.*

- The trivial "all irrelevant" model scores **79.9%** accuracy. TF-IDF and zero-shot MiniLM score below that, but they are still far more useful (55% and 78% recall vs 0%). Only the fine-tuned model is strong on every measure.
- Word-overlap methods plateau because HotpotQA's distractors were picked for word overlap: BM25 keeps all the evidence in only half the prompts even at top-5. The fine-tuned cross-encoder does it in the top 2 for 90% of questions.
- Dev and test agree within 1.5 points for every model.

**Bridge vs comparison questions (test):**

| Model | Question type | Questions | Top-2 | Top-3 | Top-4 | Top-5 |
|---|---|---|---|---|---|---|
| BM25 | bridge | 15,779 | 25.1% | 35.8% | 42.6% | 48.3% |
| BM25 | comparison | 3,792 | 29.3% | 45.1% | 55.1% | 63.4% |
| **MiniLM fine-tuned** | bridge | 15,779 | **87.7%** | **95.0%** | **97.3%** | **98.6%** |
| **MiniLM fine-tuned** | comparison | 3,792 | **99.5%** | **100.0%** | **100.0%** | **100.0%** |

- **Almost every remaining miss is a bridge question:** 1,944 of the 1,963 questions that lose a gold paragraph at top-2, and 793 of 794 at top-3. The hard part is the second-hop paragraph that shares few words with the question.

### Sweep results (4 epochs, 1,500 questions)

| Run | Batch | LR | Max len | **Dev top-2** | Dev top-2 at 1 epoch (previous sweep) | Test top-2 | Test top-3 | F1 | Final loss | EM `minilm@2` test / dev |
|---|---|---|---|---|---|---|---|---|---|---|
| `r1_baseline` | 32 | 2e-5 | 256 | 90.45% | 87.46% | 89.77% | 95.93% | 0.907 | 0.175 | 55.9% / 55.7% |
| `r2_bs16` | 16 | 2e-5 | 256 | 90.04% | 88.56% | 89.99% | 95.88% | 0.909 | 0.248 | 55.8% / 55.5% |
| `r3_bs64_lr4e-5` | 64 | 4e-5 | 256 | 90.22% | 88.58% | 89.70% | 95.92% | 0.907 | 0.132 | 56.1% / 55.6% |
| **`r4_len384`** (best) | 32 | 2e-5 | 384 | **90.50%** | 87.92% | 89.97% | 95.94% | 0.908 | 0.172 | 55.8% / 55.3% |
| `r7_bs64_lr3e-5_4ep` (warm-up 15%) | 64 | 3e-5 | 256 | 90.37% | – | 89.77% | 95.82% | 0.904 | 0.147 | 56.1% / 55.2% |

*Every run has ROC-AUC 0.991. Run times and memory use are in the "Compute and run times" section. Madhumita's `r8_hard_negatives` is compared with these runs under "Hard-negative mining".*

- **Four epochs help every setting:** +1.5 to +3.0 points dev top-2 over the same setting at 1 epoch.
- **At 4 epochs the settings barely matter.** All five runs are within 0.46 points on dev top-2 and 0.29 points on test top-2. `r4_len384` beat `r1_baseline` by only 0.05 points (2 of 3,915 dev questions), so the choice of best run is effectively a tie. It was also the best run on Nov 28 and Nov 30.
- **LLM accuracy is the same for every run** (`minilm@2`: 55.8–56.1% on test, 55.2–55.7% on dev; full prompt 49.8% and 50.5%).
- **`r1_baseline` reproduces `r5_4epochs`.** With the same settings and seed it reaches the same dev top-2 (90.45% for both) and test top-2 (89.77% vs 89.76%).
- **Retraining is close to repeatable.** Against the Nov 30 run, every run's dev top-2 moved by at most 0.13 points and test top-2 by at most 0.02 (bf16 training on the GPU is not bit-exact).

### Previous sweep (1–2 epochs)

| Run | Batch | LR | Epochs | Max len | **Dev top-2** | Test top-2 | Test top-3 | ROC-AUC | Accuracy | Precision | Recall | F1 | Final loss |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `r1_baseline` | 32 | 2e-5 | 1 | 256 | 87.46% | 87.12% | 94.65% | 0.9866 | 0.948 | 0.833 | 0.929 | 0.878 | 0.278 |
| `r2_bs16` | 16 | 2e-5 | 1 | 256 | 88.56% | 87.65% | 94.84% | 0.9873 | 0.956 | **0.880** | 0.904 | 0.892 | 0.346 |
| `r3_bs64_lr4e-5` | 64 | 4e-5 | 1 | 256 | 88.58% | 88.18% | 95.07% | 0.9881 | 0.947 | 0.822 | **0.942** | 0.878 | 0.252 |
| `r4_len384` | 32 | 2e-5 | 1 | 384 | 87.92% | 87.28% | 94.68% | 0.9867 | 0.949 | 0.838 | 0.925 | 0.879 | 0.270 |
| **`r5_2epochs`** (best) | 32 | 2e-5 | 2 | 256 | **89.25%** | **89.07%** | **95.48%** | **0.9893** | **0.957** | 0.866 | 0.928 | **0.896** | 0.199 |

*The executed notebooks were in `experiments/<run>.ipynb`. The new sweep reused the names `r1`–`r4` and `r6`, so it overwrote those files; the old versions stay in git history (for example commit `3cd02fa`), and `r5_2epochs.ipynb` is kept. These rows come from `results/experiments.backup_20261118_1804.csv` (git-ignored).*

- More epochs helped most; this is why the current sweep trains for 4 epochs.
- `r3` (batch 64, LR 4e-5) was the best one-epoch setting. `MAX_LENGTH = 384` gave no gain, since almost every pair fits in 256 tokens.
- LLM accuracy barely differed between runs (`minilm@2`: 54.7–55.3% EM); the relevance metrics on 19,571 questions are what separate them.

### End-to-end answer accuracy (`r4_len384`, SmolLM3-3B, 1,500 test questions)

| Condition | Avg prompt tokens | Token reduction | All gold kept | EM | F1 | EM retained | Answer preservation | Wrong → right / right → wrong | Tokens per correct answer |
|---|---|---|---|---|---|---|---|---|---|
| `full` (10 paragraphs) | 1,434 | 0% | 100% | 49.8% | 60.1% | 100% | 100% | – | 2,879 |
| `oracle` (2 gold paragraphs) | 325 | 76% | 100% | 58.1% | 69.5% | 117% | 85% | 235 / 110 | 559 |
| `random@1` | 245 | 82% | 0% | 15.8% | 20.2% | 32% | 25% | 53 / 563 | 1,552 |
| `bm25@1` | 210 | 85% | 0% | 29.8% | 37.0% | 60% | 47% | 97 / 397 | 705 |
| **`minilm@1`** | 215 | 84% | 0% | **37.7%** | **46.5%** | **76%** | **56%** | 146 / 328 | **571** |
| `random@2` | 376 | 73% | 2.4% | 20.5% | 24.9% | 41% | 32% | 70 / 510 | 1,838 |
| `bm25@2` | 313 | 77% | 25.9% | 35.5% | 43.2% | 71% | 57% | 107 / 322 | 884 |
| **`minilm@2`** | 324 | 76% | **89.7%** | **55.8%** | **66.3%** | **112%** | **84%** | **213 / 123** | **581** |
| `random@3` | 509 | 64% | 6.8% | 25.0% | 30.2% | 50% | 40% | 76 / 448 | 2,037 |
| `bm25@3` | 423 | 70% | 39.1% | 36.4% | 44.4% | 73% | 59% | 104 / 305 | 1,161 |
| **`minilm@3`** | 451 | 67% | **95.2%** | **53.6%** | **64.0%** | **108%** | **84%** | 179 / 122 | **842** |
| `random@4` | 642 | 55% | 12.1% | 28.1% | 34.9% | 56% | 46% | 74 / 400 | 2,287 |
| `bm25@4` | 540 | 61% | 46.3% | 37.9% | 46.0% | 76% | 64% | 93 / 271 | 1,423 |
| **`minilm@4`** | 581 | 58% | **97.0%** | **52.0%** | **62.4%** | **104%** | **86%** | 136 / 103 | **1,118** |
| `random@5` | 776 | 45% | 23.1% | 31.5% | 39.4% | 63% | 54% | 72 / 347 | 2,467 |
| `bm25@5` | 663 | 53% | 52.7% | 38.8% | 47.3% | 78% | 67% | 80 / 245 | 1,709 |
| **`minilm@5`** | 715 | 49% | **98.7%** | **50.8%** | **60.9%** | **102%** | **87%** | 111 / 96 | **1,407** |

![Accuracy vs prompt size](results/runs/r4_len384_accuracy_vs_tokens.png)

- **MiniLM top-2 removes 76% of the prompt** (1,434 → 324 tokens) and keeps **84% of the full prompt's correct answers**: 213 answers go wrong → right and 123 go right → wrong. EM goes from 49.8% to 55.8%, 2.3 points below the oracle. The gain is significant after correction (see below).
- **5× cheaper per correct answer:** 581 tokens with `minilm@2` vs 2,879 with the full prompt (BM25: 884, random: 1,838).
- **Not every lost answer is compression's fault.** Even the oracle preserves only 85%. Of the 122 answers `minilm@3` lost, 106 (87%) still had all gold paragraphs, so the errors came from the reader or from strict EM scoring (e.g. "Old Orchard Shopping Center" for "Westfield Old Orchard").
- **k = 2 is the sweet spot:** the best EM at close to the lowest cost per correct answer. From k = 2 to k = 5, EM slides back towards the full prompt as more distractors come in. k = 1 is 12 points below the full prompt.
- **BM25 loses accuracy** because it drops a gold paragraph in 74% of questions at k = 2. Random is far worse.
- **The 1,500 questions agree with the 1,300 of `r5_4epochs`:** full prompt 49.8% vs 49.7%, `minilm@2` 55.8% vs 55.6%.

### Dev questions (Section 9b, 1,500 dev questions)

| Condition | Token reduction | EM test | EM dev | Answer preservation (dev) | Wrong → right / right → wrong (dev) |
|---|---|---|---|---|---|
| `full` | 0% | 49.8% | 50.5% | 100% | – |
| `oracle` | 77% | 58.1% | 58.3% | 85% | 230 / 114 |
| `random@2` | 73% | 20.5% | 21.9% | 32% | 87 / 516 |
| `bm25@2` | 78% | 35.5% | 35.2% | 56% | 101 / 331 |
| `minilm@1` | 85% | 37.7% | 37.7% | 57% | 132 / 324 |
| **`minilm@2`** | 77% | **55.8%** | **55.3%** | **82%** | 206 / 135 |
| `minilm@3` | 68% | 53.6% | 53.9% | 85% | 167 / 117 |
| `minilm@4` | 59% | 52.0% | 52.7% | 87% | 131 / 98 |
| `minilm@5` | 50% | 50.8% | 51.9% | 88% | 110 / 89 |

*Token reduction is for the dev prompts. All 17 conditions are in `experiments/r4_len384.ipynb` and in `results/runs/r4_len384_dev_answers.csv`.*

- **Same order on dev:** MiniLM at k = 2–3 scores above the full prompt and k = 4–5 slightly above, while BM25 and random at k = 2 lose 15 and 29 points.
- **Test and dev agree:** the full prompt scores 49.8% on test and 50.5% on dev, and `minilm@2` 55.8% and 55.3%.

### Is the difference real? McNemar's test

Section 9 runs McNemar's exact test on the same questions; every value is also saved in `experiments.csv`. Wins / losses = questions that only the first / only the second condition got right. `p (Holm)` corrects for testing five values of k.

| Comparison | Test: wins / losses | Test: EM change | Test: p (Holm) | Dev: wins / losses | Dev: EM change | Dev: p (Holm) |
|---|---|---|---|---|---|---|
| `minilm@1` vs `full` | 146 / 328 | −12.1 pts | < 0.001 | 132 / 324 | −12.8 pts | < 0.001 |
| `minilm@2` vs `full` | 213 / 123 | +6.0 pts | < 0.001 | 206 / 135 | +4.7 pts | < 0.001 |
| `minilm@3` vs `full` | 179 / 122 | +3.8 pts | 0.004 | 167 / 117 | +3.3 pts | 0.011 |
| `minilm@4` vs `full` | 136 / 103 | +2.2 pts | 0.076 | 131 / 98 | +2.2 pts | 0.068 |
| `minilm@5` vs `full` | 111 / 96 | +1.0 pts | 0.33 | 110 / 89 | +1.4 pts | 0.16 |
| `minilm@1` vs `bm25@1` | 213 / 95 | +7.9 pts | < 0.001 | 203 / 107 | +6.4 pts | < 0.001 |
| `minilm@2` vs `bm25@2` | 342 / 37 | +20.3 pts | < 0.001 | 339 / 38 | +20.1 pts | < 0.001 |
| `minilm@3` vs `bm25@3` | 311 / 53 | +17.2 pts | < 0.001 | 288 / 51 | +15.8 pts | < 0.001 |
| `minilm@4` vs `bm25@4` | 263 / 52 | +14.1 pts | < 0.001 | 260 / 59 | +13.4 pts | < 0.001 |
| `minilm@5` vs `bm25@5` | 240 / 60 | +12.0 pts | < 0.001 | 235 / 66 | +11.3 pts | < 0.001 |

- **MiniLM clearly beats BM25** at every k on test and dev (p < 0.001 after Holm).
- **Compression to 2–3 paragraphs improves accuracy on both sets.** After the Holm correction `minilm@2` beats the full prompt by +6.0 points on test (95% CI +3.6 to +8.4) and +4.7 on dev (CI +2.3 to +7.1); `minilm@3` by +3.8 (CI +1.5 to +6.1) and +3.3 (CI +1.1 to +5.5).
- **k = 4 just misses** after Holm (+2.2 on both sets, p = 0.076 and 0.068), k = 5 ties with the full prompt, and k = 1 is clearly worse.
- **How to read this.** With 1,500 questions the 95% CI of an EM difference is about ±2.4 points, narrow enough to settle a gain of 4–6 points. The 1,500-question numbers match the 1,300-question run (`r5_4epochs`, below: +5.9 on test, +5.2 on dev), so a real gain of about 5–6 points at k = 2 for SmolLM3 is the reading we stand behind.
- **Why can less context help?** The 8 distractors were picked to look like the question. Removing them most likely leaves a small reader like SmolLM3 less to be misled by. The oracle (58.1%) shows the most this can gain.

**Run-to-run noise.** Batched bf16 generation is not *batch-invariant*: a prompt's answer can depend on the other prompts in its batch, which change whenever MiniLM is retrained or the cache is cleared. In the early check on the first 300 test questions, three runs of their full prompts gave EM 48.0%, 49.3% and 49.0%, so read a single EM number as ±1–1.5 points. Most of this run's answers came from the cache (see *Compute and run times*).

### Earlier run with 1,300 questions (`r5_4epochs`)

Same settings as `r1_baseline`, run on 2026-11-19 with 1,300 questions per set; they are the first 1,300 of the 1,500 above. Its row is in `results/experiments.backup_20261128_1131.csv` (git-ignored) and its answers and plot in `results/runs/r5_4epochs_*`.

| Condition | EM test | EM dev | Test: EM change vs `full` (95% CI), p (Holm) | Dev: EM change vs `full` (95% CI), p (Holm) |
|---|---|---|---|---|
| `full` | 49.7% | 50.8% | – | – |
| `oracle` | 57.8% | 58.3% | – | – |
| `bm25@2` | 35.1% | 35.2% | – | – |
| **`minilm@2`** | **55.6%** | **56.1%** | **+5.9 pts (+3.3 to +8.5), < 0.001** | **+5.2 pts (+2.6 to +7.8), < 0.001** |
| `minilm@3` | 53.6% | 54.1% | +3.9 pts (+1.4 to +6.4), 0.007 | +3.2 pts (+0.9 to +5.6), 0.023 |
| `minilm@4` | 51.2% | 53.8% | +1.5 pts, 0.35 | +3.0 pts, 0.023 |
| `minilm@5` | 50.9% | 53.5% | +1.2 pts, 0.35 | +2.6 pts, 0.023 |

- With 1,300 questions the 95% CI is about ±2.7 points, narrow enough to show the k = 2–3 gain on both sets.
- Fine-tuned MiniLM: dev top-2 90.45%, test top-2 89.76%, the same as `r1_baseline` above (90.45% and 89.77%).
- The 1,500-question run lands on almost the same gains (+6.0 on test, +4.7 on dev), now with a CI of about ±2.4.

### Four readers: SmolLM3, Qwen3-4B, Gemma 4 and Nemotron (`r6`, `r9`, `r10`)

Same 1,500 test and 1,500 dev questions and prompts, with `r4_len384`'s MiniLM; only the answering LLM changes: `Qwen/Qwen3-4B-Instruct-2507` (`r6_qwen3_4b`), `google/gemma-4-E4B-it` (`r9_gemma4_e4b`) and `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` (`r10_nemotron3_nano_4b`), all with thinking off. EM on test / dev:

| Condition | Token reduction | SmolLM3-3B | Qwen3-4B | Gemma 4 E4B | **Nemotron 3 Nano 4B** |
|---|---|---|---|---|---|
| `full` (10 paragraphs) | 0% | 49.8% / 50.5% | 69.5% / 70.4% | 61.1% / 62.1% | **77.1% / 77.5%** |
| `oracle` (2 gold paragraphs) | 76–77% | 58.1% / 58.3% | 77.2% / 78.1% | 73.4% / 74.3% | **78.1% / 77.7%** |
| `random@2` | 73–74% | 20.5% / 21.9% | 22.1% / 24.7% | 14.9% / 17.0% | 24.6% / 26.9% |
| `bm25@2` | 77–78% | 35.5% / 35.2% | 43.9% / 45.9% | 37.7% / 38.7% | 45.3% / 46.0% |
| **`minilm@1`** | 84–85% | 37.7% / 37.7% | 44.5% / 46.3% | 36.8% / 38.3% | 47.2% / 47.4% |
| **`minilm@2`** | 76–77% | **55.8% / 55.3%** | 73.2% / 74.7% | **69.8% / 70.4%** | 74.7% / 74.4% |
| **`minilm@3`** | 67–68% | 53.6% / 53.9% | **73.8% / 75.0%** | 67.9% / 68.1% | 76.1% / 76.4% |
| **`minilm@4`** | 58–59% | 52.0% / 52.7% | 73.6% / 74.9% | 65.1% / 66.9% | **77.9%** / 77.7% |
| **`minilm@5`** | 49% | 50.8% / 51.9% | 72.7% / 74.1% | 63.9% / 64.1% | 77.4% / **78.0%** |

*Bold: each reader's best MiniLM condition, and Nemotron's full and oracle rows. Token reduction is the range over the four readers, whose chat templates differ a little. All conditions and McNemar tests are in `experiments/<run>.ipynb`.*

**`minilm@k` against the full prompt** (EM change, 95% CI, Holm p):

| Reader | k = 2, test | k = 2, dev | Best k, test | Tokens per correct answer: full → `minilm@2` | `minilm@2` vs `bm25@2`, test |
|---|---|---|---|---|---|
| SmolLM3-3B | +6.0 (+3.6 to +8.4), < 0.001 | +4.7 (+2.3 to +7.1), < 0.001 | k = 2 | 2,879 → 581 | +20.3 |
| Qwen3-4B | +3.7 (+1.8 to +5.7), < 0.001 | +4.3 (+2.4 to +6.3), < 0.001 | k = 3: +4.3, < 0.001 | 2,152 → 454 | +29.3 |
| Gemma 4 E4B | **+8.7 (+6.5 to +10.8), < 0.001** | **+8.3 (+6.1 to +10.4), < 0.001** | k = 2 | 2,410 → 474 | +32.1 |
| Nemotron 3 Nano 4B | −2.4 (−4.2 to −0.6), 0.053 | −3.1 (−5.0 to −1.2), 0.006 | k = 4: +0.8, 0.93 | **1,939 → 447** | +29.4 |

- **Nemotron 3 Nano 4B is the best reader.** On test it has the highest EM with every kind of prompt: 77.1% with the full prompt, 74.7% with `minilm@2` and 77.9% with `minilm@4`, the best test EM of any setup. With MiniLM's top 2 it is still ahead of every other reader's best MiniLM result on test, and it is the cheapest per correct answer (447 tokens).
- **Long context barely distracts it.** Its full prompt is only 1.1 points below its oracle on test (0.2 on dev); for the other readers the gap is 7.7–12.3 points. Removing distractors has little to win for it, while the 10% of questions where MiniLM's top 2 misses a gold paragraph still cost answers: `minilm@2` loses 2.4 points on test (just short of significant after Holm) and 3.1 on dev (significant). From k = 3 on it ties with the full prompt (−1.1 to +0.8 points on test and dev, Holm p ≥ 0.6), so **`minilm@4` keeps its full accuracy with 59% fewer tokens**.
- **Gemma 4 E4B gains the most:** +8.7 on test and +8.3 on dev at k = 2. Its full prompt is 12.3 points below its oracle, the largest gap, so distractors hurt it most. Every k from 2 to 5 beats the full prompt on both sets.
- **Qwen3-4B gains at every k ≥ 2** on both sets (+3.2 to +4.6, all p < 0.001), with k = 3 a little ahead of k = 2.
- **k = 1 is clearly worse for every reader** (−12 to −30 points), and MiniLM beats BM25 at k = 2 by 20–32 points.
- **The stronger the reader, the smaller the gain from k = 2:** +8.7 for Gemma (61.1% full), +6.0 for SmolLM3 (49.8%), +3.7 for Qwen3-4B (69.5%) and −2.4 for Nemotron (77.1%). SmolLM3 breaks this order, probably because it often misses the answer even with only the gold paragraphs (oracle 58.1%). A strong reader is better served by a slightly larger k.

*Gemma and Nemotron need the memory fixes in `reader_memory_fixes.py` (see *Hyper-parameter sweep*). No generation batch ran out of memory in any run.*

### Anupama's evaluator: dense vs fine-tuned selector with two Qwen readers

Anupama built a separate evaluator, [`evaluate_qwen_hotpot.py`](evaluate_qwen_hotpot.py) with [`qwen_hotpot_data.py`](qwen_hotpot_data.py), that tests the same idea outside the notebook. It trains nothing. Details and commands are in [`QWEN_HOTPOT_EVALUATION.md`](QWEN_HOTPOT_EVALUATION.md).

| Part | Setup |
|---|---|
| Selectors | A dense bi-encoder with no project training (`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`) vs our fine-tuned MiniLM cross-encoder (the best model in `models/minilm-hotpotqa-best/`) |
| Readers | `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen3-4B` with thinking off. This is not the `Qwen3-4B-Instruct-2507` of `r6_qwen3_4b`. |
| Questions | 1,500 test questions in the notebook's order; questions with fewer than 10 paragraphs are swapped for the next ones. The instruction is chosen on 100 dev questions, never on test. |
| Conditions | `full`, `oracle`, and each selector's top k for k = 1–5. One prompt at a time, with timings. |
| Statistics | McNemar + Holm for the four k = 2 vs `full` comparisons, with bootstrap 95% CIs. EM is also split by how many gold paragraphs appeared in training. |

It needs a finished notebook run: it checks its question order against the best run's saved answers and uses the best MiniLM. Run it with `py -3.12`; its extra package, `sentence-transformers`, is in `requirements.txt`. It writes to `results/qwen_hotpot_1500/`; the folder name holds the number of test questions, so a new size never reuses an older sample. Its summary is in `interpretation.md` in that folder.

**Result** (1,500 test questions, `results/qwen_hotpot_1500/`, with the `r4_len384` model of the 1,500-question run, run on 2026-12-01). The instruction chosen on dev is "direct" ("Return only the shortest complete answer"), with a 64-token answer cap, for both readers.

| Reader | Full EM | Oracle EM | Dense@2: all gold / EM | Cross-encoder@2: all gold / EM | Cross-encoder@2 vs full (95% CI), Holm p | Dense@2 vs full, Holm p |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 53.6% | 69.2% | 32.9% / 38.5% | 89.7% / **65.3%** | **+11.7 pts (+9.1 to +14.2), < 0.001** | −15.1 pts, < 0.001 |
| Qwen3-4B | 55.8% | 69.3% | 32.9% / 38.1% | 89.7% / **65.7%** | **+9.9 pts (+7.8 to +12.2), < 0.001** | −17.7 pts, < 0.001 |

- **Our cross-encoder keeps both gold paragraphs at k = 2 in 90% of questions**, against 33% for the dense selector. Both remove about 79% of the prompt tokens.
- **With the cross-encoder, k = 2 beats the full prompt for both readers**, significant after Holm. The dense selector loses 15–18 points.
- **k = 2 is the best k for both readers.** From k = 3 to 5 the cross-encoder's EM slides back towards the full prompt (Qwen3-4B: 63.2%, 61.7%, 60.7%), as in the notebook.
- **Not memorised text:** on the 172 questions whose gold paragraphs never appeared in our training data, cross-encoder@2 EM is 64.5% (Qwen2.5) and 61.0% (Qwen3), against 48.3% and 51.7% with the full prompt on the same questions. The gain holds on unseen text.
- **Older runs:** `results/qwen_hotpot/` (300 questions, `r5_4epochs` model) and `results/qwen_hotpot_500/` (500). The 300-question report counted 0 "Insufficient evidence." answers for Qwen3-4B; the real number is 605 of 3,600. EM and F1 were not affected, and `py -3.12 evaluate_qwen_hotpot.py --out results/qwen_hotpot report` recomputes the counts.

### Run 0: first configuration with Qwen3-4B

Our first GPU run used a 30% sample (75/25 split), 1 epoch on 20,350 questions, Qwen3-4B as the reader, 500 questions and k = 2, 3, 5. It hit CUDA OOM after 5,472 of 5,500 answers, which led to the memory fixes above. Its raw answers were not kept, so this table is its only record:

| Condition | Answers | Avg prompt tokens | All gold kept | EM | F1 |
|---|---|---|---|---|---|
| `full` | 472 / 500 | 1,407 | 100% | 65.0% | 72.3% |
| `oracle` | 500 | 305 | 100% | 77.4% | 83.7% |
| `random@2` / `bm25@2` / **`minilm@2`** | 500 | 346 / 302 / 304 | 2.8% / 25.6% / **82.8%** | 17.8% / 41.0% / **70.8%** | 19.9% / 44.7% / **76.4%** |
| `random@3` / `bm25@3` / **`minilm@3`** | 500 | 489 / 415 / 434 | 9.0% / 35.2% / **90.6%** | 25.8% / 43.6% / **69.8%** | 27.8% / 47.2% / **76.6%** |
| `random@5` / `bm25@5` / **`minilm@5`** | 500 | 761 / 660 / 697 | 22.6% / 48.2% / **95.8%** | 35.8% / 49.0% / **68.4%** | 39.0% / 54.0% / **75.0%** |

The picture is the same, but `full` is missing 28 answers and there was no significance test, so this run is supporting evidence only.

## Setup

```bash
# Python 3.12 via the Windows launcher (on Linux/macOS use python3.12). Plain `py` may start a newer Python without these packages.
py -3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cu128   # CUDA build (RTX 50-series needs CUDA 12.8+)
py -3.12 -m pip install -r requirements.txt

# Register it as a Jupyter kernel, then pick "Prompt Optimizer NLP (Python 3.12, CUDA)" in VS Code / Jupyter
py -3.12 -m ipykernel install --user --name prompt-optimizer-nlp --display-name "Prompt Optimizer NLP (Python 3.12, CUDA)"
```

The current sweep ran on Python 3.12.10 with the versions noted in `requirements.txt`. A virtual environment (`py -3.12 -m venv .venv`) works too. Keep the same `transformers` version between runs, or the answer cache can't be reused (see *Caching*).

**Single run:** open the notebook and Run All. Section 1 should print `CUDA: True` and the GPU name.

**Full sweep** (5 MiniLM runs, then `r6_qwen3_4b`, `r8_hard_negatives`, `r9_gemma4_e4b` and `r10_nemotron3_nano_4b`; see *Compute and run times*). The answers are cached: once the `full`, `oracle`, `random` and `bm25` answers exist for all 1,500 questions, and if the Python and `transformers` versions stay the same, each MiniLM run only generates its own `minilm@k` answers. For Nemotron, also install the optional Mamba kernels listed at the end of `requirements.txt`.

```bash
py -3.12 run_experiments.py --fresh      # new sweep: first move the old CSV and best model to backups
py -3.12 run_experiments.py              # continue a sweep; runs already in results/experiments.csv are skipped
py -3.12 run_experiments.py r4_len384    # a single run
```

- **`--fresh` starts a new sweep.** It moves the old `results/experiments.csv` and best model to backups (`*.backup_<date>`), so the best model is picked among the new runs only. If a sweep stops, continue it **without** `--fresh`. The reader runs (`r6`, `r9`, `r10`) come after the MiniLM runs and reuse the best saved MiniLM. `r8_hard_negatives` needs Madhumita's trained model first (see *Hard-negative mining*).
- `r5_4epochs` is no longer in the script. Its 1,300-question results stay in this README, in `results/runs/` and in the backup CSV.
- Sections 1–8 fall back to the CPU without a GPU, but that is too slow for the whole dataset; lower `SAMPLE_FRAC` / `TRAIN_FRAC`.
- Section 9 needs a CUDA GPU (~6 GB download for SmolLM3, ~8 GB for Qwen3-4B and Nemotron, ~16 GB for Gemma 4 E4B). If memory is tight, lower `GEN_MAX_BATCH_TOKENS`.
- Delete `results/e2e_cache_*.jsonl` to force every answer to regenerate.

## How to replicate our results

Run these in order from the repository root, after *Setup*:

1. **MiniLM sweep:** trains the 5 MiniLM runs, picks the best on dev and saves it to `models/minilm-hotpotqa-best/`.
   ```bash
   py -3.12 run_experiments.py --fresh r1_baseline r2_bs16 r3_bs64_lr4e-5 r4_len384 r7_bs64_lr3e-5_4ep
   ```
2. **Madhumita's hard-negative model:** the commands under *Hard-negative mining* (export, mine with the best MiniLM, train, link, evaluate).
3. **Reader runs:** no training. `r6`, `r9` and `r10` reuse the best MiniLM, and `r8` uses Madhumita's model.
   ```bash
   py -3.12 run_experiments.py r6_qwen3_4b r8_hard_negatives r9_gemma4_e4b r10_nemotron3_nano_4b
   ```
4. **Anupama's evaluator:** the stages in [`QWEN_HOTPOT_EVALUATION.md`](QWEN_HOTPOT_EVALUATION.md), in order. Give it a new `--out` folder, since `results/qwen_hotpot_1500/` already holds our run.
5. **Wrap-up:** open the notebook and run Section 11. It only reads the saved results, so it shows the key numbers and charts for everything above.

**Without retraining:** download our two fine-tuned models (links in [`submission/links.txt`](submission/links.txt)) into `models/` and skip steps 1 and 2. For the SmolLM3 results, set `TRAIN_MINILM = False` in the notebook's settings cell and Run All; then do steps 3–5.

**Only checking our numbers:** everything is saved. That means `results/experiments.csv`, `results/runs/`, `results/qwen_hotpot_1500/`, the executed notebooks in `experiments/`, and the run logs in `submission/output_*.txt`.

## Compute and run times

Hardware: one RTX 5070 Ti (16 GB VRAM), Intel Core Ultra 7 265KF, 32 GB RAM. Software: Python 3.12.10, torch 2.11.0 (CUDA 12.8), transformers 5.17.0.

| Job | Time | Peak VRAM |
|---|---|---|
| MiniLM fine-tuning, per epoch | 9 min (batch 64), 10.5 min (batch 32), 14 min (`MAX_LENGTH = 384`), 15.5 min (batch 16) | 1.6–2.3 GB |
| One sweep run: 4 epochs, baselines, 1,500 test and 1,500 dev questions | 44–72 min | 8.4–8.5 GB (SmolLM3-3B) |
| The 5 MiniLM runs | 4.7 h | – |
| `r6_qwen3_4b` (no training) | 76 min (two thirds of its answers new); 7 min with every answer cached | 12.6 GB |
| `r9_gemma4_e4b` (no training) | 73 min (two thirds of its answers new) | 11.9 GB |
| `r10_nemotron3_nano_4b` (no training) | 150 min (no cached answers: 44,580 prompts generated, with the Mamba Triton kernels) | 9.8 GB |
| Anupama's evaluator, all stages (1,500 test questions) | 2.6 h (56 min with 500) | – |
| Hard-negative mining, 20,000 questions | 3 min | – |
| Hard-negative training, 4 epochs (fp32) | 77 min | – |
| Its dev and test evaluation | 2.5 min | – |
| `r8_hard_negatives` (no training) | 7 min | 8.2 GB |
| The whole 1,500-question run (Dec 1) | 12.3 h | – |
| The Nov 30 run with 500 questions | 7.0 h | – |
| One run of the previous sweep (1 epoch) | 17–24 min | – |

- `MAX_LENGTH = 384` adds about 30% to fine-tuning time.
- Qwen3-4B needs more than 12 GB: its longest dev prompt is 3,885 tokens, and the run peaked at 12.6 GB. Its limit is 14 GB; with 1 GB kept free for Windows, that is 13.7 GB on this card. Gemma 4 and Nemotron run under the same limit.
- **Nemotron's Mamba kernels:** on 80 test prompts the `mamba_ssm` Triton kernels took 27 s against 42 s for the `einsum` scan (1.5× faster, after a one-off 53 s compile) and peaked at 8.7 GB instead of 11.2 GB. With the `einsum` scan, 500 questions took 94 min; with the kernels, 1,500 took 150 min.
- Madhumita's training script runs in fp32, and an epoch takes about 19 min, against 10.5 min for the notebook's bf16 training with the same settings.
- Answers are cached, so a repeated run only generates prompts it has not seen before. In the 1,500-question run the first 1,300 questions were already cached from `r5_4epochs`, so `r1_baseline` generated the SmolLM3 answers for the last 200 (plus the `minilm@k` prompts its model changed); the other MiniLM runs and `r8_hard_negatives` only generated the `minilm@k` prompts that changed.

## Repository layout

```
relevance_classifier.ipynb            main notebook (Sections 0–11); Sections 1–10 show the outputs of r4_len384,
                                      Section 11 the summary of the 1,500-question run
run_experiments.py                    runs the notebook once per run setting (papermill)
data/hotpotqa_66_manual_review.xlsx   66-question sheet for manual notes (never overwritten by the notebook)
data/hotpotqa_250_manual_review.xlsx  older 250-question sheet from run 0's 30% sample
requirements.txt
experiments/                          executed notebook of each run (r1–r4, r6–r10; r5_2epochs from the previous sweep)
results/experiments.csv               one row per run: settings, metrics, timings, peak VRAM
results/runs/                         per-run LLM answers (test and dev) and accuracy-vs-tokens plot
results/e2e_cache_*.jsonl             cached LLM answers (git-ignored)
models/minilm-hotpotqa-best/          the best fine-tuned MiniLM + best_run.json (git-ignored; link in submission/links.txt)
evaluate_qwen_hotpot.py               Anupama's separate evaluator: dense vs fine-tuned selector, two Qwen readers
qwen_hotpot_data.py                   its split rebuild, prompts and scoring
QWEN_HOTPOT_EVALUATION.md             how to run it and what it writes
results/qwen_hotpot*/                 its reports and answers (qwen_hotpot/ = 300 questions, qwen_hotpot_500/ = 500,
                                      qwen_hotpot_1500/ = current run);
                                      the SQLite store and the files `prepare` / `rank` rebuild are git-ignored
relevance_model.py                    Madhumita's hard-negative pipeline: shared model, training and metrics
prepare_relevance_data.py             exports the notebook's split as JSONL pairs
mine_hard_negatives.py                picks the hardest distractors of the training questions
train_relevance_classifier.py         trains MiniLM with extra weight on those distractors
evaluate_relevance_classifier.py      relevance metrics for a saved checkpoint
budget_compressor.py                  keeps the best paragraphs that fit a token budget
link_hard_negative_model.py           writes best_run.json for a checkpoint of that pipeline (notebook link)
reader_memory_fixes.py                memory fixes for the Gemma 4 and Nemotron readers (r9, r10), incl. the Mamba kernels
models/minilm-hard-negatives/         her trained model; best/ holds the chosen epoch + best_run.json (git-ignored;
                                      link in submission/links.txt)
results/r8_hard_negatives_*/          its dev and test relevance metrics (the per-pair scores are git-ignored)
data/model_pairs/                     the exported pairs (git-ignored)
test_*.py                             the pipeline's offline tests (pytest)
submission/                           the course files: github, llms_usage, contributions, links, unshareable_data,
                                      other, and output_*.txt (cleaned run logs and test results; the raw logs are git-ignored)
*.txt (except requirements.txt)       copies of the submission/ files in the root, as the course asks
```

## Limitations

- **One tidy dataset.** HotpotQA always has exactly 2 gold paragraphs out of 10, and its distractors are picked on purpose. Real prompts are messier, so the best k could be different there.
- **A sample for the answer tests.** MiniLM's ranking is scored on all 19,571 test questions, but the readers answer 1,500 test and 1,500 dev questions. On 1,500 questions a difference of a couple of points can still be luck, which is why every gain is checked with McNemar's test.
- **One seed per setting.** The five sweep runs land between 90.0% and 90.5% dev top-2, and `r4_len384` beats `r1_baseline` by just 2 of the 3,915 dev questions. It came out on top, but we can't call it a better setting.
- **Exact Match is strict.** A right answer worded differently counts as wrong, which is why answer F1 is reported too.
- **A fixed k and small readers.** Every question keeps the same number of paragraphs, while Nemotron needs 4 where the others do best with 2; `budget_compressor.py` would handle that but is untested. All readers are 3–4B models on one 16 GB GPU, and since Nemotron is barely bothered by distractors, the gains from compression could shrink with bigger models.

## What's next

The 1,500-question run is done (2026-12-01), and the current results above come from it. Next steps we see:

- **A k per reader, or a token budget:** k = 2 suits SmolLM3, Qwen3-4B and Gemma, but Nemotron needs k = 4 to keep its accuracy. `budget_compressor.py` (keep the best paragraphs that fit a token budget) or a k chosen on dev per reader are the natural next tests.
- **GSM8K:** reuse Sections 9–9b with few-shot worked examples as the chunks. Everything after the evaluation-set cell only needs questions, chunks, gold positions and scores, so it carries over as is.
- **Other negatives:** Madhumita's pipeline makes it easy to try more than one mined distractor per question, a higher weight, or distractors from other questions. Fewer top-2 misses matter most for a strong reader like Nemotron.
