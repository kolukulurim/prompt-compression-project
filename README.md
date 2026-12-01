# Prompt Compression with Relevance Maintainer

NLP (CS6120) project by **Madhumita, Swapnanil and Anupama**. Long prompts are expensive and mostly noise. We train a **relevance classifier** that scores each context paragraph against the question, so a prompt can be cut to its top-*k* paragraphs **without losing what is needed to answer it**.

**Main result** (best run `r4_len384` of the final run on 2026-11-30, HotpotQA): the fine-tuned MiniLM keeps both gold paragraphs in its top 2 for **90.0%** of test questions (BM25: 25.9%). Cutting the prompt to those 2 paragraphs removes **76% of the tokens** and **raises** answer accuracy: EM 57.0% vs 47.0% for the full prompt on 500 test questions, significant after correction (McNemar + Holm). On 500 dev questions the gain is smaller (55.4% vs 52.0%) and not significant at this size. The earlier 1,300-question run (`r5_4epochs`) found a significant gain on both sets, and Anupama's evaluator finds +10 to +13 points with two Qwen readers. Each correct answer costs **5× fewer prompt tokens**. Madhumita's hard-negative training reaches the same level (90.3% dev top-2 vs 90.5%), but not higher.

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
| 9 | **End-to-end test:** a local LLM (`SmolLM3-3B`) answers 500 test questions from full, oracle, random, BM25 and MiniLM prompts (k = 1–5). Exact Match / F1 against tokens saved, with McNemar significance tests |
| 9b | The same tests on the dev questions |
| 10 | **Report:** every setting, metric and timing → `results/experiments.csv`; only the best MiniLM is kept |
| 11 | **Wrap-up:** key numbers for every run and Anupama's evaluator, two summary charts and a short summary of the findings. It only reads saved results, so it can run on its own |

Everything is in [`relevance_classifier.ipynb`](relevance_classifier.ipynb). [`run_experiments.py`](run_experiments.py) runs the whole notebook once per hyper-parameter setting. Anupama's separate evaluator, [`evaluate_qwen_hotpot.py`](evaluate_qwen_hotpot.py), compares our fine-tuned MiniLM with a dense selector using two Qwen readers (see *Results*). Madhumita's hard-negative pipeline ([`relevance_model.py`](relevance_model.py) and the scripts next to it) trains the same MiniLM with extra weight on the most convincing distractors (see *Hard-negative mining*).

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
10 paragraphs┘   │  → keep the top-k (e.g. k = 3) → put them back in order      │
                 └───────────────────────────────┬──────────────────────────────┘
                                                 │  compressed prompt (~70% fewer tokens)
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

"All gold in top-k" is a proxy, so we also check whether the answer is still right. For 500 test questions, and again for 500 dev questions (`N_EVAL_QUESTIONS`), the **same LLM gets the same instruction** with different contexts.

| Condition | Context | Purpose |
|---|---|---|
| `full` | all 10 paragraphs | reference |
| `oracle` | the 2 gold paragraphs | ceiling |
| `random@k` | k random paragraphs | floor |
| `bm25@k` | BM25's top k | word-overlap baseline |
| `minilm@k` | MiniLM's top k | **our model** |

Each `@k` runs at k = 1–5: 17 conditions × 500 questions = 8,500 answers per question set. With 500 questions the 95% CI of an EM difference is about ±4.4 points (±5.6 with 300 questions, ±2.7 with the 1,300 questions of `r5_4epochs`), so gains of 2–3 points may not show as significant.

**Answering LLM.** `HuggingFaceTB/SmolLM3-3B`, local, bf16, greedy decoding, thinking mode off, and `/system_override` to keep the date out of the prompt. It replaced `Qwen/Qwen3-4B-Instruct-2507` (run 0), which ran out of memory on a 16 GB card. With the memory fixes below, Qwen3-4B now runs as a second reader (`r6_qwen3_4b`).

**Prompt wording.** SmolLM3 took our first instruction too literally and answered "yes" / "no" to 168 of 300 questions that weren't yes/no questions. We A/B tested three versions:

| Instruction | Oracle EM | Oracle F1 | Full EM | Full F1 | Wrong yes/no (oracle) |
|---|---|---|---|---|---|
| original ("a short phrase, yes, or no") | 28.3% | 32.6% | 36.0% | 47.2% | 168 |
| "if yes/no question, yes/no; otherwise a short phrase" | 57.7% | 67.7% | 45.0% | 56.8% | 31 |
| **"shortest phrase from the context; yes/no only for yes/no questions"** (used) | **58.3%** | **70.2%** | **48.0%** | **58.2%** | **7** |

*The A/B test used 300 test questions (the first 300 of the 500), so the wording was picked on test data. The dev check in Section 9b (questions never used for the A/B) gives similar results, so the choice does not seem to have inflated the test numbers.*

**GPU memory.** Run 0 crashed with CUDA OOM when Windows started spilling VRAM into system RAM. The fixes:
- **Token-budget batching:** a batch closes at `GEN_BATCH_SIZE` (16) prompts or `GEN_MAX_BATCH_TOKENS` (16,384; 4,096 for Qwen3-4B) tokens, whichever comes first.
- **Hard VRAM cap:** free VRAM at start-up minus `GPU_HEADROOM_GB` (1 GB), or `GPU_MAX_GB` if lower (14 GB for Qwen3-4B). PyTorch never goes over it, so VRAM can't spill.
- **Automatic retry:** a batch that runs out of memory is split in half and retried.

**Caching.** Answers are cached in `results/e2e_cache_<model>.jsonl`, keyed by a hash of the prompt and the generation settings. A prompt is generated once across all runs, and interrupted runs resume. The settings include the `transformers` version, so a library upgrade regenerates every answer.

**Scoring** uses the official HotpotQA EM / F1 with standard answer normalisation.

### Hyper-parameter sweep (Section 10, `run_experiments.py`)

[`run_experiments.py`](run_experiments.py) uses [papermill](https://papermill.readthedocs.io) to run the whole notebook once per setting. Every run of the current sweep trains for 4 epochs (the previous sweep used 1–2) and answers 500 questions per set:

| Run | Batch | LR | Epochs | Max len | Status |
|---|---|---|---|---|---|
| `r1_baseline` | 32 | 2e-5 | 4 | 256 | done |
| `r2_bs16` | 16 | 2e-5 | 4 | 256 | done |
| `r3_bs64_lr4e-5` | 64 | 4e-5 | 4 | 256 | done |
| **`r4_len384`** | 32 | 2e-5 | 4 | 384 | **done, best on dev** |
| `r7_bs64_lr3e-5_4ep` | 64 | 3e-5 | 4 | 256 (warm-up 15%) | done |
| `r6_qwen3_4b` | best run's MiniLM, reader `Qwen3-4B-Instruct-2507` | | | | done |
| `r8_hard_negatives` | Madhumita's hard-negative MiniLM (`MINILM_DIR`), reader SmolLM3-3B | | | | done (see *Hard-negative mining*) |
| `r9_gemma4_e4b` | best run's MiniLM, reader `google/gemma-4-E4B-it` | | | | set up, not run yet |
| `r10_nemotron3_nano_4b` | best run's MiniLM, reader `nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16` | | | | set up, not run yet |
| `r5_4epochs` (reference) | 32 | 2e-5 | 4 | 256 | done earlier with 1,300 questions |

`r5_4epochs` has the same settings as `r1_baseline` and ran earlier with 1,300 questions. `r1_baseline` repeats it with 500 questions, so this sweep has no separate r5 run. The sweep first ran on 2026-11-28, then again with every model retrained in the final run on 2026-11-30. Each time it started with `--fresh` (see *Setup*), which moves the old rows and best model to backups: `results/experiments.backup_20261128_1131.csv` holds `r5_4epochs`, and `results/experiments.backup_20261130_1241.csv` the Nov 28 sweep. So every run in `results/experiments.csv` uses 500 questions, and the best model was picked among the new runs.

All runs share the same split, 500 evaluation questions per set, k = 1–5 and SmolLM3-3B as the reader, except `r6_qwen3_4b`. That run does not train: it reuses the best MiniLM (`TRAIN_MINILM = False`) and only swaps the reader, under a 14 GB VRAM limit. `r8_hard_negatives` does not train either: it reuses the saved model in `MINILM_DIR`, Madhumita's checkpoint, and keeps SmolLM3 as the reader.

`r9_gemma4_e4b` and `r10_nemotron3_nano_4b` are set up like `r6_qwen3_4b`: the best MiniLM, the same prompts, thinking off, and only the reader changes. Two memory fixes in [`reader_memory_fixes.py`](reader_memory_fixes.py) apply only to them, so the earlier runs keep the code they ran with:

- **Attention:** this Windows build of PyTorch has no flash-attention kernel. For an unpadded prompt, SDPA's grouped-query mode then falls back to building the full attention matrix (5.5 GB for a 3,900-token prompt). The fix repeats the key/value heads first, so SDPA uses its memory-efficient kernel.
- **Mamba layers (Nemotron):** without the `mamba_ssm` kernels, transformers' PyTorch fallback needs 18 GB for one 1,500-token prompt. The fix does the same maths with `einsum` (equal up to float rounding).

Gemma 4 E4B also keeps its 2.8B-parameter per-layer embedding table in CPU RAM (Section 9), so 9.6 GB of its 16 GB of weights go to the GPU. Nemotron uses 3,072-token batches, because its Mamba layers pad every prompt in a batch to a multiple of 256 tokens.

Each run writes `experiments/<run>.ipynb`, one row in `results/experiments.csv`, and `results/runs/<run>_answers.csv`, `<run>_dev_answers.csv` and `<run>_accuracy_vs_tokens.png`.

**Model selection:** each run's MiniLM is compared with the best so far on **dev** top-2 (`models/minilm-hotpotqa-best/best_run.json`). The winner is kept and the rest deleted. Test never influences the choice.

**Next step: GSM8K.** Everything after the evaluation-set cell only needs questions, chunks, gold positions and scores, so we plan to reuse it with few-shot worked examples as the chunks.

### Hard-negative mining (Madhumita)

Most of the paragraphs MiniLM still misses belong to bridge questions, where a distractor looks more relevant than the second gold paragraph (see the BM25 example in Section 7). Madhumita's pipeline trains the same MiniLM to pay extra attention to exactly those convincing distractors, the *hard negatives*. It runs as separate scripts next to the notebook. Mining never changes a label: a mined hard negative is always one of HotpotQA's own distractors. Extra negatives from outside the data are only accepted after a person has reviewed them (`--hard-negatives`).

| Step | Script | What it does |
|---|---|---|
| 1 | [`prepare_relevance_data.py`](prepare_relevance_data.py) | Writes the notebook's exact train / dev / test split (same seed and steps) as JSONL pairs, without training anything |
| 2 | [`mine_hard_negatives.py`](mine_hard_negatives.py) | For each training question, picks the distractor that scores highest, by word overlap or by a trained MiniLM (`--checkpoint`). `--strategy random` picks random distractors as a control |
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

**Result** (final run, 2026-11-30). Dev top-2 rose every epoch (87.9%, 89.2%, 89.9%, 90.3%), so epoch 4 was kept.

| Model | Dev top-2 | Test top-2 | Test top-3 | Test top-2, bridge / comparison | Top-2 misses, bridge / comparison | EM `minilm@2` test / dev |
|---|---|---|---|---|---|---|
| `r1_baseline` (same settings, no hard negatives) | 90.47% | 89.76% | 95.94% | 87.41% / 99.53% | 1,986 / 18 | 57.4% / 56.6% |
| **`r4_len384`** (best) | **90.52%** | **89.97%** | **95.96%** | 87.69% / 99.50% | 1,943 / 19 | 57.0% / 55.4% |
| `r8_hard_negatives` (Madhumita) | 90.27% | 89.59% | 95.79% | 87.19% / 99.58% | 2,022 / 16 | 57.6% / 56.2% |

*Top-k on the notebook's 3,915 dev and 19,571 test questions; EM on the 500-question sets with SmolLM3-3B. Her own evaluation script gives 90.32% dev and 89.58% test top-2 for the same checkpoint (`results/r8_hard_negatives_dev/` and `_test/`). The small gap comes from scoring in fp32 there and bf16 in the notebook.*

- **The hard negatives did not improve the ranking.** Against `r1_baseline`, its twin without them, dev top-2 is 0.20 points lower (8 of 3,915 questions) and test top-2 0.17 points lower (34 of 19,571). Bridge questions, the target, have slightly more misses (2,022 vs 1,986); comparison questions slightly fewer.
- **End to end it matches the other runs.** `minilm@2` raises EM from 47.0% to 57.6% on test (+10.6 points, 95% CI +6.4 to +14.8, Holm p < 0.001) and from 52.0% to 56.2% on dev (p = 0.25). Against `r1_baseline` directly, the two models answer differently on only 7 of the 500 test questions at k = 2 (4 better, 3 worse, McNemar p = 1.0) and on 4 of the 500 dev questions.
- **Likely reason:** the notebook's fine-tuning already trains on every distractor of every training question, so the hardest one is already in the data. A 3× weight on one distractor for 27% of the questions changes little. Mining more than one per question, a higher weight, or distractors from other questions are the obvious next things to try.

---

## Results

All numbers come from `results/experiments.csv` (best run `r4_len384`, 500 evaluation questions per set) unless a note says otherwise. They come from the final run on 2026-11-30 (Python 3.12.10, transformers 5.17.0), which ran every sweep run, `r6_qwen3_4b`, Anupama's evaluator and `r8_hard_negatives` in one go. It repeats the Nov 28 sweep with every model retrained, and the results barely moved: each run's dev top-2 changed by at most 0.08 points, the same run came out best, and test EM at k = 2 did not change. Each run's executed notebook is in `experiments/<run>.ipynb`; the saved outputs of [`relevance_classifier.ipynb`](relevance_classifier.ipynb) are from `r4_len384`. The results of `r5_4epochs` (1,300 questions) and of the previous sweep are kept further down.

### Relevance models (19,571 test questions)

| Model | Top-2 | Top-3 | Top-4 | Top-5 | ROC-AUC | Accuracy | Precision | Recall | F1 | Dev top-2 |
|---|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + LR | 19.1% | 29.4% | 37.8% | 44.9% | 0.642 | 0.658 | 0.306 | 0.555 | 0.395 | 18.5% |
| BM25 (unsupervised) | 25.9% | 37.6% | 45.0% | 51.2% | 0.667 | – | – | – | – | 25.4% |
| MiniLM zero-shot (MS MARCO only) | 44.2% | 58.1% | 66.2% | 71.7% | 0.813 | 0.724 | 0.404 | 0.776 | 0.531 | 43.1% |
| **MiniLM fine-tuned** | **90.0%** | **96.0%** | **97.8%** | **98.9%** | **0.991** | **0.962** | **0.897** | **0.919** | **0.908** | **90.5%** |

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

- **Almost every remaining miss is a bridge question:** 1,943 of the 1,962 questions that lose a gold paragraph at top-2, and 790 of 791 at top-3. The hard part is the second-hop paragraph that shares few words with the question.

### Sweep results (4 epochs, 500 questions)

| Run | Batch | LR | Max len | **Dev top-2** | Dev top-2 at 1 epoch (previous sweep) | Test top-2 | Test top-3 | F1 | Final loss | EM `minilm@2` test / dev |
|---|---|---|---|---|---|---|---|---|---|---|
| `r1_baseline` | 32 | 2e-5 | 256 | 90.47% | 87.46% | 89.76% | 95.94% | 0.907 | 0.175 | 57.4% / 56.6% |
| `r2_bs16` | 16 | 2e-5 | 256 | 89.99% | 88.56% | 90.01% | 95.90% | 0.909 | 0.240 | 57.4% / 56.0% |
| `r3_bs64_lr4e-5` | 64 | 4e-5 | 256 | 90.34% | 88.58% | 89.70% | 95.88% | 0.907 | 0.132 | 57.6% / 56.8% |
| **`r4_len384`** (best) | 32 | 2e-5 | 384 | **90.52%** | 87.92% | 89.97% | 95.96% | 0.908 | 0.173 | 57.0% / 55.4% |
| `r7_bs64_lr3e-5_4ep` (warm-up 15%) | 64 | 3e-5 | 256 | 90.42% | – | 89.78% | 95.83% | 0.904 | 0.148 | 57.6% / 55.6% |

*Every run has ROC-AUC 0.991. Run times and memory use are in the "Compute and run times" section. Madhumita's `r8_hard_negatives` is compared with these runs under "Hard-negative mining".*

- **Four epochs help every setting:** +1.4 to +3.0 points dev top-2 over the same setting at 1 epoch.
- **At 4 epochs the settings barely matter.** All five runs are within 0.53 points on dev top-2 and 0.31 points on test top-2. `r4_len384` beat `r1_baseline` by only 0.05 points (2 of 3,915 dev questions), so the choice of best run is effectively a tie.
- **LLM accuracy is the same for every run** (`minilm@2`: 57.0–57.6% on test, 55.4–56.8% on dev).
- **`r1_baseline` reproduces `r5_4epochs`.** With the same settings and seed it reaches the same dev top-2 (90.47% vs 90.45%) and test top-2 (89.76% for both).
- **Retraining is close to repeatable.** Against the Nov 28 sweep, every run's dev top-2 moved by at most 0.08 points and test top-2 by at most 0.06 (bf16 training on the GPU is not bit-exact).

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

### End-to-end answer accuracy (`r4_len384`, SmolLM3-3B, 500 test questions)

| Condition | Avg prompt tokens | Token reduction | All gold kept | EM | F1 | EM retained | Answer preservation | Wrong → right / right → wrong | Tokens per correct answer |
|---|---|---|---|---|---|---|---|---|---|
| `full` (10 paragraphs) | 1,436 | 0% | 100% | 47.0% | 57.6% | 100% | 100% | – | 3,055 |
| `oracle` (2 gold paragraphs) | 324 | 76% | 100% | 59.6% | 70.1% | 127% | 88% | 92 / 29 | 544 |
| `random@1` | 248 | 82% | 0% | 14.2% | 17.7% | 30% | 22% | 20 / 184 | 1,746 |
| `bm25@1` | 210 | 85% | 0% | 29.6% | 37.4% | 63% | 48% | 36 / 123 | 708 |
| **`minilm@1`** | 215 | 84% | 0% | **38.6%** | **48.2%** | **82%** | **60%** | 51 / 93 | **557** |
| `random@2` | 379 | 73% | 3.0% | 19.0% | 24.2% | 40% | 29% | 26 / 166 | 1,994 |
| `bm25@2` | 313 | 77% | 26.0% | 37.0% | 44.0% | 79% | 60% | 45 / 95 | 845 |
| **`minilm@2`** | 323 | 76% | **90.6%** | **57.0%** | **67.6%** | **121%** | **85%** | **85 / 35** | **567** |
| `random@3` | 507 | 64% | 6.8% | 23.8% | 28.3% | 51% | 40% | 25 / 141 | 2,129 |
| `bm25@3` | 420 | 70% | 39.8% | 36.6% | 44.5% | 78% | 60% | 43 / 95 | 1,148 |
| **`minilm@3`** | 453 | 67% | **96.0%** | **53.6%** | **65.2%** | **114%** | **86%** | 67 / 34 | **844** |
| `random@4` | 642 | 54% | 13.0% | 27.0% | 33.7% | 57% | 48% | 22 / 122 | 2,378 |
| `bm25@4` | 538 | 61% | 47.4% | 36.8% | 45.2% | 78% | 64% | 34 / 85 | 1,463 |
| **`minilm@4`** | 582 | 58% | **97.4%** | **50.0%** | **61.2%** | **106%** | **86%** | 48 / 33 | **1,163** |
| `random@5` | 778 | 45% | 23.8% | 30.6% | 38.9% | 65% | 54% | 26 / 108 | 2,542 |
| `bm25@5` | 663 | 53% | 54.2% | 38.2% | 46.7% | 81% | 67% | 33 / 77 | 1,736 |
| **`minilm@5`** | 715 | 49% | **98.8%** | **50.0%** | **60.7%** | **106%** | **88%** | 43 / 28 | **1,429** |

![Accuracy vs prompt size](results/runs/r4_len384_accuracy_vs_tokens.png)

- **MiniLM top-2 removes 76% of the prompt** (1,436 → 323 tokens) and keeps **85% of the full prompt's correct answers**: 85 answers go wrong → right and 35 go right → wrong. EM goes from 47.0% to 57.0%, 2.6 points below the oracle. The gain is significant after correction (see below).
- **5× cheaper per correct answer:** 567 tokens with `minilm@2` vs 3,055 with the full prompt (BM25: 845, random: 1,994).
- **Not every lost answer is compression's fault.** Even the oracle preserves only 88%. Of the 34 answers `minilm@3` lost, 29 (85%) still had all gold paragraphs, so the errors came from the reader or from strict EM scoring (e.g. "Old Orchard Shopping Center" for "Westfield Old Orchard").
- **k = 2 is the sweet spot:** the best EM at close to the lowest cost per correct answer. From k = 2 to k = 5, EM slides back towards the full prompt as more distractors come in. k = 1 is 8 points below the full prompt.
- **BM25 loses accuracy** because it drops a gold paragraph in 74% of questions at k = 2. Random is far worse.
- **These 500 questions are hard for the full prompt.** They are the first 500 of the 1,300 that `r5_4epochs` used. On them `r5_4epochs` also scored 47.0% with the full prompt and 57.4% with `minilm@2`, against 51.4% and 54.5% on the other 800. So the +10-point gain here is larger than the +5.9 on all 1,300 partly by chance.

### Dev questions (Section 9b, 500 dev questions)

| Condition | Token reduction | EM test | EM dev | Answer preservation (dev) | Wrong → right / right → wrong (dev) |
|---|---|---|---|---|---|
| `full` | 0% | 47.0% | 52.0% | 100% | – |
| `oracle` | 77% | 59.6% | 58.8% | 84% | 75 / 41 |
| `random@2` | 73% | 19.0% | 20.2% | 29% | 25 / 184 |
| `bm25@2` | 78% | 37.0% | 34.2% | 57% | 24 / 113 |
| `minilm@1` | 85% | 38.6% | 36.6% | 55% | 41 / 118 |
| **`minilm@2`** | 77% | **57.0%** | **55.4%** | **81%** | 67 / 50 |
| `minilm@3` | 69% | 53.6% | 55.0% | 85% | 54 / 39 |
| `minilm@4` | 60% | 50.0% | 52.0% | 85% | 38 / 38 |
| `minilm@5` | 51% | 50.0% | 50.0% | 83% | 33 / 43 |

*Token reduction is for the dev prompts. All 17 conditions are in `experiments/r4_len384.ipynb` and in `results/runs/r4_len384_dev_answers.csv`.*

- **Same order on dev:** MiniLM at k = 2–3 scores above the full prompt and k = 4–5 about the same, while BM25 and random at k = 2 lose 18 and 32 points.
- **The full prompt looks 5 points easier on dev than on test** (52.0% vs 47.0%). With 1,300 questions the gap was about 1 point (50.8% vs 49.7%), so this is sampling noise in the 500-question samples.

### Is the difference real? McNemar's test

Section 9 runs McNemar's exact test on the same questions; every value is also saved in `experiments.csv`. Wins / losses = questions that only the first / only the second condition got right. `p (Holm)` corrects for testing five values of k.

| Comparison | Test: wins / losses | Test: EM change | Test: p (Holm) | Dev: wins / losses | Dev: EM change | Dev: p (Holm) |
|---|---|---|---|---|---|---|
| `minilm@1` vs `full` | 51 / 93 | −8.4 pts | 0.002 | 41 / 118 | −15.4 pts | < 0.001 |
| `minilm@2` vs `full` | 85 / 35 | +10.0 pts | < 0.001 | 67 / 50 | +3.4 pts | 0.56 |
| `minilm@3` vs `full` | 67 / 34 | +6.6 pts | 0.004 | 54 / 39 | +3.0 pts | 0.56 |
| `minilm@4` vs `full` | 48 / 33 | +3.0 pts | 0.19 | 38 / 38 | 0.0 pts | 1.00 |
| `minilm@5` vs `full` | 43 / 28 | +3.0 pts | 0.19 | 33 / 43 | −2.0 pts | 0.60 |
| `minilm@1` vs `bm25@1` | 74 / 29 | +9.0 pts | < 0.001 | 53 / 36 | +3.4 pts | 0.089 |
| `minilm@2` vs `bm25@2` | 114 / 14 | +20.0 pts | < 0.001 | 112 / 6 | +21.2 pts | < 0.001 |
| `minilm@3` vs `bm25@3` | 107 / 22 | +17.0 pts | < 0.001 | 96 / 11 | +17.0 pts | < 0.001 |
| `minilm@4` vs `bm25@4` | 83 / 17 | +13.2 pts | < 0.001 | 84 / 17 | +13.4 pts | < 0.001 |
| `minilm@5` vs `bm25@5` | 79 / 20 | +11.8 pts | < 0.001 | 72 / 24 | +9.6 pts | < 0.001 |

- **MiniLM clearly beats BM25** at k = 2–5 on test and dev (p < 0.001 after Holm). At k = 1 it wins on test; on dev the gap (+3.4) is not significant.
- **On test, compression to 2–3 paragraphs improves accuracy.** After the Holm correction `minilm@2` beats the full prompt by +10.0 points (95% CI +5.8 to +14.2) and `minilm@3` by +6.6 (CI +2.7 to +10.5).
- **On dev the gain is not significant:** `minilm@2` +3.4 (CI −0.8 to +7.6), `minilm@3` +3.0 (CI −0.8 to +6.8). k = 4–5 ties with the full prompt on both sets; only k = 1 is clearly worse.
- **How to read this.** With 500 questions the 95% CI of an EM difference is about ±4.4 points, too wide to settle a gain of 3–5 points. The 1,300-question run (`r5_4epochs`, below) found +5.9 on test and +5.2 on dev, both significant. With Qwen3-4B as the reader (`r6_qwen3_4b`) k = 2 gains +5.6 on test, Madhumita's hard-negative model gains +10.6 on test, and Anupama's evaluator finds +10 to +13 with two Qwen readers. So a real gain of about 5 points at k = 2 is the most likely reading.
- **Why can less context help?** The 8 distractors were picked to look like the question. Removing them most likely leaves a small reader like SmolLM3 less to be misled by. The oracle (59.6%) shows the most this can gain.

**Run-to-run noise.** Batched bf16 generation is not *batch-invariant*: a prompt's answer can depend on the other prompts in its batch, which change whenever MiniLM is retrained or the cache is cleared. Three runs of the same 300 full prompts gave EM 48.0%, 49.3% and 49.0%, so read a single EM number as ±1–1.5 points. In the final run most answers came from the Nov 28 cache: for `r4_len384`, 8,483 of the 8,500 test answers and 8,473 of the 8,500 dev answers. Only the 17 and 27 prompts whose kept paragraphs changed were generated again.

### Earlier run with 1,300 questions (`r5_4epochs`)

Same settings as `r1_baseline`, run on 2026-11-19 with 1,300 questions per set; the 500 above are its first 500. Its row is in `results/experiments.backup_20261128_1131.csv` (git-ignored), its answers and plot in `results/runs/r5_4epochs_*`, and its outputs in [`relevance_classifier.ipynb`](relevance_classifier.ipynb).

| Condition | EM test | EM dev | Test: EM change vs `full` (95% CI), p (Holm) | Dev: EM change vs `full` (95% CI), p (Holm) |
|---|---|---|---|---|
| `full` | 49.7% | 50.8% | – | – |
| `oracle` | 57.8% | 58.3% | – | – |
| `bm25@2` | 35.1% | 35.2% | – | – |
| **`minilm@2`** | **55.6%** | **56.1%** | **+5.9 pts (+3.3 to +8.5), < 0.001** | **+5.2 pts (+2.6 to +7.8), < 0.001** |
| `minilm@3` | 53.6% | 54.1% | +3.9 pts (+1.4 to +6.4), 0.007 | +3.2 pts (+0.9 to +5.6), 0.023 |
| `minilm@4` | 51.2% | 53.8% | +1.5 pts, 0.35 | +3.0 pts, 0.023 |
| `minilm@5` | 50.9% | 53.5% | +1.2 pts, 0.35 | +2.6 pts, 0.023 |

- With 1,300 questions the 95% CI is about ±2.7 points, narrow enough to show the k = 2–3 gain on both sets. With 300 questions none of these gains were significant.
- Fine-tuned MiniLM: dev top-2 90.45%, test top-2 89.76%, the same as `r1_baseline` above.

### Second reader: Qwen3-4B (`r6_qwen3_4b`)

Same 500 test and 500 dev questions and prompts, with `r4_len384`'s MiniLM; only the answering LLM changes to `Qwen/Qwen3-4B-Instruct-2507`. It uses 4,096-token batches and a 14 GB VRAM limit (see *Compute and run times*).

| Condition | Avg prompt tokens | Token reduction | EM (SmolLM3-3B) | EM (Qwen3-4B) | F1 (Qwen3-4B) | Answer preservation | Wrong → right / right → wrong | Tokens per correct answer | EM dev (Qwen3-4B) |
|---|---|---|---|---|---|---|---|---|---|
| `full` (10 paragraphs) | 1,497 | 0% | 47.0% | 68.4% | 77.5% | 100% | – | 2,189 | 72.2% |
| `oracle` (2 gold paragraphs) | 333 | 77% | 59.6% | 77.8% | 86.6% | 97% | 58 / 11 | 428 | 78.4% |
| `random@2` | 389 | 73% | 19.0% | 21.8% | 25.7% | 30% | 8 / 241 | 1,783 | 22.6% |
| `bm25@2` | 320 | 78% | 37.0% | 44.4% | 51.3% | 60% | 16 / 136 | 720 | 46.4% |
| **`minilm@1`** | 218 | 85% | 38.6% | 46.2% | 53.4% | 58% | 31 / 142 | 471 | 46.0% |
| **`minilm@2`** | 331 | 77% | 57.0% | **74.0%** | **82.6%** | **94%** | 50 / 22 | **448** | 74.4% |
| **`minilm@3`** | 467 | 68% | 53.6% | 73.6% | 82.6% | 93% | 49 / 23 | 635 | 76.0% |
| **`minilm@4`** | 602 | 59% | 50.0% | 72.4% | 81.9% | 93% | 43 / 23 | 832 | 75.0% |
| **`minilm@5`** | 742 | 49% | 50.0% | 70.6% | 80.0% | 94% | 31 / 20 | 1,050 | 76.0% |

*Test questions unless marked dev. Answer preservation and the wrong → right / right → wrong counts compare Qwen3-4B with its own full prompt. Prompt token counts differ a little from SmolLM3's because the chat templates differ. All conditions and McNemar tests are in `experiments/r6_qwen3_4b.ipynb`.*

- **Qwen3-4B is a much stronger reader:** full-prompt EM 68.4% vs 47.0% for SmolLM3 on test, and 72.2% vs 52.0% on dev.
- **Compression helps the stronger reader too.** MiniLM top-2 removes 77% of the prompt, keeps 94% of the correct answers and raises EM from 68.4% to 74.0% on test (+5.6 points, 95% CI +2.3 to +8.9, Holm p = 0.005). On test, k = 2–4 all beat the full prompt after Holm. On dev the gains are smaller: k = 3 (+3.8) and k = 5 (+3.8) are significant, k = 2 (+2.2, p = 0.23) is not. k = 1 is clearly worse (−22 points on test).
- **MiniLM beats BM25 by even more:** +29.6 EM points at k = 2 on test and +28.0 on dev (p < 0.001), and 4.9× cheaper per correct answer than the full prompt (448 vs 2,189 tokens).
- **Previous sweep** (300 questions, `r5_2epochs`' MiniLM): full 69.3% and `minilm@2` 73.7%, but no k ≥ 2 differed significantly from the full prompt (k = 2: p = 0.12). With 500 questions the k = 2 gain on test is significant.

### Anupama's evaluator: dense vs fine-tuned selector with two Qwen readers

Anupama built a separate evaluator, [`evaluate_qwen_hotpot.py`](evaluate_qwen_hotpot.py) with [`qwen_hotpot_data.py`](qwen_hotpot_data.py), that tests the same idea outside the notebook. It trains nothing. Details and commands are in [`QWEN_HOTPOT_EVALUATION.md`](QWEN_HOTPOT_EVALUATION.md).

| Part | Setup |
|---|---|
| Selectors | A dense bi-encoder with no project training (`sentence-transformers/multi-qa-MiniLM-L6-cos-v1`) vs our fine-tuned MiniLM cross-encoder (the best model in `models/minilm-hotpotqa-best/`) |
| Readers | `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen3-4B` with thinking off. This is not the `Qwen3-4B-Instruct-2507` of `r6_qwen3_4b`. |
| Questions | 500 test questions in the notebook's order; questions with fewer than 10 paragraphs are swapped for the next ones. The instruction is chosen on 100 dev questions, never on test. |
| Conditions | `full`, `oracle`, and each selector's top k for k = 1–5. One prompt at a time, with timings. |
| Statistics | McNemar + Holm for the four k = 2 vs `full` comparisons, with bootstrap 95% CIs. EM is also split by how many gold paragraphs appeared in training. |

It needs a finished notebook run: it checks its question order against the best run's saved answers and uses the best MiniLM. Run it with `py -3.12`; its extra package, `sentence-transformers`, is in `requirements.txt`. It writes to `results/qwen_hotpot_500/`; the folder name holds the number of test questions, so a new size never reuses an older sample.

**Result** (500 test questions, `results/qwen_hotpot_500/`, with the `r4_len384` model of the final run, run on 2026-11-30). The instruction chosen on dev is "direct" ("Return only the shortest complete answer"), with a 64-token answer cap, for both readers.

| Reader | Full EM | Oracle EM | Dense@2: all gold / EM | Cross-encoder@2: all gold / EM | Cross-encoder@2 vs full (95% CI), Holm p | Dense@2 vs full, Holm p |
|---|---|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 52.8% | 66.6% | 31.8% / 34.4% | 90.4% / **63.2%** | **+10.4 pts (+5.8 to +14.8), < 0.001** | −18.4 pts, < 0.001 |
| Qwen3-4B | 54.2% | 69.8% | 31.8% / 34.8% | 90.4% / **66.8%** | **+12.6 pts (+8.6 to +16.6), < 0.001** | −19.4 pts, < 0.001 |

- **Our cross-encoder keeps both gold paragraphs at k = 2 in 90% of questions**, against 32% for the dense selector. Both remove about 79% of the prompt tokens.
- **With the cross-encoder, k = 2 beats the full prompt for both readers**, significant after Holm. The dense selector loses 18–19 points.
- **k = 2 is the best k for both readers.** From k = 3 to 5 the cross-encoder's EM slides back towards the full prompt (Qwen3-4B: 63.8%, 61.0%, 59.2%), as in the notebook.
- **Not memorised text:** on the 55 questions whose gold paragraphs never appeared in our training data, cross-encoder@2 EM is 65.5% (Qwen2.5) and 63.6% (Qwen3), close to the full sample. Only 55 questions, so this is a rough check.
- **Same result as on Nov 28:** the run with the Nov 28 `r4_len384` model gave the same k = 2 numbers; only a few k = 1, 3 and 5 values moved by 0.2 points. Its folder is kept as `results/backup_qwen_hotpot_500_nov28/` (git-ignored).
- **Earlier 300-question run** (`results/qwen_hotpot/`, `r5_4epochs` model): +4.7 points (−1.0 to +10.3, p 0.13) for Qwen2.5 and +9.3 (+4.3 to +14.3, p 0.001) for Qwen3. With 500 questions the Qwen2.5 gain is significant too. That run counted 0 "Insufficient evidence." answers for Qwen3-4B; the real number is 605 of 3,600. This is fixed now, and EM and F1 were not affected. `py -3.12 evaluate_qwen_hotpot.py --out results/qwen_hotpot report` recomputes the counts.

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

**Full sweep** (5 MiniLM runs + `r6_qwen3_4b`, about 5 h; see *Compute and run times*). The `full`, `oracle`, `random` and `bm25` answers for all 500 questions are cached. If the Python and `transformers` versions stay the same, each MiniLM run only generates its own `minilm@k` answers.

```bash
py -3.12 run_experiments.py --fresh      # new sweep: first move the old CSV and best model to backups
py -3.12 run_experiments.py              # continue a sweep; runs already in results/experiments.csv are skipped
py -3.12 run_experiments.py r4_len384    # a single run
```

- **`--fresh` starts a new sweep.** It moves the old `results/experiments.csv` and best model to backups (`*.backup_<date>`), so the best model is picked among the new runs only. If a sweep stops, continue it **without** `--fresh`. `r6_qwen3_4b` runs last and reuses the best saved MiniLM. `r8_hard_negatives` needs Madhumita's trained model first (see *Hard-negative mining*).
- `r5_4epochs` is no longer in the script. Its 1,300-question results stay in this README, in `results/runs/` and in the backup CSV.
- Sections 1–8 fall back to the CPU without a GPU, but that is too slow for the whole dataset; lower `SAMPLE_FRAC` / `TRAIN_FRAC`.
- Section 9 needs a CUDA GPU (~6 GB download for SmolLM3, ~8 GB for Qwen3-4B). If memory is tight, lower `GEN_MAX_BATCH_TOKENS`.
- Delete `results/e2e_cache_*.jsonl` to force every answer to regenerate.

## Compute and run times

Hardware: one RTX 5070 Ti (16 GB VRAM), Intel Core Ultra 7 265KF, 32 GB RAM. Software: Python 3.12.10, torch 2.11.0 (CUDA 12.8), transformers 5.17.0.

| Job | Time | Peak VRAM |
|---|---|---|
| MiniLM fine-tuning, per epoch | 9 min (batch 64), 10 min (batch 32), 13 min (`MAX_LENGTH = 384`), 17 min (batch 16) | 1.6–2.3 GB |
| One sweep run: 4 epochs, baselines, test and dev answers | 42–73 min | 7.7–8.4 GB (SmolLM3-3B) |
| The 5 MiniLM runs | 4.4 h | – |
| `r6_qwen3_4b` (no training) | 7 min with cached answers, 30–40 min when it generates them all | 9.9 GB; 12.3 GB when it generates every answer |
| Anupama's evaluator, all stages | 56 min | – |
| Hard-negative mining, 20,000 questions | 3 min | – |
| Hard-negative training, 4 epochs (fp32) | 77 min | – |
| Its dev and test evaluation | 2.5 min | – |
| `r8_hard_negatives` (no training) | 7 min | 8.0 GB |
| The whole final run | 7.0 h | – |
| One run of the previous sweep (1 epoch) | 17–24 min | – |

- `MAX_LENGTH = 384` adds about 30% to fine-tuning time.
- Qwen3-4B needs more than 12 GB: its longest dev prompt (3,735 tokens) alone peaks at 12.2 GB. Its limit is 14 GB; with 1 GB kept free for Windows, that is 13.7 GB on this card.
- Madhumita's training script runs in fp32, and an epoch takes about 19 min, against 10 min for the notebook's bf16 training with the same settings.
- Answers are cached, so a repeated run only generates prompts it has not seen before. That is why `r6_qwen3_4b` took 7 minutes in the final run.

## Repository layout

```
relevance_classifier.ipynb            main notebook (Sections 0–11); Sections 1–10 show the outputs of r4_len384,
                                      Section 11 the summary of the final run
run_experiments.py                    runs the notebook once per run setting (papermill)
data/hotpotqa_66_manual_review.xlsx   66-question sheet for manual notes (never overwritten by the notebook)
data/hotpotqa_250_manual_review.xlsx  older 250-question sheet from run 0's 30% sample
requirements.txt
experiments/                          executed notebook of each run (r1–r4, r6–r8; r5_2epochs from the previous sweep)
results/experiments.csv               one row per run: settings, metrics, timings, peak VRAM
results/runs/                         per-run LLM answers (test and dev) and accuracy-vs-tokens plot
results/e2e_cache_*.jsonl             cached LLM answers (git-ignored)
models/minilm-hotpotqa-best/          the best fine-tuned MiniLM + best_run.json (git-ignored)
evaluate_qwen_hotpot.py               Anupama's separate evaluator: dense vs fine-tuned selector, two Qwen readers
qwen_hotpot_data.py                   its split rebuild, prompts and scoring
QWEN_HOTPOT_EVALUATION.md             how to run it and what it writes
results/qwen_hotpot*/                 its reports and answers (qwen_hotpot/ = 300 questions, qwen_hotpot_500/ = current run);
                                      the SQLite store and the files `prepare` / `rank` rebuild are git-ignored
relevance_model.py                    Madhumita's hard-negative pipeline: shared model, training and metrics
prepare_relevance_data.py             exports the notebook's split as JSONL pairs
mine_hard_negatives.py                picks the hardest distractors of the training questions
train_relevance_classifier.py         trains MiniLM with extra weight on those distractors
evaluate_relevance_classifier.py      relevance metrics for a saved checkpoint
budget_compressor.py                  keeps the best paragraphs that fit a token budget
link_hard_negative_model.py           writes best_run.json for a checkpoint of that pipeline (notebook link)
reader_memory_fixes.py                memory fixes for the Gemma 4 and Nemotron readers (r9, r10)
models/minilm-hard-negatives/         her trained model; best/ holds the chosen epoch + best_run.json (git-ignored)
results/r8_hard_negatives_*/          its dev and test relevance metrics (the per-pair scores are git-ignored)
data/model_pairs/                     the exported pairs (git-ignored)
test_*.py                             the pipeline's offline tests (pytest)
```

## What's next

The final run is done (2026-11-30), and the current results above come from it. Next steps we see:

- **Two more readers:** `r9_gemma4_e4b` and `r10_nemotron3_nano_4b` are set up; run them with `py -3.12 run_experiments.py r9_gemma4_e4b r10_nemotron3_nano_4b`.
- **GSM8K:** reuse Sections 9–9b with few-shot worked examples as the chunks (see *Hyper-parameter sweep*).
- **Other negatives:** Madhumita's pipeline makes it easy to try more than one mined distractor per question, a higher weight, or distractors from other questions.
- **More evaluation questions:** with 500 per set the 95% CI is about ±4.4 points, which is why the dev gain at k = 2 is not significant here. The 1,300-question run showed it on both sets.
