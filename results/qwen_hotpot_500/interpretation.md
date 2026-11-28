# HotpotQA Qwen evaluation

Both readers used the **direct** instruction selected on dev with a 64-token output cap. Results below use the same 500 questions per condition. The zero-overlap subset has 55 questions with neither gold paragraph text seen in project training.

| Reader | Selector (k=2) | All gold | EM | Δ EM vs full (95% CI) | Holm p | Tokens saved | EM on unseen text |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B-Instruct | dense | 31.8% | 34.4% | -18.4 pp (-23.4, -13.4) | 1.68e-12 | 77.8% | 36.4% |
| Qwen2.5-3B-Instruct | cross | 90.4% | 63.2% | +10.4 pp (+5.8, +14.8) | 8.23e-06 | 78.8% | 65.5% |
| Qwen3-4B | dense | 31.8% | 34.8% | -19.4 pp (-24.2, -14.8) | 3.14e-15 | 78.7% | 34.5% |
| Qwen3-4B | cross | 90.4% | 66.8% | +12.6 pp (+8.6, +16.6) | 1.28e-09 | 79.7% | 63.6% |

- **Qwen2.5-3B-Instruct**. At k=2, cross-encoder EM was higher than dense EM (63.2% vs 34.4%). The cross-encoder kept all annotated paragraphs in 90.4% of questions and the dense selector in 31.8%. This selector comparison is descriptive.
- **Qwen3-4B**. At k=2, cross-encoder EM was higher than dense EM (66.8% vs 34.8%). The cross-encoder kept all annotated paragraphs in 90.4% of questions and the dense selector in 31.8%. This selector comparison is descriptive.

The selection comparison combines architecture and training differences. The dense checkpoint was pretrained for matching queries with passages and received no project training. The cross-encoder was fine-tuned on project HotpotQA contexts. Both scored the same supplied candidates.

The project previously used this test split and tuned an earlier prompt on the first 300 questions of this sample's order. The overlap audit covers project training only. It cannot rule out overlap with the models’ original training data or detect near-duplicate text. Both readers are in the Qwen family. The paired 95% bootstrap intervals are pointwise. Significance claims use exact McNemar p-values adjusted with Holm across the four primary comparisons. A nonsignificant result does not establish equivalence.

The full k curves and overlap strata are in test_aggregate.csv. Answer-cap hits are retained and counted. The pilot used greedy decoding so both readers have the same decoding policy. No k was selected or recommended using test data.
