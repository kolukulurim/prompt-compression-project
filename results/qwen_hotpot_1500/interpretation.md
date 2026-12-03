# HotpotQA Qwen evaluation

Both readers used the **direct** instruction selected on dev with a 64-token output cap. Results below use the same 1,500 questions per condition. The zero-overlap subset has 172 questions with neither gold paragraph text seen in project training.

| Reader | Selector (k=2) | All gold | EM | Δ EM vs full (95% CI) | Holm p | Tokens saved | EM on unseen text |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B-Instruct | dense | 32.9% | 38.5% | -15.1 pp (-17.8, -12.3) | 1.09e-25 | 77.9% | 34.9% |
| Qwen2.5-3B-Instruct | cross | 89.7% | 65.3% | +11.7 pp (+9.1, +14.2) | 8.54e-19 | 78.7% | 64.5% |
| Qwen3-4B | dense | 32.9% | 38.1% | -17.7 pp (-20.3, -15.1) | 7.03e-38 | 78.8% | 32.6% |
| Qwen3-4B | cross | 89.7% | 65.7% | +9.9 pp (+7.8, +12.2) | 1.21e-18 | 79.6% | 61.0% |

- **Qwen2.5-3B-Instruct**. At k=2, cross-encoder EM was higher than dense EM (65.3% vs 38.5%). The cross-encoder kept all annotated paragraphs in 89.7% of questions and the dense selector in 32.9%. This selector comparison is descriptive.
- **Qwen3-4B**. At k=2, cross-encoder EM was higher than dense EM (65.7% vs 38.1%). The cross-encoder kept all annotated paragraphs in 89.7% of questions and the dense selector in 32.9%. This selector comparison is descriptive.

The selection comparison combines architecture and training differences. The dense checkpoint was pretrained for matching queries with passages and received no project training. The cross-encoder was fine-tuned on project HotpotQA contexts. Both scored the same supplied candidates.

The project previously used this test split and tuned an earlier prompt on the first 300 questions of this sample's order. The overlap audit covers project training only. It cannot rule out overlap with the models’ original training data or detect near-duplicate text. Both readers are in the Qwen family. The paired 95% bootstrap intervals are pointwise. Significance claims use exact McNemar p-values adjusted with Holm across the four primary comparisons. A nonsignificant result does not establish equivalence.

The full k curves and overlap strata are in test_aggregate.csv. Answer-cap hits are retained and counted. The pilot used greedy decoding so both readers have the same decoding policy. No k was selected or recommended using test data.
