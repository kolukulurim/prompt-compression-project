# HotpotQA Qwen evaluation

Both readers used the **direct** instruction selected on dev with a 64-token output cap. Results below use the same 300 questions per condition. The zero-overlap subset has 33 questions with neither gold paragraph text seen in project training.

| Reader | Selector (k=2) | All gold | EM | Δ EM vs full (95% CI) | Holm p | Tokens saved | EM on unseen text |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5-3B-Instruct | dense | 34.3% | 35.7% | -21.0 pp (-27.0, -15.0) | 3.67e-10 | 77.9% | 36.4% |
| Qwen2.5-3B-Instruct | cross | 90.7% | 61.3% | +4.7 pp (-1.0, +10.3) | 0.13 | 78.8% | 66.7% |
| Qwen3-4B | dense | 34.3% | 35.7% | -20.0 pp (-25.7, -14.3) | 3.67e-10 | 78.9% | 33.3% |
| Qwen3-4B | cross | 90.7% | 65.0% | +9.3 pp (+4.3, +14.3) | 0.000994 | 79.7% | 63.6% |

- **Qwen2.5-3B-Instruct**. At k=2, cross-encoder EM was higher than dense EM (61.3% vs 35.7%). The cross-encoder kept all annotated paragraphs in 90.7% of questions and the dense selector in 34.3%. This selector comparison is descriptive.
- **Qwen3-4B**. At k=2, cross-encoder EM was higher than dense EM (65.0% vs 35.7%). The cross-encoder kept all annotated paragraphs in 90.7% of questions and the dense selector in 34.3%. This selector comparison is descriptive.

The selection comparison combines architecture and training differences. The dense checkpoint was pretrained for matching queries with passages and received no project training. The cross-encoder was fine-tuned on project HotpotQA contexts. Both scored the same supplied candidates.

The project previously used this test split and tuned an earlier prompt with the historical 300-question sample. The overlap audit covers project training only. It cannot rule out overlap with the models’ original training data or detect near-duplicate text. Both readers are in the Qwen family. The paired 95% bootstrap intervals are pointwise. Significance claims use exact McNemar p-values adjusted with Holm across the four primary comparisons. A nonsignificant result does not establish equivalence.

The full k curves and overlap strata are in test_aggregate.csv. Answer-cap hits are retained and counted. The pilot used greedy decoding so both readers have the same decoding policy. No k was selected or recommended using test data.
