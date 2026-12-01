# Task 2: does trying more models help?

Group 4 (Palak Rajput, Sinchana Naik, Rouchelle Philip). cv5 only, 100 replicates at each of n = 50, 100, 200, 500, 1000, 2000, synthetic pilot (`reference_results_v2.csv`, `reference_truth_v2.csv`). For each k, every subset of k classifiers from the six (15, 20, 15, 6, 1 subsets). Within a subset the declared winner is the member with the highest mean cv5 AUC. Winner-correct = it is also the member with the highest truth. Optimism = its cv5 AUC minus its own truth. Rates are computed per subset, then averaged over the subsets of that size. Truth at the sample size; the asymptotic version is in the table file too.

Code: `src/task2_candidate_count.py` (tests: `src/test_task2.py`). Outputs: `Results/task2_candidate_count_table.csv`, `Results/task2_per_subset.csv`, `Results/task2_candidate_count_plot.png`.

## Candidate-count table (truth at n)

Winner-correct, with chance (1/k) in brackets:

| n | k = 2 (0.50) | k = 3 (0.33) | k = 4 (0.25) | k = 5 (0.20) | k = 6 (0.17) |
|--:|--:|--:|--:|--:|--:|
| 50 | 0.68 | 0.52 | 0.42 | 0.34 | 0.27 |
| 100 | 0.78 | 0.65 | 0.57 | 0.52 | 0.47 |
| 200 | 0.84 | 0.69 | 0.56 | 0.45 | 0.32 |
| 500 | 0.90 | 0.79 | 0.71 | 0.65 | 0.57 |
| 1000 | 0.92 | 0.85 | 0.81 | 0.82 | 0.88 |
| 2000 | 0.96 | 0.94 | 0.95 | 0.97 | 0.98 |

Mean optimism of the declared winner (AUC points):

| n | k = 2 | k = 3 | k = 4 | k = 5 | k = 6 |
|--:|--:|--:|--:|--:|--:|
| 50 | +0.065 | +0.086 | +0.099 | +0.109 | +0.115 |
| 100 | +0.029 | +0.041 | +0.048 | +0.053 | +0.057 |
| 200 | +0.021 | +0.028 | +0.033 | +0.036 | +0.039 |
| 500 | +0.011 | +0.014 | +0.016 | +0.018 | +0.019 |
| 1000 | +0.014 | +0.016 | +0.017 | +0.018 | +0.018 |
| 2000 | +0.014 | +0.015 | +0.015 | +0.015 | +0.015 |

Rules: replicates with an exact tie for first inside a subset are excluded from that subset and counted (e.g. 9 of 100 at n = 50, k = 6; 0 from n = 1000). No replicate had an invalid fold, so none was dropped. The k = 6 row reproduces the cv5 rows of the Task 1 protocol table exactly.

## Why optimism grows with k

The declared winner is the maximum of k noisy estimates, and the maximum of more noisy numbers is more likely to be one whose noise happened to push it up, so its estimate sits further above its own truth. This is a selection bias, not noise: it is positive in every one of the 342 subset-and-size combinations (57 subsets × 6 sizes), it grows with k, and running more replicates would not make it smaller, only more precise.

## Does comparing more models make the declared winner more or less trustworthy?

Less, in the two senses that matter to a reader. The headline number is more inflated with every extra model: at n = 50 the winner's reported AUC is overstated by 0.065 when two models are compared and by 0.115 when six are, and it rises with k at every sample size, though by n = 2000 it has flattened to about +0.015. The winner is also less often the right one in absolute terms: at n ≤ 500 winner-correct falls steadily with k (at n = 50 from 0.68 to 0.27). It always beats 1/k, and its ratio to chance rises with k, so the comparison is doing real work; but "better than picking at random" is not the claim a paper makes. The claim is "this is the best model", and at n = 50 with six candidates that claim is right about one time in four.

The pattern is not a law of k alone. What decides winner-correct is the true gap between the best and second-best model *inside the set*. At n = 200 the SVM and logistic regression are effectively tied in truth (gap 0.0003), so any set containing both is close to a coin flip (0.39 for that pair alone), and the full set drops to 0.32. At n = 1000 and 2000 the SVM leads clearly, so adding it to a set makes the winner easier to find, and winner-correct rises from k = 4 to k = 6; the hardest sets there are those without the SVM, where gradient boosting, logistic regression and random forest are within 0.01 of each other (gb vs logreg alone: 0.50 at n = 1000). So more candidates hurt when they add close competitors and can help when they add a clear leader, but a researcher cannot tell which case she is in, and the optimism cost is paid either way.

## Caveats

- One synthetic dataset. The numbers show the machinery works; the size of the effect will be re-estimated across datasets.
- Subsets of the same k are not independent (they share classifiers and replicates), so the min-max range across subsets in the table file describes spread, not uncertainty.
- Under asymptotic truth the winner-correct rate for the full set is near zero at every n, because gradient boosting is the asymptotic best but is never the best at any n we ran. That answers a different question, which is why the truth-at-n version is the main result.
