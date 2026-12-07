# Week 2 Task 2 - Comparing the Two Definitions of Truth

**Version A** compares each replicate with the true AUCs at the current sample size. **Version B** compares it with the asymptotic true AUCs. After the feedback we worked out all four quantities both ways, since all of them depend on which truth is used.

| n | Winner-correct A | Winner-correct B | Tau A | Tau B | Optimism A | Optimism B | Power A | Power B | Sign error A | Sign error B |
|---|---|---|---|---|---|---|---|---|---|---|
| 50 | 0.438 | 0.135 | 0.317 | 0.018 | +0.107 | -0.033 | 0.03 | 0.03 | 0.05 | 0.05 |
| 100 | 0.417 | 0.104 | 0.509 | 0.201 | +0.055 | -0.044 | 0.06 | 0.02 | 0.02 | 0.06 |
| 200 | 0.480 | 0.051 | 0.691 | 0.336 | +0.039 | -0.023 | 0.11 | 0.00 | 0.00 | 0.11 |
| 500 | 0.697 | 0.081 | 0.806 | 0.473 | +0.022 | -0.009 | 0.20 | 0.00 | 0.00 | 0.20 |

(Power and sign error are for gb vs svm in both versions.)

Version A looks the way we expected. Optimism is positive and gets smaller as n grows, and winner-correct and tau both go up. Version B has negative optimism at every sample size, a low winner-correct rate (between 0.05 and 0.14) and a much lower tau. This is because Version B always uses the asymptotic ranking, where gb is best, even though a different classifier is actually best at the current sample size (logreg at n = 50 and 100, svm at n = 200 and 500).

Power shows this most clearly. From n = 100 up, svm is truly better than gb at that sample size, but gb is better asymptotically. So the same significant test results count as correct under Version A and as sign errors under Version B. That's why power A is equal to sign error B at n = 100, 200 and 500. Whether a result is "right" or "wrong" depends entirely on which truth we pick.

Our Version A optimism values are **+0.107, +0.055, +0.039 and +0.022** for n = 50, 100, 200 and 500. The Week 2 sheet says **+0.085, +0.062, +0.038 and +0.020**. The pattern is similar, but n = 50 and 100 are different. Note: we need to ask which input files and calculation method were intended. We haven't changed our values to make them match.

## Tie handling

If classifiers share the highest mean AUC, there is no winner for that replicate. We leave it out of winner-correct and optimism and report how many we left out (4, 4, 2 and 1 at n = 50, 100, 200 and 500). We used to count these as incorrect, but that pulls the winner-correct rate down. Tau and power still use these replicates.

## Invalid folds

If any classifier has a bad fold in a replicate, we drop the whole replicate and count it, instead of averaging over the folds that are left. None of the reference replicates were dropped.
