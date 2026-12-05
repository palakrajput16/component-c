# Component C, Week 4, Task 1: the four quantities on real data

Group 4. Truth at the sample size throughout.

## What this is based on

Seven datasets from Group 5's repository (rk4500/CSIT332-Component-B, folder results/, commit hash in `data/GROUP5_COMMIT.txt`): adult, bank_marketing, covertype, credit_default, diabetes130, kick, magic_gamma. The six new datasets were not available, so they are not included. When they are committed, add their names and prevalence to `DATASETS` in `src/task1_real_data.py` and rerun.

Each cell has 100 replicates (split80, cv5) or 50 (repcv5x10). 296 replicates in total were excluded because the top two classifiers tied exactly. No replicate was dropped for invalid AUC. Rules are the same as Week 3.

Power here is the share of the 15 classifier pairs that the ordinary paired t-test calls significant with the correct sign. Many pairs are truly very close, so these values are low by construction.

## Summary across datasets, cv5

Mean, with the range (lowest to highest dataset) in brackets. Chance for winner-correct with six classifiers is 0.17.

| n | Winner-correct | Kendall's tau | Optimism | Power |
|---|---|---|---|---|
| 50 | 0.32 (0.19 to 0.46) | 0.27 (0.04 to 0.52) | 0.099 (0.049 to 0.137) | 0.086 (0.041 to 0.157) |
| 100 | 0.36 (0.18 to 0.56) | 0.38 (0.12 to 0.61) | 0.067 (0.035 to 0.105) | 0.124 (0.061 to 0.223) |
| 200 | 0.47 (0.15 to 0.75) | 0.53 (0.16 to 0.82) | 0.041 (0.009 to 0.078) | 0.181 (0.067 to 0.346) |
| 500 | 0.59 (0.22 to 0.78) | 0.68 (0.36 to 0.81) | 0.020 (0.005 to 0.043) | 0.323 (0.112 to 0.595) |
| 1000 | 0.64 (0.28 to 0.92) | 0.74 (0.39 to 0.86) | 0.012 (-0.001 to 0.023) | 0.428 (0.127 to 0.642) |
| 2000 | 0.66 (0.27 to 0.94) | 0.79 (0.55 to 0.94) | 0.008 (-0.002 to 0.014) | 0.531 (0.219 to 0.753) |

Even at n = 2000 the best classifier is picked correctly only about two times in three on average, and the ordinary test finds about half of the pairs.

## Where small samples do worst

diabetes130 is the worst dataset on winner-correct, tau and power at every sample size, and has the highest optimism at n = 50, 200 and 500. At n = 100 its winner-correct is 0.18, close to chance. bank_marketing and kick come next: at n = 50 their tau is 0.26 and 0.15, against 0.52 for adult and 0.46 for magic_gamma. The best datasets at small n are adult and magic_gamma. covertype starts poorly (winner-correct 0.23 at n = 50) but improves fastest and is the best dataset from n = 1000.

## Does prevalence explain it?

Partly. The three datasets below 20% prevalence (diabetes130 11.2%, bank_marketing 11.7%, kick 12.3%) are the three with the highest optimism at n = 50, and they are the lowest or near-lowest on tau and power from n = 100 up. Across the seven datasets, cv5, the Spearman correlation between prevalence and each quantity is:

| n | Winner-correct | Tau | Optimism | Power |
|---|---|---|---|---|
| 50 | 0.32 | 0.54 | -0.82 | 0.32 |
| 100 | 0.64 | 0.75 | -0.89 | 0.86 |
| 200 | 0.68 | 0.75 | -0.82 | 0.88 |
| 500 | 0.75 | 0.89 | -0.86 | 0.96 |
| 1000 | 0.75 | 0.86 | -0.89 | 0.86 |
| 2000 | 0.71 | 0.61 | -0.68 | 0.89 |

Optimism and power show the clearest link (p below 0.05 at most sample sizes). Winner-correct is never significant (p between 0.05 and 0.48).

Three reasons not to read this as proof:

1. Only seven datasets, so each correlation rests on seven points.
2. Prevalence is not the only thing that differs. The gap between the best and second best classifier matters for winner-correct. At n = 100 it is 0.001 for diabetes130 and 0.002 for kick, but also only 0.009 for magic_gamma, which does well on tau. covertype has 49% prevalence yet does badly at n = 50.
3. At n = 50 and 11% prevalence, a subsample has about six positives, so each test fold has one or none. That is a plausible mechanism for the low-prevalence result, but this analysis does not test it directly.

Fair summary: low prevalence goes with worse results, mostly through optimism and power, but with seven datasets we cannot separate it from other differences between the datasets.

## Files

- `Results/task1_per_dataset.csv`: all four quantities, every dataset, protocol and sample size
- `Results/task1_summary_cv5.csv`: the table above, with the datasets at each end of the range
- `Results/task1_prevalence_check.csv`: the correlations
- `src/task1_real_data.py`: run with `python task1_real_data.py`
