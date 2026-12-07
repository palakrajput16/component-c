# CSIT332 Component C - Week 2

## Folder layout

- `src/compute_statistics.py` - Task 1 and Task 3. The tie rule and the invalid-fold rule are also in here.
- `src/task2_compare_truth.py` - Task 2, Version A and Version B.
- `src/test_edge_cases.py` - tests with small made-up data for each edge case.
- `data/reference_results.csv` - observed fold-level AUC values.
- `data/reference_truth.csv` - true AUC values at each sample size, plus the asymptotic ones.
- `data/Task1_results_table.csv` - Task 1 summary (both truths).
- `data/Task1_per_replicate.csv` - Task 1, one row per replicate.
- `data/task2_per_replicate.csv` - Task 2, one row per replicate, A and B next to each other.
- `data/task2_summary.csv` - Task 2 summary (winner-correct and optimism).
- `data/Task1_Task2_combined_results.csv` - all four quantities for A and B.
- `data/task3_power_results.csv` - power for the close pair and the wide-gap pair.
- `data/dropped_replicates.csv` - replicates we dropped because of a bad fold (empty for the reference data).
- `docs/task2_explanation.md` - explanation of both versions and the optimism difference.

## Running the code

Install pandas and scipy if needed:

```bash
python -m pip install pandas scipy
```

From the `Week_2` folder:

```bash
python src/compute_statistics.py
python src/task2_compare_truth.py
python src/test_edge_cases.py
```

Everything reads from and saves to `Week_2/data`.

## Versions

- Version A: truth at the current sample size.
- Version B: asymptotic truth (what Week 1 used).

All four quantities (winner-correct, Kendall's tau, optimism and power/sign error) depend on which truth is used, so we report all of them for both versions. Power uses the pair gb vs svm in both versions. The only thing that changes is which one counts as truly better.

## Changes after the Week 2 feedback

Tie rule: if two or more classifiers have exactly the same top mean AUC, we don't count the replicate as incorrect anymore. There is no winner, so we leave it out of winner-correct and optimism and report how many we left out. Counting ties as wrong was pulling the winner-correct rate down. Tau and power don't need a winner, so they still use the replicate.

Invalid folds: if any classifier has a bad fold in a replicate (missing fold, fold number outside 1-5, blank or out-of-range AUC, or the same fold twice with different values), we drop the whole replicate and count it. Before, we averaged over whatever folds were left, so a classifier with 3 folds was being compared with one that had 5. This doesn't happen in the reference data, but it will with real datasets.

## What changed in the numbers

No replicates were dropped. 4, 4, 2 and 1 replicates were tied at n = 50, 100, 200 and 500, so winner-correct and optimism changed a little. Tau and power stayed the same.

| n | Winner-correct A (before / now) | Winner-correct B (before / now) | Optimism A (before / now) |
|---|---|---|---|
| 50 | 0.420 / 0.438 | 0.130 / 0.135 | +0.106 / +0.107 |
| 100 | 0.400 / 0.417 | 0.100 / 0.104 | +0.056 / +0.055 |
| 200 | 0.470 / 0.480 | 0.050 / 0.051 | +0.041 / +0.039 |
| 500 | 0.690 / 0.697 | 0.080 / 0.081 | +0.022 / +0.022 |

The Week 2 sheet gives Version A optimism as +0.085, +0.062, +0.038 and +0.020. The pattern is the same, but n = 50 and 100 are still different from ours, so we will ask the professor which files and calculation they expected.

Note: `docs/Task1_Results.pdf` was made before these changes, so it still has the old numbers.
