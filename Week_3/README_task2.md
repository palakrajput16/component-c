# Component C - Week 3, Task 2: does trying more models help?

Group 4 - Palak Rajput, Sinchana Naik, Rouchelle Philip

## Run

`reference_results_v2.csv` and `reference_truth_v2.csv` (from the LMS) must be in `Week_3/data`.

```bash
pip install pandas numpy matplotlib
cd Week_3/src
python test_task2.py              # should print: all passed
python task2_candidate_count.py   # writes the files below into ../Results
```

## What it produces (in `Week_3/Results`)

| File | Content |
|---|---|
| `task2_candidate_count_table.csv` | One row per truth version x sample size x k: number of subsets, winner-correct (mean, min, max over subsets), 1/k, winner-correct x k, mean optimism, ties excluded, replicates valid / dropped |
| `task2_per_subset.csv` | Every subset at every sample size (57 subsets x 6 sizes x 2 truths) |
| `task2_candidate_count_plot.png` | Winner-correct vs k beside 1/k, and optimism vs k; one curve per sample size (truth at n) |
| `task2_dropped_replicates.csv` | Replicates dropped for invalid folds, with the reason (empty on the reference data) |

Write-up, with both tables and the explanation: `docs/task2_candidate_count.md`.

## Rules used

- cv5 rows only. A replicate's AUC for a classifier is the mean of its five folds.
- For k = 2-6, every subset of k classifiers (15, 20, 15, 6, 1). Declared winner = highest mean AUC within the subset. Winner-correct = it is the subset member with the highest truth. Optimism = winner's AUC minus the winner's own truth. Each subset gets a rate over its replicates; the rates are averaged across subsets of the same k.
- Main result uses truth at the sample size; asymptotic truth is reported as well (Task 0).
- Exact tie for first inside a subset (12 decimals): replicate excluded from that subset only, and counted.
- Invalid fold (missing fold or classifier, blank / non-numeric / out-of-range AUC, fold_id outside 1-5, two different AUCs for one fold): the replicate is dropped for every subset, so every k uses the same replicates. Exact duplicate rows are collapsed. Same rules as `Week_2/src/stats_core.py`.
- Check: the k = 6 row equals the cv5 rows of `Results/task1_protocol_table.csv`.
