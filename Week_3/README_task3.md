# Component C - Week 3, Task 3 (and the Task 4 calculator)

Group 4 - Palak Rajput, Sinchana Naik, Rouchelle Philip

## Run

Put `reference_results_v2.csv` and `reference_truth_v2.csv` (from the LMS) in `Week_3/data`, then:

```bash
pip install pandas numpy scipy matplotlib
cd Week_3/src
python test_task3.py          # should print: all passed
python task3_pair_power.py    # writes the files below into ../data
```

## What it produces (in `Week_3/data`)

| File | Content |
|---|---|
| `task3_pair_power_table.csv` | 15 pairs x sizes x protocols x 2 tests: 15x6x2 (cv5) + 15x4x2 (repcv5x10) = 300 rows. Columns: true gap, power, sign-error rate, valid/dropped replicates |
| `task4_calculator_table.csv` | smallest n with power > 0.80 at gaps 0.01, 0.02, 0.05 (">2000" where never) |
| `task4_calculator_plot.png` | power vs true gap, one curve per sample size, both tests |
| `task3_test_disagreement_numbers.txt` | numbers for the half-page on where the tests disagree |

## Rules used

- Fold difference d = AUC(first) - AUC(second), paired on (repeat_id, fold_id). J = 5 for cv5, 50 for repcv5x10. Split80 gets no test.
- Ordinary test: paired t on d, J-1 df. Nadeau-Bengio: t = mean(d) / sqrt((1/J + 1/4) * var(d)), J-1 df, var with ddof = 1.
- Significant = two-sided p < 0.05. Power = significant and pointing at the truly better classifier (truth at that n). Sign-error rate = significant but pointing at the worse one. Both divided by valid replicates.
- A replicate with fewer than J valid paired folds is dropped and counted (`dropped_replicates`). Duplicate (repeat, fold) rows keep the first.
- Zero variance in d: p = 0 if the mean is non-zero, else 1.
- Replicates: 1-100 for cv5, 1-50 for repcv5x10 (sizes 50-500 only).
- A pair with identical truth at some n has no "truly better" classifier; its power and sign-error are left blank and a warning is printed.
- Calculator table: the 15 observed gaps do not include 0.01/0.02/0.05, so power(gap) is smoothed per sample size with a probit curve fitted by binomial maximum likelihood, then read at those gaps. The plot shows the raw observed points. The `repcv5x10` rows can only say "> 500" because it was not run beyond n = 500.

## Test file note

`make_test_fixture.py` builds a simulated file in the v2 format, only to test the code. Do not submit anything produced from it.
