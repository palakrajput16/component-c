# Component C (Group 4) - Step 4, Task 2: the planning calculator

## Run

```bash
pip install pandas numpy scipy matplotlib joblib
git clone https://github.com/rk4500/CSIT332-Component-B.git      # Group 5's results
cd Week_4/src
python task2_calculator.py --results-dir /path/to/CSIT332-Component-B/results
```
Takes about 3 minutes on 2 cores. Add `--datasets ...` to include Group 5's six new datasets when they appear (the low-prevalence split uses bank_marketing, diabetes130, kick; any other dataset goes in "rest").

## Files written to `Week_4/data`

| File | Content |
|---|---|
| `task2_pair_power_all_datasets.csv` | Power and sign-error rate for every dataset x pair x n x protocol x test (2100 rows = 7 datasets x 300) |
| `task2_calculator_table.csv` | Pooled average power and sign-error rate by protocol, test, true-gap group and n, for all datasets / low prevalence / rest, with `n_cells` (how many dataset-pair cells were averaged) |
| `task2_smallest_n.csv` | Smallest n at which pooled power reaches 0.80, or "beyond 2000" |
| `task2_power_plot_overall.png`, `..._low_prevalence.png`, `..._rest.png` | Power against n, one curve per gap group, both protocols and both tests |

## Rules (same as the Week 3 code)

- Tests, power, sign-error, replicate and fold handling as in Week 3. Truth at n throughout.
- Gap groups: [0,0.01), [0.01,0.02), [0.02,0.05), [0.05,0.10), 0.10 and above. A pair's true gap changes with n, so a pair can sit in different groups at different sample sizes.
- Pooled power = plain average over all (dataset, pair) cells at that n, each cell equal weight.
- "Reaches 0.80" = pooled average power >= 0.80.
- repcv5x10 was only run to n = 500, so its cells read "beyond 500 (not run)", not "beyond 2000".
- Datasets: adult, bank_marketing, covertype, credit_default, diabetes130, kick, magic_gamma.
- No replicates dropped and no tied-truth pairs in these seven datasets.

## Caution when reading the table

Some cells average few pairs (for example the 0.10-and-above group has only 4-10 cells per n), so those values are noisy. Check `n_cells` before quoting a number.
