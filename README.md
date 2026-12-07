# Component C

## Submission Information

**Component:** C  
**Group Number:** 4
**Week:** 1  
**Course:** CSIT332 - Principles of Machine Learning

### Contributors

- Palak Rajput
- Sinchana Naik
- Rouchelle Philip

---

## Overview

This repository contains the Week 1 work for Component C.

The implementation covers the four required statistics:

1. Winner-correct rate
2. Kendall's tau
3. Optimism
4. Power using a paired t-test for c1 vs c2

The analysis is performed for:

- `n_sub = 100`
- `n_sub = 500`

The repository also contains the supplied toy data, the extended generated results, the code used to generate the extended results, and the written hand calculations.

---

## Folder Structure

```text
component-c/
├── README.md
└── Week_1/
    ├── data/
    │   ├── truth.csv                    supplied truth (c1, c2, c3)
    │   ├── results.csv                  supplied replicate 1 (15 rows)
    │   ├── results_extended.csv         600 generated rows
    │   ├── edge_case_truth.csv          test truth (includes a truth tie)
    │   └── edge_case_results.csv        test results, one problem per replicate
    ├── docs/
    │   ├── Hand_Calculations.pdf
    │   ├── Edge_Cases.pdf               our edge-case rules
    │   └── Summary_Results.md
    └── src/
        ├── generate_results.py          makes results_extended.csv
        ├── compute_statistics.py        the four statistics and all the checks
        ├── make_edge_case_data.py       makes the edge-case test files
        └── test_edge_cases.py           56 checks (every rule + hand calculation)
```

When you run `compute_statistics.py` it also saves `<name>_summary.csv` and
`<name>_replicate_log.csv` in `data/`. The log has one line per replicate,
and says why a replicate was dropped if it was.

---

# How to Run the Code

You need Python 3 with `pandas`, `numpy` and `scipy` (`pip install pandas scipy numpy`).
The scripts find the `data/` folder by themselves, so you can run them from any folder.

```bash
cd Week_1/src
python generate_results.py          # 1. makes results_extended.csv (fixed seed, same every time)
python compute_statistics.py        # 2. the four statistics on the toy data
python make_edge_case_data.py       # 3. makes the edge-case test files
python compute_statistics.py --truth ../data/edge_case_truth.csv --results ../data/edge_case_results.csv
python test_edge_cases.py           # 4. should end with: 56 passed, 0 failed
```

---

# Results on the toy data

| Statistic | n_sub = 100 | n_sub = 500 |
|:--|--:|--:|
| Winner-correct rate | 0.90 | 1.00 |
| Mean Kendall's tau | 0.9333 | 1.0000 |
| Mean optimism | 0.004081 | -0.001884 |
| Power, c1 vs c2 | 0.30 | 0.85 |
| Sign-error rate, c1 vs c2 | 0.00 | 0.00 |

No replicates were dropped and there were no ties. These are the same numbers we had before the changes.
For replicate 1 at n_sub = 100 the code gives the same answers as our hand calculation: winner c2 (wrong),
tau = 1/3, optimism = 0.010, p = 0.351 (no detection). `test_edge_cases.py` checks this too.

---

# Edge cases (updated after feedback)

Our toy data doesn't have any of the edge cases, so we made `edge_case_results.csv`,
where each replicate has one problem on purpose:

| Replicate | What's wrong | What happens |
|:--:|:--|:--|
| 1 | nothing | used, correct detection |
| 2 | c1 and c2 tie | counted as a tie, not correct, c1 picked |
| 3 | c2 significantly beats c1 | sign error |
| 4 | blank AUC | fold dropped for all classifiers |
| 5 | AUC outside [0, 1] | fold dropped for all classifiers |
| 6 | only one usable fold | power not tested |
| 7 | all AUCs of one classifier blank | dropped |
| 8 | classifier missing | dropped |
| 9 | c1, c2, c4 (c3 missing) | dropped |
| 10 | duplicate fold row | dropped |
| 11 | unexpected fold number | dropped |
| 12 | missing fold row / unequal folds | dropped |
| 13 | all fold differences the same | power not tested |
| `edge_truthtie` | truth tie (c1 = c2) | winner-correct and power "not defined" |

What we changed in `compute_statistics.py`:

- We now check for **ties in the truth file** instead of just using `idxmax()`.
- **Classifiers aren't hardcoded.** We read them from `truth.csv`, and the folds from the protocol.
  We replaced `len(mean_auc) < 3` with a check on the actual names, so c1, c2, c4 with c3 missing gets caught.
- **Each replicate's rows are checked** first: missing, duplicate and unexpected fold rows,
  and classifiers with different folds.
- For **power**, we check the pair against truth and take the better one from truth.

All the rules are written out in `docs/Edge_Cases.pdf`.

---

## Week 2: Running the code on the reference results

Week 2 uses the reference files from the LMS, `reference_results.csv` and `reference_truth.csv` (6 classifiers, 4 sample sizes, 100 replicates each, 12,000 rows).

| Task | What it covers | Done by |
|---|---|---|
| Task 1 | The four quantities (winner-correct rate, Kendall's tau, optimism, power) on the reference files, using the abundant-data truth | Palak Rajput |
| Task 2 | Winner-correct rate and optimism computed with both versions of truth | Rouchelle Philip |
| Task 3 | Power for a close pair and a wide-gap pair | Sinchana Naik |

### Week 2 folder

```text
Week_2/
├── data/
│   ├── reference_results.csv
│   ├── reference_truth.csv
│   ├── Task1_results_table.csv
│   ├── Task1_per_replicate.csv
│   └── task3_power_results.csv
├── docs/
│   └── Task1_Results.pdf
└── src/
    ├── compute_statistics.py
    └── test_edge_cases.py
```


### How to run

```bash
cd Week_2/src
python compute_statistics.py          # Task 1 and Task 3
python compute_statistics.py task1    # Task 1 only
python compute_statistics.py task3    # Task 3 only
python test_edge_cases.py             # should end with: 15 passed, 0 failed
```

### What each file does

- `compute_statistics.py` holds Task 1 and Task 3 in one file. It finds the data folder relative to itself, so it can be run from any folder.
- `Task1_results_table.csv` has the four quantities at each of the four sample sizes.
- `Task1_per_replicate.csv` has one line per replicate (400 lines). The Task 1 table is the average of these lines.
- `task3_power_results.csv` has power and sign-error rate for the close pair and the wide-gap pair at each sample size.
- `Task1_Results.pdf` is the Task 1 write-up, with a worked example for one replicate.
- `test_edge_cases.py` checks the tie, missing-data and fold-handling rules on small made-up datasets.
