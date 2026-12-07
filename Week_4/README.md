# Week 4 (Step 4): the calculator on real data, and the papers mapped onto it

**Component:** C
**Group:** 4
**Course:** CSIT332 - Principles of Machine Learning
**Members:** Palak Rajput, Sinchana Naik, Rouchelle Philip

## Who did what

| Task | What it covers | Done by |
|---|---|---|
| Task 1 | The four quantities on Group 5's seven real datasets, and a summary across datasets | Palak Rajput, Sinchana Naik |
| Task 2 | The planning calculator: power by true gap, overall and split by prevalence | Palak Rajput, Sinchana Naik |
| Task 3 | Ordering reliability: the table, the logistic fit and the plot | Rouchelle Philip |
| Task 4 | Mapping Component D's 107 papers onto the calculator | Rouchelle Philip |

## What we used

- **Real-data results** from Group 5 (repository rk4500/CSIT332-Component-B, folder `results/`). The commit we used is in `data/GROUP5_COMMIT.txt`. Seven datasets: adult, bank_marketing, covertype, credit_default, diabetes130, kick and magic_gamma. Group 5's six new datasets weren't ready in time, so they aren't included.
- **The audit table** `audit_merged.csv` from Component D (Group 8's repository, commit 4201693), with 107 papers.

We copied both into `data/` so the repository runs without anything else. We used the true AUC at each sample size throughout, not the asymptotic one.

## Headline

Of the 107 papers, 76 could be mapped onto the calculator. **60 of those 76 (78.9%, 95% interval 68.5% to 86.6%) are judged unreliable**, meaning a study of that size and design would put the better model first less than 80% of the time.

| Threshold | Unreliable | Share | 95% interval |
|---|---|---|---|
| below 0.70 | 49 of 76 | 64.5% | 53.3% to 74.3% |
| below 0.80 (main) | 60 of 76 | 78.9% | 68.5% to 86.6% |
| below 0.90 | 67 of 76 | 88.2% | 79.0% to 93.6% |

This is a lower bound. The observed gaps in papers are inflated by the winner's curse, and we only look at the winner and runner-up, when most papers compared more models than that. Both of these make the papers look better than they really are. It is also a preliminary figure, based on seven datasets and 107 papers.

## Folder layout

```text
Week_4/
├── README.md
├── requirements.txt
├── data/                          inputs (we don't edit these)
│   ├── results_<dataset>.csv      Group 5's replicate results, 7 datasets
│   ├── truth_<dataset>.csv        Group 5's truth files, 7 datasets
│   ├── audit_merged.csv           Component D's 107 papers
│   └── GROUP5_COMMIT.txt          the Group 5 commit we used
├── src/
│   ├── task1_real_data.py
│   ├── task2_calculator.py
│   ├── task3_ordering_reliability.py
│   └── task4_map_papers.py
├── Results/                       everything the scripts write
│   ├── task1_per_dataset.csv, task1_summary_cv5.csv, task1_prevalence_check.csv
│   ├── task2_pair_power_all_datasets.csv, task2_calculator_table.csv, task2_smallest_n.csv
│   ├── task2_power_plot_overall.png, task2_power_plot_low_prevalence.png, task2_power_plot_rest.png
│   ├── task3_reliability_per_cell.csv, task3_reliability_table.csv
│   ├── task3_logistic_coefficients.csv, task3_reliability_plot.png
│   └── mapping.csv, task4_headline.csv, task4_by_protocol.csv, task4_indeterminate_reasons.csv
└── docs/                          our write-up for each task
    ├── task1_real_data.md
    ├── task2_calculator.md
    ├── task3_reliability.md
    └── task4_mapping.md
```

## How to run it

You need Python 3 and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
cd Week_4/src
python task1_real_data.py              # about 2 minutes
python task2_calculator.py             # about 3 minutes on 2 cores
python task3_ordering_reliability.py   # a few seconds
python task4_map_papers.py             # a few seconds, needs Task 2 and Task 3 done first
```

Each script reads from `data/` and writes to `Results/`, and works no matter which folder you run it from. Nothing is random, so you get exactly the same files every time. We checked this from a fresh copy: every output came out identical to the files committed here.

To use Group 5's repository directly, or to add their new datasets once they're committed:

```bash
python task2_calculator.py --results-dir /path/to/CSIT332-Component-B/results --datasets adult bank_marketing ...
python task3_ordering_reliability.py --results-dir /path/to/CSIT332-Component-B/results --datasets adult bank_marketing ...
```

For Task 1, add the new datasets and their prevalence to `DATASETS` at the top of `task1_real_data.py`.

## The main rules

Most rules are the same as in Week 3. The full list is at the top of each script, and the reasons are in `docs/`.

- **Gap groups** (Tasks 2 and 3): under 0.01, 0.01 to 0.02, 0.02 to 0.05, 0.05 to 0.10, 0.10 or more. A pair's true gap changes with n, so a pair can be in a different group at a different sample size.
- **Pooling:** every (dataset, pair) cell counts equally.
- **Ordering reliability** (Task 3): if both models get exactly the same AUC in a replicate, we count it as wrong, because the study didn't pick out the better one.
- **Mapping** (Task 4): we follow the rules in the Step 4 sheet. We added two of our own, and both are flagged in `mapping.csv`:
  - a paper whose winner doesn't score above its runner-up gets a gap of 0 (`gap_not_positive`, 5 papers)
  - a k-fold paper whose n isn't one of the six sizes we ran gets power interpolated in ln(n) (`power_interpolated`, 4 papers)
- Papers with more than 2,000 rows are read at n = 2000 and flagged `n_above_range` (44 papers). For the 32 papers inside the calculator's range, the unreliable share is even higher: 87.5%.

## Limitations

- Only seven datasets, and only six classifiers, so the pairs aren't fully independent of each other.
- Some gap groups (mostly 0.10 or more) rest on only a few pairs, so check `n_cells` before quoting a number.
- repcv5x10 was only run up to n = 500.
- No mapped paper used repeated k-fold, so the repcv5x10 fit wasn't used in the mapping.
