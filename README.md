# Component C: the statistics and the calculator

**Course:** CSIT332 Principles of Machine Learning, semester project
**Component:** C (statistics, sample-size calculator, paper mapping)
**Group:** 4
**Members:** Palak Rajput, Sinchana Naik, Rouchelle Philip
**Repository:** https://github.com/palakrajput16/component-c

## What this repository does

Applied studies often compare several classifiers on a few hundred samples and name the best one. This project measures how often that conclusion can be trusted. Component B runs thousands of small simulated studies on real datasets where every classifier's true performance is known. Component C (this repository) turns those results into statistics, a planning calculator, and a verdict on published papers coded by Component D.

We always compare a simulated study with the **true AUC at the same sample size**, not the large-sample (asymptotic) AUC. Week 2 showed why: with the asymptotic truth, optimism came out negative, which is impossible.

## Headline results (Week 4)

Based on seven real datasets (adult, bank_marketing, covertype, credit_default, diabetes130, kick, magic_gamma) and 107 published papers.

- With six classifiers and cv5, the true best model is named 36% of the time at n = 100 (chance is 17%) and 66% at n = 2000.
- The winner's AUC is overstated by 0.067 at n = 100 and by 0.008 at n = 2000.
- With cv5 and the ordinary paired t-test, only true gaps of 0.05 or more reach 80% power, and only at n = 2000. With the Nadeau-Bengio corrected test, no gap group reaches 0.80 by n = 2000.
- 76 of the 107 papers could be mapped. 60 of them (78.9%, 95% CI 68.5% to 86.6%) would put the truly better model first less than 80% of the time. Single-split papers are the weakest: median reliability 0.61, against 0.83 for cross-validation.
- The 78.9% is probably a lower bound (winner's curse; only the top two models are compared).

## Repository layout

```text
component-c/
├── README.md
├── Week_1/   definitions, edge cases, verification (no real data)
├── Week_2/   reference results, two versions of truth, close and wide pair power
├── Week_3/   three protocols, candidate count, pair-level power, first calculator
└── Week_4/   real datasets, final calculator, reliability model, paper mapping
    ├── data/      inputs (Group 5 results and truth, audit_merged.csv, commit notes)
    ├── src/       task1_real_data.py, task2_calculator.py,
    │              task3_ordering_reliability.py, task4_map_papers.py
    ├── Results/   all tables, plots and mapping.csv
    ├── docs/      one write-up per task
    ├── requirements.txt
    └── README.md  details for Week 4
```

## How to run

```bash
pip install -r Week_4/requirements.txt
cd Week_4/src
python task1_real_data.py             # four quantities on seven datasets (about 2 minutes)
python task2_calculator.py            # power calculator, three groupings (about 3 minutes)
python task3_ordering_reliability.py  # reliability table and logistic fit (seconds)
python task4_map_papers.py            # maps the 107 papers (needs tasks 2 and 3 first)
```

About 5 minutes in total on a 2-core machine. Nothing is random. Scripts find their data relative to their own location, so they can be run from any folder. The pinned versions are in `Week_4/requirements.txt` (tested with Python 3.13).

Earlier weeks:

```bash
cd Week_1/src && python test_edge_cases.py      # should end with: 56 passed, 0 failed
cd Week_2/src && python compute_statistics.py   # Task 1 and Task 3; test_edge_cases.py: 15 passed
cd Week_3/src && python task1_protocols.py && python task2_candidate_count.py && python task3_pair_power.py
```

## Inputs and where they come from

| Input | Source | Pinned to |
|---|---|---|
| Replicate results and truth for 7 real datasets | Group 5, Component B: https://github.com/rk4500/CSIT332-Component-B | commit 6aaadc6 (see `Week_4/data/GROUP5_COMMIT.txt`) |
| Coded table of 107 published papers | Groups 3 and 8, Component D: https://github.com/VivekRay19/ML-Semester-Research-Project | commit 4201693 (copy in `Week_4/data/audit_merged.csv`) |

## What each week covers

| Week | Task | Where |
|---|---|---|
| 1 | Definitions with worked examples, edge cases, verification of our own code, ambiguity list | `Week_1/docs/` |
| 2 | Four quantities on the reference run; two versions of truth and why they differ; power for a close and a wide pair | `Week_2/` |
| 3 | Protocols (split80, cv5, repcv5x10); does trying more models help; power for all 15 pairs with two tests; first calculator | `Week_3/` |
| 4 | Four quantities on real data; planning calculator; ordering reliability; mapping of published papers; headline | `Week_4/` |

## Decisions we made where the instructions were silent

- Exact ties for first place are left out of winner-correct in Task 1 (296 replicates, reported). In Task 3 a tie counts as a wrong ordering (1,341 ties), because the study did not identify the better model.
- A replicate with an invalid fold is dropped and counted (none occurred in Week 4).
- When pooling pairs, every (dataset, pair) cell has equal weight.
- A paper whose winner does not score above its runner-up gets a gap of 0 and the flag `gap_not_positive` (5 papers).
- For k-fold papers whose sample size is not one of the calculator's six sizes, power is interpolated in ln(n) (flag `power_interpolated`, 4 papers).

Full list of ambiguities and assumptions: `Week_1/docs/Ambiguity_List.md`.

## Limitations

- Only seven datasets. Group 5's six additional datasets were not used in these results.
- Cells are thin and linked: six classifiers share 15 pairs, and the 0.10-or-more gap group rests on only 4 to 10 pairs at most sizes.
- repcv5x10 was only run up to n = 500.
- One reliability curve is fitted for all datasets, so low-prevalence data is not treated separately.
- The reliability of a paper is read from its reported gap, which is inflated by the winner's curse, so the unreliable share is a lower bound.

## Where to read more

- `Week_4/README.md` and `Week_4/docs/`: one write-up per task with every table and the reasoning.
- `Week_4/Results/mapping.csv`: the verdict for every paper.
