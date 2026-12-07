# Component C (Group 4) - Step 4, Task 4: published papers mapped onto the calculator

Inputs: Component D's `audit_merged.csv` (107 papers, commit 4201693), our Task 3 logistic fit (`task3_logistic_coefficients.csv`) and our Task 2 power table. Code: `src/task4_map_papers.py`.

## How many papers could be mapped

76 of the 107 papers were mapped. 31 are indeterminate. A paper can have more than one reason:

| Reason | Papers |
|---|---|
| runner_up_score is NR | 10 |
| protocol external | 10 |
| protocol other | 7 |
| gap_metric accuracy | 6 |
| gap_metric other | 2 |
| protocol bootstrap | 1 |
| sample_size is NR | 1 |
| winner_score is NR | 1 |

Of the 76 mapped papers, 61 use a holdout split (split80) and 15 use k-fold or nested CV (cv5). No paper uses repeated k-fold.

## Headline: share of mapped papers judged unreliable (95% Wilson interval)

| Threshold | Unreliable | Share | 95% interval |
|---|---|---|---|
| reliability < 0.70 | 49 of 76 | 64.5% | 53.3% to 74.3% |
| reliability < 0.80 (main verdict) | 60 of 76 | 78.9% | 68.5% to 86.6% |
| reliability < 0.90 | 67 of 76 | 88.2% | 79.0% to 93.6% |

Holdout papers are the weak group: median estimated reliability is 0.61, against 0.83 for the cv5 papers.

## Things to say when presenting this

- **Lower bound.** The observed gap is inflated by the winner's curse, so the true gap is usually smaller and the true reliability lower. The rule also looks only at the winner and the runner-up, while most papers compared more models. So the unreliable share is, if anything, an underestimate.
- **Papers above n = 2000.** 44 of the 76 mapped papers have more than 2,000 rows, so they were read at n = 2000 and flagged `n_above_range`. Reliability rises with n, so this works against those papers. For the 32 papers inside the calculator's range, the unreliable share is 87.5% (95% interval 71.9% to 95.0%) at 0.80, 71.9% at 0.70 and 93.8% at 0.90. Both numbers are in `task4_headline.csv`. Report the 76-paper headline, but mention that the within-range figure points the same way.
- **Zero or negative gaps.** 5 mapped papers have an observed gap of zero or below (the winner's table score is not above the runner-up's). The fit only covers gaps of 0 or more, so their gap was set to 0 and they are flagged `gap_not_positive`. This was our decision and is not in the instructions.
- **Few real k-fold results.** Nadeau-Bengio power for the 14 k-fold papers (nested CV excluded) has a median of 0.15 and a maximum of 0.79. None reaches 0.80. For 4 of them, n is not on the calculator's six sizes, so power was interpolated in ln(n) (`power_interpolated`).
- **Preliminary.** The calculator rests on seven datasets and the mapping on 107 papers, so the figures are the current estimate, not a settled one.
