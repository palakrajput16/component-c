# Component C, Week 4, Task 2: the planning calculator

Group 4. We use the true AUC at each sample size throughout.

## The question

Before collecting data, a researcher wants to know how big the study has to be. This task answers that. If two classifiers really differ by a certain gap, how many samples do you need before a test will actually detect the difference most of the time (power of 0.80)?

## What we did

We used the same seven datasets from Group 5 as in Tasks 1 and 3 (adult, bank_marketing, covertype, credit_default, diabetes130, kick and magic_gamma). The exact commit is in `data/GROUP5_COMMIT.txt`.

For every pair of classifiers on every dataset, we worked out power and the sign-error rate in the same way as in Week 3:

- two protocols: cv5 and repcv5x10
- two tests: the ordinary paired t-test, and the Nadeau-Bengio corrected test
- power means the test is significant (p below 0.05) and picks the classifier that is truly better
- a sign error means the test is significant but picks the worse one

That gives 2,100 rows (7 datasets × 15 pairs × sample sizes × protocols × tests). No replicates had to be dropped, and no pair had two classifiers with exactly the same true AUC.

We then pooled all the pairs across datasets and grouped them by how far apart they really are: under 0.01, 0.01 to 0.02, 0.02 to 0.05, 0.05 to 0.10, and 0.10 or more. Each group's power is the plain average over its pairs. A pair can move into a different group as n changes, because the true AUC changes with n.

We did all of this three times: for all seven datasets, for the three low-prevalence ones (bank_marketing, diabetes130, kick, all below 20%), and for the other four.

## Main results (all seven datasets)

Average power under cv5:

| Test | True gap | n = 50 | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|---|
| Ordinary | 0.02 to 0.05 | 0.07 | 0.09 | 0.14 | 0.20 | 0.33 | 0.48 |
| Ordinary | 0.05 to 0.10 | 0.11 | 0.17 | 0.25 | 0.53 | 0.75 | 0.89 |
| Nadeau-Bengio | 0.02 to 0.05 | 0.02 | 0.03 | 0.05 | 0.08 | 0.16 | 0.26 |
| Nadeau-Bengio | 0.05 to 0.10 | 0.04 | 0.07 | 0.10 | 0.30 | 0.56 | 0.78 |

The full table, with every gap group and the sign-error rates, is in `Results/task2_calculator_table.csv`.

**How much data do you need?** (smallest n where average power reaches 0.80)

- With cv5 and the ordinary test, only gaps of 0.05 or more get there, and only at n = 2000.
- With cv5 and the Nadeau-Bengio test, no gap group reaches 0.80 anywhere up to n = 2000. The 0.05 to 0.10 group gets closest, at 0.78.
- For gaps under 0.05, the answer is "more than 2,000" in every case.
- repcv5x10 was only run up to n = 500. Within that range, the Nadeau-Bengio test never reaches 0.80.

So a typical study comparing two models that differ by 0.02 or 0.03 in AUC has very little chance of showing that difference is real, even with a couple of thousand samples.

## One thing to watch: the ordinary test on repcv5x10

The ordinary test looks very powerful on repcv5x10. For example, it gets a power of 0.28 even for gaps under 0.01 at n = 50. That is not good news, though. Its sign-error rate goes as high as 0.29, so it often calls the wrong model significantly better. The 50 folds of repeated CV reuse the same data, so they are not independent, and the ordinary test treats them as if they were. This is the same problem we found in Week 3, and it is why the Nadeau-Bengio numbers are the ones to trust for repeated CV.

## Low prevalence vs the rest

Low-prevalence datasets need noticeably more data. With cv5 and the ordinary test, for a gap of 0.05 to 0.10:

| | n = 500 | 1000 | 2000 |
|---|---|---|---|
| Low prevalence (bank_marketing, diabetes130, kick) | 0.26 | 0.42 | 0.65 |
| The other four | 0.65 | 0.87 | 0.98 |

The other four reach 0.80 by n = 1000. The low-prevalence group still hasn't got there at n = 2000. This matches what we saw in Task 1.

## Limitations

- **Some cells rest on very few pairs.** The "0.10 or more" group has only 4 to 10 pairs at most sample sizes, and none at all in some cells of the split tables. That is why it sometimes looks worse than the 0.05 to 0.10 group. Check the `n_cells` column before quoting a number.
- **Only seven datasets.** Group 5's six new datasets weren't ready in time. The script will take them with `--datasets` once they're committed.
- **The pairs aren't independent.** There are only six classifiers, so the same classifier shows up in several pairs.
- **repcv5x10 stops at n = 500.**

## Files

- `Results/task2_pair_power_all_datasets.csv`: power and sign-error for every dataset, pair, protocol, test and sample size
- `Results/task2_calculator_table.csv`: the pooled table, for all datasets, low prevalence and the rest
- `Results/task2_smallest_n.csv`: the smallest n reaching 0.80, or "beyond 2000" / "beyond 500 (not run)"
- `Results/task2_power_plot_overall.png`, `..._low_prevalence.png`, `..._rest.png`: power against n, one line per gap group
- `src/task2_calculator.py`: the code
