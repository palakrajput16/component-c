# Component C - Week 3, Tasks 3 and 4: where the two tests disagree

Data: `reference_results_v2.csv` / `reference_truth_v2.csv` (synthetic pilot). cv5 uses replicates 1-100 (sizes 50-2000); repcv5x10 uses replicates 1-50 (sizes 50-500). Power and sign-error rates are over valid replicates (none were dropped). Full table: `data/task3_pair_power_table.csv`.

## Calculator: smallest n with power > 0.80 (read from a smooth curve fitted to the 15 pairs)

| True gap | cv5, ordinary | cv5, Nadeau-Bengio | repcv5x10, ordinary | repcv5x10, Nadeau-Bengio |
|---|---|---|---|---|
| 0.01 | never by n = 2000 | never by n = 2000 | not reached by n = 500 | not reached by n = 500 |
| 0.02 | never by n = 2000 | never by n = 2000 | not reached by n = 500 | not reached by n = 500 |
| 0.05 | 2000 (fitted power 0.86) | never by n = 2000 (0.59 at 2000) | 500 (0.90) | not reached by n = 500 (0.40) |

repcv5x10 was only run to n = 500, so "not reached" there says nothing about n = 1000 or 2000.

## Where the two tests disagree, and which to trust

The two tests disagree mostly on how often they declare a winner. Averaged over all 15 pairs and six sizes, the ordinary paired t-test has power 0.376 under cv5 against 0.241 for Nadeau-Bengio. Under repcv5x10 (sizes 50-500) the gap is much larger: 0.679 against 0.273. The ordinary test treats the 5 (or 50) fold differences as independent, but every pair of folds shares three-quarters of its training data. Going from 5 to 50 differences therefore shrinks its standard error by a factor of about 3 (sqrt(10)), even though the extra differences carry little new information. The corrected statistic does not do this: its denominator is dominated by the 1/4 term, so repeating the CV helps it much less.

The sign-error rate shows that the extra "power" of the ordinary test is not all real. For pairs whose true gap is below 0.01, the ordinary test points at the wrong classifier in 3.6% of replicates under cv5 (Nadeau-Bengio 1.1%) and in 30.3% under repcv5x10 (Nadeau-Bengio 1.7%). Over all pairs, the ordinary test's mean sign-error rate under repcv5x10 is 0.077 against 0.003. A test that is "significant" and wrong in nearly a third of replicates on near-tied pairs is not usable. The ordinary test under repcv5x10 also shows fitted power of 0.38-0.44 at a gap of 0.01 for every n, which is the same overconfidence rather than a real ability to detect such a small gap.

We would trust Nadeau-Bengio. Its sign-error rate stays low in every setting, and the extra power the ordinary test seems to give comes from a variance estimate that is too small. The price is low power: even at n = 2000 under cv5, a gap of 0.05 is only detected about 59% of the time, and gaps of 0.01-0.02 are essentially undetectable at any size we ran. Two limits of this result: it is one synthetic dataset, and the 15 pairs differ in more than their gap (the pair "dtree vs knn" never exceeds 0.15 power under cv5 because its true gap shrinks from 0.068 to 0.026 as n grows), so the observed curves are noisy and the 0.80 readings are model-based interpolations, not direct measurements.
