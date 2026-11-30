# Task 1: how much does repeated CV buy, and does it rescue a small sample?

(Truth-at-n; paired replicates 1-50, n = 50, 100, 200, 500; synthetic pilot only.)

Most of the gain comes from moving off a single split, not from repeating the CV.
Going from split80 to cv5 raises Kendall's tau by 0.18 to 0.26 at every size up to 500
(all p < 0.01) and cuts optimism by 0.02 to 0.08 AUC points (significant from n = 100).
Going on from cv5 to repcv5x10 adds only about 0.04 to 0.05 tau (borderline, p = 0.04 to 0.20)
and shaves optimism by 0.003 to 0.018, because the noise that remains comes from which rows
were drawn, not from how they were partitioned. Winner-correct moves by +0.07, -0.04, +0.06
and +0.12 at n = 50, 100, 200, 500, and is only distinguishable from zero at n = 500.
It does not rescue a small sample: at n = 50, repeated CV still names the true best
classifier in 30% of replicates (1/6 = 17% by chance) and its declared winner is still
overstated by 0.084 AUC. Repeats reuse the same 50 rows, so they cannot add information
about the population. The apparent power gain at n = 50 (0.11 to 0.53 against cv5) is largely
overconfidence: the sign-error rate rises from 0.015 to 0.135, because the plain paired t-test
treats 50 correlated fold differences as independent. This is what the Nadeau-Bengio
correction in Task 3 is meant to fix.

## Notes and caveats

- The main table (unpaired) is not like-for-like across protocols: tie exclusions differ
  (split80 at n = 50 drops 28 of 100 replicates, repcv5x10 drops none) and repcv5x10 has
  50 replicates against 100. Use the paired table for comparisons between protocols.
- Under asymptotic truth, winner_correct is near zero for small n because gradient boosting
  is the asymptotic best but never the best at n <= 500. That is a different question from
  "did the estimate find the best classifier at this n", which is why both truths are reported.
- One synthetic dataset. These numbers show the machinery works, not what real data will do.
