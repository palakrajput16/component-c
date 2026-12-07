# Component C, Week 4, Task 3: ordering reliability

Group 4. We use the true AUC at each sample size throughout.

## What we are measuring and why

Most papers in Component D's list test their models on one train/test split and never check whether the difference between the top two models is real. We can't work out power for papers like that, because power needs fold-level results and a statistical test.

So we ask a simpler question instead. Say two models really differ by some amount. If you run a study of a certain size and design, how often does it put the better model first? We call this the **ordering reliability**. A coin flip would get it right half the time, so 0.5 means the study is no better than chance.

## What data we used

We used Group 5's results for seven datasets: adult, bank_marketing, covertype, credit_default, diabetes130, kick and magic_gamma. They come from rk4500/CSIT332-Component-B, and the exact commit is in `data/GROUP5_COMMIT.txt`. Group 5's six new datasets weren't ready yet, so they aren't included.

That gives us:

- 6 classifiers, so 15 pairs to compare
- 3 ways of testing: split80 (one 80/20 split), cv5 (5-fold cross-validation) and repcv5x10 (5-fold repeated 10 times)
- 1,680 combinations of dataset, pair, testing method and sample size in total
- 100 repeated studies for each combination with split80 and cv5, and 50 with repcv5x10, which was only run up to n = 500

No pair had two models with exactly the same true AUC, and no study had to be thrown out.

## How we did it

**Step 1: count how often each study gets the order right.** For each repeated study we took each model's AUC (the average across folds, if there was more than one fold). Then we checked whether the truly better model had the higher score. The reliability is simply the share of studies where it did.

If both models scored exactly the same, we counted that as wrong, because the study didn't pick out the better model. This happened 1,341 times, almost always with split80 at small sample sizes (1,296 times). A single small test set can only give a few possible AUC values, so ties are common there. cv5 had 45 ties and repcv5x10 had none.

**Step 2: group by how far apart the models really are.** We put every result into one of five groups by the true gap between the two models, the same groups as in Task 2: under 0.01, 0.01 to 0.02, 0.02 to 0.05, 0.05 to 0.10, and 0.10 or more. Then we averaged within each group, giving every result equal weight. A pair can move from one group to another as the sample size changes, because the true AUC changes with sample size.

**Step 3: fit a smooth curve.** To get a reliability value for any gap and any sample size, and not just the five groups, we fitted a logistic regression separately for each testing method. It predicts whether a study got the order right from three things: the true gap, the log of the sample size, and the two multiplied together.

logit P(right order) = b0 + b1·gap + b2·ln(n) + b3·gap·ln(n)

## Results

How often the better model comes first, averaged over the seven datasets:

| Method | True gap | n = 50 | 100 | 200 | 500 | 1000 | 2000 |
|---|---|---|---|---|---|---|---|
| split80 | under 0.01 | 0.46 | 0.50 | 0.50 | 0.57 | 0.56 | 0.58 |
| | 0.01 to 0.02 | 0.48 | 0.50 | 0.53 | 0.61 | 0.64 | 0.68 |
| | 0.02 to 0.05 | 0.52 | 0.59 | 0.65 | 0.68 | 0.76 | 0.84 |
| | 0.05 to 0.10 | 0.59 | 0.66 | 0.74 | 0.86 | 0.93 | 0.97 |
| | 0.10 or more | 0.71 | 0.88 | 0.88 | 0.91 | 0.95 | 0.99 |
| cv5 | under 0.01 | 0.51 | 0.52 | 0.53 | 0.57 | 0.63 | 0.65 |
| | 0.01 to 0.02 | 0.53 | 0.56 | 0.62 | 0.70 | 0.76 | 0.82 |
| | 0.02 to 0.05 | 0.61 | 0.68 | 0.75 | 0.81 | 0.89 | 0.94 |
| | 0.05 to 0.10 | 0.72 | 0.80 | 0.88 | 0.97 | 0.99 | 1.00 |
| | 0.10 or more | 0.85 | 0.99 | 0.98 | 0.98 | 0.99 | 1.00 |
| repcv5x10 | under 0.01 | 0.50 | 0.51 | 0.54 | 0.60 | not run | not run |
| | 0.01 to 0.02 | 0.59 | 0.57 | 0.61 | 0.73 | not run | not run |
| | 0.02 to 0.05 | 0.63 | 0.70 | 0.78 | 0.84 | not run | not run |
| | 0.05 to 0.10 | 0.76 | 0.84 | 0.92 | 0.98 | not run | not run |
| | 0.10 or more | 0.88 | 1.00 | 0.99 | 0.99 | not run | not run |

**Checking our work.** The Step 4 instructions gave an example row for the 0.02 to 0.05 group. Our row matches it exactly, for every sample size and all three methods.

**What this means in practice.** Picture a paper with 200 patients, one 80/20 split, and two models that are really 0.03 apart. It gets the order right only about 65% of the time, roughly two times out of three. With 5-fold cross-validation that goes up to 75%. To reach 80% for a gap that size, a single split needs about 2,000 samples, while cv5 needs about 500.

Three patterns stand out:

- Small gaps are very hard to see. When the models are less than 0.01 apart, even 2,000 samples barely beat a coin flip.
- Cross-validation always helps. At the same sample size, cv5 orders models correctly more often than a single split does.
- Repeating cross-validation helps a little more, but not much more than cv5.

One word of caution: each number in the table is an average of somewhere between 4 and 41 results. Some cells, like "0.10 or more" at n = 100, rest on only 4, so they jump around. Check the `n_cells` column in the CSV before quoting a number.

## The fitted curve

| Method | b0 (start) | b1 (gap) | b2 (ln n) | b3 (gap × ln n) |
|---|---|---|---|---|
| split80 | −0.662 (0.064) | −26.54 (1.36) | 0.112 (0.011) | 8.58 (0.26) |
| cv5 | −0.637 (0.070) | −40.36 (1.90) | 0.129 (0.013) | 13.78 (0.39) |
| repcv5x10 | −0.346 (0.163) | −42.79 (4.19) | 0.065 (0.034) | 15.12 (0.91) |

The numbers in brackets are standard errors.

The most important number is b3. It says that **the same gap gets easier to spot as the study gets bigger**, and that this effect is stronger for cross-validation than for a single split. The b1 value is negative, but don't read too much into it: it describes a study with just one sample (ln n = 0), which is far outside anything we ran. For every sample size we actually used, a bigger gap always means a higher chance of getting the order right.

**Does the curve match the table?** Mostly, yes. For cells built from at least 5 results, the biggest difference between the curve and the table is 0.029 for cv5, 0.044 for split80 and 0.055 for repcv5x10. Most cells are within 0.02. The curve is weakest in two places:

- Big gaps at small sample sizes, where it guesses a little low. For example, split80 with a gap of 0.10 or more at n = 100 is 0.88 in the table and 0.83 from the curve, but that cell rests on only 4 results.
- The smallest gaps, where the real results level off near 0.5.

For split80 the curve dips slightly below 0.5 at very small gaps (0.45 at n = 50). That's not a mistake. It comes from the ties described above, which we count as wrong.

Task 4 uses these numbers to estimate the reliability of each published paper from its testing method, gap and sample size.

## Limitations

- **Only seven datasets.** Adding Group 5's six new datasets could shift these numbers.
- **The same models appear in many pairs.** There are only six classifiers, so the results within a gap group aren't fully independent of each other.
- **One curve for all datasets.** The curve averages over every dataset. In Task 1, datasets with few positive cases did worse, and this curve doesn't separate them out.
- **repcv5x10 only goes up to n = 500.**

## Files

- `Results/task3_reliability_per_cell.csv`: the reliability for every dataset, pair, method and sample size, plus the true gap, which model is truly better, and how many studies were used, dropped or tied
- `Results/task3_reliability_table.csv`: the table above in long format, with the number of results behind each cell, the average true gap, the curve's value, and the difference between them
- `Results/task3_logistic_coefficients.csv`: the curve's numbers, with standard errors
- `Results/task3_reliability_plot.png`: the table as dots and the fitted curve as lines, one panel per method
- `src/task3_ordering_reliability.py`: the code
