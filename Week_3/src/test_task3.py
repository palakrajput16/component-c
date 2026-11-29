"""Checks for task3_pair_power.py. Should end with: all passed."""
import numpy as np
from scipy import stats
from task3_pair_power import ordinary_p, nb_p, fold_table
import pandas as pd

# hand-calculable case: d = [0.02, 0.04, 0.00, 0.02, 0.02], J = 5
d = np.array([0.02, 0.04, 0.00, 0.02, 0.02])
mean, var = 0.02, np.var(d, ddof=1)          # var = 0.0002
t_ord = mean / np.sqrt(var / 5)              # = 3.1623
t_nb = mean / np.sqrt((1 / 5 + 0.25) * var)  # = 2.1082  (0.45 * 0.0002)
assert abs(var - 0.0002) < 1e-12
assert abs(ordinary_p(d) - 2 * stats.t.sf(t_ord, 4)) < 1e-12
assert abs(nb_p(d) - 2 * stats.t.sf(t_nb, 4)) < 1e-12
assert abs(ordinary_p(d) - stats.ttest_rel(d + 0.5, np.full(5, 0.5)).pvalue) < 1e-9
assert abs(t_ord - 3.1623) < 1e-3 and abs(t_nb - 2.1082) < 1e-3
assert nb_p(d) > ordinary_p(d)               # correction is always more conservative
# J=50: inflation factor sqrt((1/50+1/4)/(1/50)) = sqrt(13.5)
d50 = np.random.default_rng(1).normal(0.01, 0.02, 50)
t1 = d50.mean() / np.sqrt(d50.var(ddof=1) / 50)
t2 = d50.mean() / np.sqrt((1 / 50 + 0.25) * d50.var(ddof=1))
assert abs(t1 / t2 - np.sqrt(13.5)) < 1e-9
# zero variance
assert ordinary_p(np.zeros(5)) == 1.0 and nb_p(np.full(5, 0.01)) == 0.0

# fold_table: duplicates dropped, missing value -> replicate invalid
rows = []
for c, base in (("a", .8), ("b", .7)):
    for f in range(1, 6):
        rows.append(dict(classifier_id=c, repeat_id=1, fold_id=f, auc=base + f / 100))
df = pd.DataFrame(rows)
dd, ok = fold_table(df, "a", "b", 5)
assert ok and np.allclose(dd, 0.1)
df2 = pd.concat([df, df.iloc[[0]]])                      # duplicate row
assert fold_table(df2, "a", "b", 5)[1]
df3 = df.copy(); df3.loc[0, "auc"] = np.nan              # missing fold
assert not fold_table(df3, "a", "b", 5)[1]
print("all passed")
