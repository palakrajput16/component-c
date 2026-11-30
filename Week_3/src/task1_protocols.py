"""
CSIT332 Week 3 | Component C | Group 4 | Task 0 + Task 1
Run from this folder:  python task1_protocols.py
Needs data/reference_results_v2.csv and data/reference_truth_v2.csv
"""
import itertools
import os
import numpy as np
import pandas as pd
from scipy import stats

# ---------- 1. load ----------
os.chdir(os.path.dirname(os.path.abspath(__file__)))   # work from this script's folder
os.makedirs("results", exist_ok=True)                  # create results/ if missing
res = pd.read_csv("data/reference_results_v2.csv")
truth = pd.read_csv("data/reference_truth_v2.csv")
CLFS = sorted(res.classifier_id.unique())          # 6 classifiers
PAIRS = list(itertools.combinations(range(6), 2))  # 15 pairs
PROTOCOLS = ["split80", "cv5", "repcv5x10"]

# truth: two versions
true_at_n = {n: g.set_index("classifier_id").true_auc[CLFS].values
             for n, g in truth[truth.n_sub != "asymptotic"].groupby(truth.n_sub.astype(str))}
true_asym = truth[truth.n_sub == "asymptotic"].set_index("classifier_id").true_auc[CLFS].values

# ---------- 2. Group 4 rule: drop a replicate if any fold is invalid ----------
res["bad"] = ~res.auc.between(0, 1)                # NaN also counts as bad
bad_reps = res.groupby(["protocol_id", "n_sub", "replicate_id"]).bad.any()
dropped = bad_reps.groupby(["protocol_id", "n_sub"]).sum()   # count per cell
res = res.join(bad_reps.rename("rep_bad"), on=["protocol_id", "n_sub", "replicate_id"])
res = res[~res.rep_bad]

# ---------- 3. the four quantities for ONE replicate ----------
def one_replicate(rows, true):
    """rows = fold-level AUCs of one replicate (columns = classifiers)."""
    est = rows.mean().values.round(10)             # replicate AUC = mean of all its rows
                                                   # (rounded so float noise cannot fake or hide a tie)
    out = dict(tie=False, winner_correct=np.nan, optimism=np.nan,
               tau=np.nan, power=np.nan, sign_error=np.nan)
    # winner / optimism / tau  (exclude exact ties for the top score)
    top2 = np.sort(est)[-2:]
    if top2[0] == top2[1]:
        out["tie"] = True
    else:
        w = est.argmax()
        out["winner_correct"] = float(w == true.argmax())
        out["optimism"] = est[w] - true[w]
        out["tau"] = stats.kendalltau(est, true).statistic
    # power: paired t-test on fold differences, every pair (needs >1 fold)
    if len(rows) > 1:
        hit, wrong = [], []
        for i, j in PAIRS:
            d = rows.iloc[:, i].values - rows.iloc[:, j].values
            if d.std(ddof=1) == 0:
                continue
            significant = stats.ttest_1samp(d, 0).pvalue < 0.05
            right_sign = np.sign(d.mean()) == np.sign(true[i] - true[j])
            hit.append(significant and right_sign)
            wrong.append(significant and not right_sign)
        out["power"], out["sign_error"] = np.mean(hit), np.mean(wrong)
    return out

# ---------- 4. loop over everything ----------
records = []
for (proto, n, rep), g in res.groupby(["protocol_id", "n_sub", "replicate_id"]):
    rows = g.pivot_table(index=["repeat_id", "fold_id"], columns="classifier_id",
                         values="auc")[CLFS]
    for version, true in [("at_n", true_at_n[str(n)]), ("asymptotic", true_asym)]:
        r = one_replicate(rows, true)
        records.append(dict(truth=version, protocol=proto, n=n, replicate=rep, **r))
reps = pd.DataFrame(records)

# ---------- 5. Table 1: protocol x sample size x truth ----------
table = reps.groupby(["truth", "protocol", "n"]).agg(
    replicates=("replicate", "size"),
    ties_excluded=("tie", "sum"),
    winner_correct=("winner_correct", "mean"),
    optimism=("optimism", "mean"),
    tau=("tau", "mean"),
    power=("power", "mean"),
    sign_error=("sign_error", "mean"),
).reset_index()
table["invalid_replicates_dropped"] = [
    int(dropped.get((p, n), 0)) for p, n in zip(table.protocol, table.n)]
table["protocol"] = pd.Categorical(table.protocol, PROTOCOLS, ordered=True)
table = table.sort_values(["truth", "n", "protocol"]).round(4)
table.to_csv("results/task1_protocol_table.csv", index=False)

# ---------- 6. Paired comparison: replicates 1-50, n <= 500, truth-at-n ----------
sub = reps[(reps.truth == "at_n") & (reps.replicate <= 50) & (reps.n <= 500)]
rows = []
for n in [50, 100, 200, 500]:
    for q in ["winner_correct", "optimism", "tau", "power"]:
        wide = sub[sub.n == n].pivot(index="replicate", columns="protocol", values=q)
        for a, b in [("cv5", "split80"), ("repcv5x10", "split80"), ("repcv5x10", "cv5")]:
            if q == "power" and b == "split80":
                continue                            # split80 has no test
            x = wide[[a, b]].dropna()               # drop replicate if excluded in either
            diff = x[a] - x[b]
            rows.append(dict(n=n, quantity=q, a=a, b=b, paired_replicates=len(x),
                             mean_a=x[a].mean(), mean_b=x[b].mean(),
                             a_minus_b=diff.mean(),
                             p_value=stats.ttest_rel(x[a], x[b]).pvalue))
pd.DataFrame(rows).round(4).to_csv("results/task1_paired_comparison.csv", index=False)

# ---------- 7. print ----------
pd.set_option("display.width", 200)
print(table[table.truth == "at_n"].drop(columns="truth").to_string(index=False))