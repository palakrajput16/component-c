"""
CSIT332 Week 4 | Component C | Group 4 | Task 1
Four quantities on Group 5's real datasets, truth at the sample size.
Run:  python task1_real_data.py
Needs data/results_<id>.csv and data/truth_<id>.csv for each dataset.
"""
import itertools, os
import numpy as np
import pandas as pd
from scipy import stats

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("../Results", exist_ok=True)

# prevalence of the pool, from Group 5's WEEK3_RESULTS.md
DATASETS = {"adult": 0.2393, "bank_marketing": 0.1170, "covertype": 0.4876,
            "credit_default": 0.2212, "diabetes130": 0.1116, "kick": 0.1230,
            "magic_gamma": 0.3517}
PROTOCOLS = ["split80", "cv5", "repcv5x10"]


def one_replicate(rows, true, pairs):
    """Same rules as Week 3: replicate AUC = mean of all rows, ties excluded."""
    est = rows.mean().values.round(10)
    out = dict(tie=False, winner_correct=np.nan, optimism=np.nan,
               tau=np.nan, power=np.nan)
    top2 = np.sort(est)[-2:]
    if top2[0] == top2[1]:
        out["tie"] = True
    else:
        w = est.argmax()
        out["winner_correct"] = float(w == true.argmax())
        out["optimism"] = est[w] - true[w]
        out["tau"] = stats.kendalltau(est, true).statistic
    if len(rows) > 1:                                   # split80 has one row: no test
        hit = []
        for i, j in pairs:
            d = rows.iloc[:, i].values - rows.iloc[:, j].values
            if d.std(ddof=1) == 0:
                continue
            sig = stats.ttest_1samp(d, 0).pvalue < 0.05
            ok = np.sign(d.mean()) == np.sign(true[i] - true[j])
            hit.append(sig and ok)
        out["power"] = np.mean(hit)
    return out


tables = []
for ds, prev in DATASETS.items():
    res = pd.read_csv(f"../data/results_{ds}.csv")
    truth = pd.read_csv(f"../data/truth_{ds}.csv")
    truth = truth[truth.n_sub.astype(str) != "asymptotic"]
    clfs = sorted(res.classifier_id.unique())
    pairs = list(itertools.combinations(range(len(clfs)), 2))
    true_at_n = {str(n): g.set_index("classifier_id").true_auc[clfs].values
                 for n, g in truth.groupby(truth.n_sub.astype(str))}

    # drop a replicate if any of its AUCs is invalid (Group 4 rule)
    res["bad"] = ~res.auc.between(0, 1)
    bad = res.groupby(["protocol_id", "n_sub", "replicate_id"]).bad.any()
    res = res.join(bad.rename("rep_bad"), on=["protocol_id", "n_sub", "replicate_id"])
    dropped = res[res.rep_bad].groupby(["protocol_id", "n_sub"]).replicate_id.nunique()
    res = res[~res.rep_bad]

    recs = []
    for (proto, n, rep), g in res.groupby(["protocol_id", "n_sub", "replicate_id"]):
        rows = g.pivot_table(index=["repeat_id", "fold_id"], columns="classifier_id",
                             values="auc")[clfs]
        recs.append(dict(protocol=proto, n=n, replicate=rep,
                         **one_replicate(rows, true_at_n[str(n)], pairs)))
    reps = pd.DataFrame(recs)
    t = reps.groupby(["protocol", "n"]).agg(
        replicates=("replicate", "size"), ties_excluded=("tie", "sum"),
        winner_correct=("winner_correct", "mean"), tau=("tau", "mean"),
        optimism=("optimism", "mean"), power=("power", "mean")).reset_index()
    t["invalid_dropped"] = [int(dropped.get((p, n), 0)) for p, n in zip(t.protocol, t.n)]
    t.insert(0, "prevalence", prev)
    t.insert(0, "dataset", ds)
    tables.append(t)
    print("done", ds)

per = pd.concat(tables, ignore_index=True)
per["protocol"] = pd.Categorical(per.protocol, PROTOCOLS, ordered=True)
per = per.sort_values(["dataset", "protocol", "n"]).round(4)
per.to_csv("../Results/task1_per_dataset.csv", index=False)

# ---- summary across datasets, cv5 only: mean and range at each n ----
cv = per[per.protocol == "cv5"]
rows = []
for n, g in cv.groupby("n"):
    for q in ["winner_correct", "tau", "optimism", "power"]:
        rows.append(dict(n=n, quantity=q, mean=g[q].mean(), min=g[q].min(),
                         max=g[q].max(), min_dataset=g.loc[g[q].idxmin(), "dataset"],
                         max_dataset=g.loc[g[q].idxmax(), "dataset"],
                         n_datasets=g[q].notna().sum()))
summ = pd.DataFrame(rows).round(4)
summ.to_csv("../Results/task1_summary_cv5.csv", index=False)

# ---- does prevalence explain it? Spearman across the 7 datasets, cv5 ----
rows = []
for n, g in cv.groupby("n"):
    for q in ["winner_correct", "tau", "optimism", "power"]:
        rho, p = stats.spearmanr(g.prevalence, g[q])
        rows.append(dict(n=n, quantity=q, spearman_rho=rho, p_value=p))
prev_check = pd.DataFrame(rows).round(4)
prev_check.to_csv("../Results/task1_prevalence_check.csv", index=False)

pd.set_option("display.width", 200)
print(summ.to_string(index=False))
print(prev_check.to_string(index=False))
for q in ["winner_correct", "tau", "optimism", "power"]:
    print(q)
    print(cv.pivot(index="dataset", columns="n", values=q))
