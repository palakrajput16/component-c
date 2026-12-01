"""
CSIT332 Week 3 | Component C | Group 4 | Task 2 - does trying more models help?

Using cv5 only, for k = 2, 3, 4, 5, 6 take every subset of k classifiers
from the six (15, 20, 15, 6 and 1 subsets). Inside each subset, at each
sample size, the simulated researcher compares only those k classifiers:

    declared winner = the subset member with the highest mean cv5 AUC
    winner-correct  = 1 if it is also the subset member with the highest truth
    optimism        = winner's mean cv5 AUC - the WINNER's own truth

Each subset gets a rate over its replicates; the rates are then averaged
across the subsets of the same size k. Winner-correct is reported beside
1/k, the rate of picking at random. No new runs: the subsets come out of
the existing cv5 results.

Truth: truth at the sample size (Version A) is the main result; asymptotic
truth (Version B) is reported too, as the Task 0 correction requires both.

Rules (the same as Week 2's stats_core.py):
  - Invalid folds: a replicate is dropped, for every subset, if any of the
    six classifiers is missing a fold 1-5, has a blank / non-numeric /
    out-of-range AUC, a fold_id outside 1-5, or two different AUCs for the
    same fold. Exact duplicate rows are collapsed. Dropping for all subsets
    keeps every k on exactly the same replicates.
  - Exact ties for first place inside a subset (to 12 decimals): that
    replicate has no declared winner in that subset, so it is excluded from
    that subset's winner-correct and optimism, and counted.
  - A tie in the truth inside a subset: winner-correct is not judged for
    that subset (optimism still is). Does not happen in the v2 truth.

Run (from any folder):
    python task2_candidate_count.py

Reads  Week_3/data/reference_results_v2.csv, reference_truth_v2.csv
Writes Week_3/Results/task2_candidate_count_table.csv   (k x n, both truths)
       Week_3/Results/task2_per_subset.csv             (every subset x n)
       Week_3/Results/task2_candidate_count_plot.png
       Week_3/Results/task2_dropped_replicates.csv
"""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

WEEK3 = Path(__file__).resolve().parent.parent
DATA = WEEK3 / "data"
OUT = WEEK3 / "Results"

PROTOCOL = "cv5"
EXPECTED_FOLDS = [1, 2, 3, 4, 5]
TIE_DECIMALS = 12
KS = [2, 3, 4, 5, 6]


# ---------------------------------------------------------------------
# Loading and the invalid-fold rule
# ---------------------------------------------------------------------

def load_truth(path):
    """{'50': {clf: auc}, ..., 'asymptotic': {clf: auc}}"""
    t = pd.read_csv(path, dtype={"n_sub": str})
    t["n_sub"] = t["n_sub"].str.strip()
    return {n: g.set_index("classifier_id")["true_auc"].astype(float).to_dict()
            for n, g in t.groupby("n_sub")}


def replicate_means(results, classifiers):
    """
    Apply the invalid-fold rule to every cv5 replicate.
    Returns (means, dropped):
      means   - DataFrame indexed by (n_sub, replicate_id), one column per
                classifier, holding the mean of its five folds
      dropped - DataFrame of (n_sub, replicate_id, reason)
    """
    cv = results[results["protocol_id"] == PROTOCOL].copy()
    cv["auc"] = pd.to_numeric(cv["auc"], errors="coerce")
    cv["fold_id"] = pd.to_numeric(cv["fold_id"], errors="coerce")
    cv = cv[cv["classifier_id"].isin(classifiers)]

    rows, dropped = [], []
    for (n, rep), g in cv.groupby(["n_sub", "replicate_id"]):
        reason = invalid_reason(g, classifiers)
        if reason:
            dropped.append({"n_sub": n, "replicate_id": rep, "reason": reason})
            continue
        g = g.drop_duplicates(subset=["classifier_id", "fold_id"])
        m = g.groupby("classifier_id")["auc"].mean()
        rows.append({"n_sub": n, "replicate_id": rep, **m[classifiers].to_dict()})

    means = pd.DataFrame(rows).set_index(["n_sub", "replicate_id"])[classifiers]
    return means, pd.DataFrame(dropped, columns=["n_sub", "replicate_id", "reason"])


def invalid_reason(g, classifiers):
    """Why this replicate is invalid, or None if it is fine."""
    for c in classifiers:
        rows = g[g["classifier_id"] == c]
        if rows.empty:
            return f"{c}: no rows"
        if (~rows["fold_id"].isin(EXPECTED_FOLDS)).any():
            return f"{c}: unexpected fold_id"
        if (rows["auc"].isna() | (rows["auc"] < 0) | (rows["auc"] > 1)).any():
            return f"{c}: invalid auc"
        if (rows.groupby("fold_id")["auc"].nunique() > 1).any():
            return f"{c}: conflicting duplicate fold"
        if set(EXPECTED_FOLDS) - set(rows["fold_id"]):
            return f"{c}: missing fold"
    return None


# ---------------------------------------------------------------------
# One subset at one sample size
# ---------------------------------------------------------------------

def score_subset(means_n, subset, truth):
    """
    means_n: replicate x classifier mean AUCs at one sample size.
    Returns winner-correct rate, mean optimism and the counts behind them.
    """
    sub = means_n[list(subset)]
    rounded = sub.round(TIE_DECIMALS)
    top = rounded.max(axis=1)
    n_top = rounded.eq(top, axis=0).sum(axis=1)
    untied = sub[n_top == 1]

    winners = untied.idxmax(axis=1)
    observed = untied.max(axis=1)
    optimism = observed - winners.map(truth)

    t = {c: truth[c] for c in subset}
    best_value = max(t.values())
    true_best = [c for c in subset if t[c] == best_value]
    if len(true_best) == 1:
        correct = (winners == true_best[0]).astype(float)
        wc = correct.mean() if len(correct) else np.nan
    else:
        wc = np.nan  # truth tie inside the subset: nothing to judge against

    return {
        "winner_correct": wc,
        "optimism": optimism.mean() if len(optimism) else np.nan,
        "true_best_in_subset": " ".join(true_best),
        "replicates_used": len(untied),
        "ties_excluded": int((n_top > 1).sum()),
    }


# ---------------------------------------------------------------------
# Everything
# ---------------------------------------------------------------------

def run(results, truth, classifiers=None):
    """Returns (per_subset, table, dropped)."""
    if classifiers is None:
        classifiers = sorted(results["classifier_id"].unique())
    means, dropped = replicate_means(results, classifiers)
    versions = {"A_truth_at_n": None, "B_asymptotic": truth["asymptotic"]}

    rows = []
    for n in sorted(means.index.get_level_values("n_sub").unique()):
        means_n = means.xs(n, level="n_sub")
        for k in KS:
            for subset in itertools.combinations(classifiers, k):
                for version, fixed in versions.items():
                    tr = fixed if fixed is not None else truth[str(n)]
                    s = score_subset(means_n, subset, tr)
                    rows.append({"truth": version, "n_sub": int(n), "k": k,
                                 "subset": " ".join(subset), **s})
    per_subset = pd.DataFrame(rows)

    table = (per_subset.groupby(["truth", "n_sub", "k"])
             .agg(subsets=("subset", "size"),
                  winner_correct=("winner_correct", "mean"),
                  winner_correct_min=("winner_correct", "min"),
                  winner_correct_max=("winner_correct", "max"),
                  mean_optimism=("optimism", "mean"),
                  ties_excluded=("ties_excluded", "sum"),
                  replicate_subset_scores=("replicates_used", "sum"))
             .reset_index())
    table.insert(table.columns.get_loc("winner_correct") + 1, "chance_1_over_k", 1 / table["k"])
    table.insert(table.columns.get_loc("chance_1_over_k") + 1, "times_chance",
                 table["winner_correct"] * table["k"])
    reps = means.groupby(level="n_sub").size()
    table["replicates_valid"] = table["n_sub"].map(reps)
    table["replicates_dropped_invalid"] = table["n_sub"].map(
        dropped.groupby("n_sub").size()).fillna(0).astype(int)
    return per_subset, table, dropped


def plot(table, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    a = table[table["truth"] == "A_truth_at_n"]
    sizes = sorted(a["n_sub"].unique())
    colours = plt.cm.viridis(np.linspace(0, 0.9, len(sizes)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8))

    for n, col in zip(sizes, colours):
        d = a[a["n_sub"] == n]
        ax1.plot(d["k"], d["winner_correct"], "o-", color=col, label=f"n = {n}")
        ax2.plot(d["k"], d["mean_optimism"], "o-", color=col, label=f"n = {n}")
    ax1.plot(KS, [1 / k for k in KS], "k--", label="chance, 1/k")

    ax1.set(title="Winner-correct rate vs number of candidates",
            xlabel="k, classifiers compared", ylabel="winner-correct (mean over subsets)",
            xticks=KS, ylim=(0, 1))
    ax2.set(title="Optimism of the declared winner",
            xlabel="k, classifiers compared", ylabel="mean optimism (AUC points)",
            xticks=KS)
    ax2.axhline(0, color="grey", lw=0.8)
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=9, frameon=False)
    fig.suptitle("Task 2, cv5, truth at the sample size (synthetic pilot)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    results = pd.read_csv(DATA / "reference_results_v2.csv")
    truth = load_truth(DATA / "reference_truth_v2.csv")
    OUT.mkdir(exist_ok=True)

    per_subset, table, dropped = run(results, truth)

    per_subset.to_csv(OUT / "task2_per_subset.csv", index=False, float_format="%.6f")
    table.to_csv(OUT / "task2_candidate_count_table.csv", index=False, float_format="%.6f")
    dropped.to_csv(OUT / "task2_dropped_replicates.csv", index=False)
    plot(table, OUT / "task2_candidate_count_plot.png")

    pd.set_option("display.width", 200)
    show = ["n_sub", "k", "subsets", "winner_correct", "chance_1_over_k",
            "times_chance", "mean_optimism", "ties_excluded", "replicates_dropped_invalid"]
    for version in ["A_truth_at_n", "B_asymptotic"]:
        print(f"=== {version} ===")
        print(table[table["truth"] == version][show].round(4).to_string(index=False))
        print()
    print("Saved table, per-subset file, plot and dropped-replicate list to", OUT)


if __name__ == "__main__":
    main()
