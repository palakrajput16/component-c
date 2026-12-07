"""
Component C, Week 1 - statistics code (updated after feedback)

This works out the four numbers for every (dataset_id, protocol_id, n_sub):
  1. Winner-correct rate
  2. Mean Kendall's tau
  3. Mean optimism
  4. Power for c1 vs c2 (we also report sign-error and no-detection rates)

Changes we made after the feedback:
  - We now check for ties in the truth file. Before, we just used idxmax(),
    which quietly picks the first classifier if two have the same true AUC.
  - The classifiers are no longer hardcoded. We read the list from truth.csv,
    and the number of folds from the protocol (cv5 means folds 1 to 5).
    The old "len(mean_auc) < 3" check is gone, because c1, c2, c4 would have
    passed it even with c3 missing. Now we compare the actual names.
  - Before computing anything, each replicate is checked for missing,
    duplicate or unexpected rows. If something is wrong the replicate is
    dropped and the reason goes into the log file.
  - For the power pair, we look up which classifier is better in truth.csv
    instead of assuming it is c1.

The rules are explained in docs/Edge_Cases.pdf.

How to run (works from any folder):
    python compute_statistics.py
    python compute_statistics.py --truth ../data/edge_case_truth.csv --results ../data/edge_case_results.csv

It also saves two files next to the results file:
    <name>_summary.csv        - the final numbers
    <name>_replicate_log.csv  - one line per replicate, with drop reasons
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, ttest_rel


# -----------------------------------------
# Settings
# -----------------------------------------

# Find the data folder from where this file is, so the script runs from anywhere
HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"

DEFAULT_TRUTH = DATA_DIR / "truth.csv"
DEFAULT_RESULTS = DATA_DIR / "results_extended.csv"

RESULTS_COLUMNS = ["dataset_id", "protocol_id", "n_sub", "replicate_id",
                   "classifier_id", "fold_id", "auc"]
TRUTH_COLUMNS = ["dataset_id", "classifier_id", "true_auc"]

# How many folds each protocol should have. If a protocol isn't in here
# we can't check it, so we drop it.
FOLDS_PER_PROTOCOL = {"cv5": 5}

# The pair we use for power
PAIR = ("c1", "c2")

ALPHA = 0.05

# We treat two numbers as equal if they are this close. This is only to
# deal with floating point errors (e.g. 0.82 vs 0.8200000000000001).
# Our AUCs have 4 decimal places so real differences are much bigger.
TIE_TOL = 1e-9


class DataError(Exception):
    """Raised when a whole file is wrong and we can't carry on."""


# -----------------------------------------
# Loading the files
# -----------------------------------------

def load_truth(path):
    """
    Read truth.csv and return {dataset_id: {classifier_id: true_auc}}.

    Everything gets compared against the truth file, so if there is
    something wrong with it we stop with an error instead of guessing.
    """
    truth = pd.read_csv(path, dtype={"dataset_id": str, "classifier_id": str})

    missing_cols = [c for c in TRUTH_COLUMNS if c not in truth.columns]
    if missing_cols:
        raise DataError(f"{path}: missing column(s) {missing_cols}")

    truth["true_auc"] = pd.to_numeric(truth["true_auc"], errors="coerce")

    # true_auc has to be a number between 0 and 1
    bad = truth[truth["true_auc"].isna()
                | (truth["true_auc"] < 0) | (truth["true_auc"] > 1)]
    if len(bad) > 0:
        raise DataError(f"{path}: true_auc is missing or not between 0 and 1 "
                        f"in rows {list(bad.index + 2)}")

    # the same classifier can't be listed twice for one dataset
    dup = truth[truth.duplicated(["dataset_id", "classifier_id"], keep=False)]
    if len(dup) > 0:
        raise DataError(f"{path}: classifier listed more than once: "
                        f"{dup[['dataset_id', 'classifier_id']].values.tolist()}")

    out = {}
    for ds, sub in truth.groupby("dataset_id"):
        out[ds] = dict(zip(sub["classifier_id"], sub["true_auc"]))
    return out


def load_results(path):
    results = pd.read_csv(path, dtype={"dataset_id": str, "protocol_id": str,
                                       "classifier_id": str})

    missing_cols = [c for c in RESULTS_COLUMNS if c not in results.columns]
    if missing_cols:
        raise DataError(f"{path}: missing column(s) {missing_cols}")

    # If the AUC is blank or not a number it becomes NaN.
    # We read NaN as "the AUC couldn't be computed for this fold".
    results["auc"] = pd.to_numeric(results["auc"], errors="coerce")
    return results


# -----------------------------------------
# Truth helpers
# -----------------------------------------

def find_true_best(true_auc):
    """
    Returns a list of the classifiers with the highest true AUC.
    If the list has one name, that is the real best.
    If it has more than one, there is a tie in the truth file.
    """
    top = max(true_auc.values())
    best = [c for c, v in true_auc.items() if abs(v - top) <= TIE_TOL]
    return sorted(best)


def check_pair(true_auc, pair):
    """
    Works out which classifier in the pair is really better.
    Returns (better, worse, None) if the pair is fine,
    or (None, None, reason) if we can't use it.
    """
    a, b = pair

    not_found = [c for c in pair if c not in true_auc]
    if not_found:
        return None, None, f"pair classifier(s) {not_found} not in truth"

    if abs(true_auc[a] - true_auc[b]) <= TIE_TOL:
        return None, None, f"{a} and {b} have tied true AUCs"

    if true_auc[a] > true_auc[b]:
        return a, b, None
    return b, a, None


# -----------------------------------------
# Checking the structure of one replicate
# -----------------------------------------

def structure_problems(rep, expected_classifiers, n_folds):
    """
    Checks that a replicate has the rows it should have:
      - every classifier from the truth file, and no others
      - exactly one row for each fold 1..n_folds
      - the same folds for every classifier

    Returns a list of problems. An empty list means it's fine.
    """
    problems = []
    expected_folds = set(range(1, n_folds + 1))
    present = set(rep["classifier_id"])

    # Compare the names, not just how many there are
    missing_clf = sorted(set(expected_classifiers) - present)
    extra_clf = sorted(present - set(expected_classifiers))
    if missing_clf:
        problems.append(f"missing classifier(s) {missing_clf}")
    if extra_clf:
        problems.append(f"unexpected classifier(s) {extra_clf}")

    # fold_id has to be a whole number from 1 to n_folds
    fold_num = pd.to_numeric(rep["fold_id"], errors="coerce")
    is_whole = fold_num.notna() & (fold_num == fold_num.round())
    good_fold = is_whole & fold_num.isin(expected_folds)
    if (~good_fold).any():
        bad = rep.loc[~good_fold, ["classifier_id", "fold_id"]]
        problems.append("unexpected fold_id(s) "
                        + ", ".join(f"{c} fold {f}" for c, f in bad.values))

    clean = rep[good_fold].copy()
    clean["fold_id"] = fold_num[good_fold].astype(int)

    # The same classifier + fold should only appear once
    dup = clean[clean.duplicated(["classifier_id", "fold_id"], keep="first")]
    if len(dup) > 0:
        problems.append("duplicate row(s) "
                        + ", ".join(f"{c} fold {f}" for c, f in
                                    dup[["classifier_id", "fold_id"]].values))

    # Every classifier should have every fold
    fold_sets = {}
    for clf in sorted(present & set(expected_classifiers)):
        folds = set(clean.loc[clean["classifier_id"] == clf, "fold_id"])
        fold_sets[clf] = folds
        missing_folds = sorted(expected_folds - folds)
        if missing_folds:
            problems.append(f"missing fold row(s) {clf} {missing_folds}")

    # ...and they should all have the same folds as each other
    different_sets = {frozenset(s) for s in fold_sets.values()}
    if len(different_sets) > 1:
        problems.append("classifiers do not have the same set of folds")

    return problems


# -----------------------------------------
# One replicate
# -----------------------------------------

def analyse_replicate(rep, true_auc, true_best, n_folds, pair_info):
    """
    Checks one replicate and works out its numbers.
    Returns a dictionary that becomes one row of the replicate log.
    """
    classifiers = sorted(true_auc)
    row = {"status": "used", "reason": ""}

    problems = structure_problems(rep, classifiers, n_folds)
    if problems:
        row["status"] = "dropped"
        row["reason"] = "; ".join(problems)
        return row

    # Make a table: one row per fold, one column per classifier.
    # The structure check passed, so every cell has exactly one value,
    # but the value itself might still be missing or impossible.
    rep = rep.copy()
    rep["fold_id"] = pd.to_numeric(rep["fold_id"]).astype(int)
    table = rep.pivot(index="fold_id", columns="classifier_id", values="auc")
    table = table[classifiers]

    usable = table.notna() & (table >= 0) & (table <= 1)

    # We only keep folds where EVERY classifier has a usable AUC.
    # That way all classifiers are averaged over the same folds.
    common = table[usable.all(axis=1)]

    left_out = sorted(set(table.index) - set(common.index))
    if left_out:
        row["reason"] = f"folds {left_out} excluded (missing/unusable AUC)"
    row["folds_used"] = len(common)

    if len(common) == 0:
        row["status"] = "dropped"
        row["reason"] = "no fold has a usable AUC for every classifier"
        return row

    mean_auc = common.mean()
    for c in classifiers:
        row[f"mean_{c}"] = mean_auc[c]

    # ---- 1. Winner-correct ----
    top = mean_auc.max()
    tied = sorted(c for c in classifiers if abs(mean_auc[c] - top) <= TIE_TOL)

    # if there's a tie we still need one winner for optimism,
    # so we take the first one alphabetically
    winner = tied[0]
    row["winner"] = winner
    row["observed_tie"] = " ".join(tied) if len(tied) > 1 else ""

    if len(true_best) > 1:
        row["winner_correct"] = np.nan   # truth tie, so there's no right answer
    elif len(tied) > 1:
        row["winner_correct"] = 0        # we never count a tie as correct
    else:
        row["winner_correct"] = 1 if winner == true_best[0] else 0

    # ---- 2. Kendall's tau ----
    # scipy uses tau-b, which copes with ties in either list
    observed = [mean_auc[c] for c in classifiers]
    real = [true_auc[c] for c in classifiers]
    row["kendall_tau"] = kendalltau(observed, real).statistic   # NaN if all tie

    # ---- 3. Optimism ----
    # winner's observed AUC minus the WINNER's own true AUC
    # (not the true AUC of the best classifier)
    row["optimism"] = mean_auc[winner] - true_auc[winner]

    # ---- 4. Power ----
    better, worse, pair_problem = pair_info

    if pair_problem:
        row["power_result"] = "not_defined"
        return row

    diffs = (common[better] - common[worse]).to_numpy()

    if len(diffs) < 2:
        # a paired t-test needs at least 2 pairs
        row["power_result"] = "not_tested"
        row["power_note"] = f"only {len(diffs)} fold pair(s)"

    elif np.std(diffs) <= TIE_TOL:
        # if every difference is the same, the t-test divides by ~0
        # and gives a silly answer (t around 10^15), so we don't run it
        row["power_result"] = "not_tested"
        row["power_note"] = "fold differences have zero variance"

    else:
        p = ttest_rel(common[better], common[worse]).pvalue
        row["p_value"] = p
        row["mean_diff_better_minus_worse"] = diffs.mean()

        if p < ALPHA and diffs.mean() > 0:
            row["power_result"] = "correct"
        elif p < ALPHA and diffs.mean() < 0:
            row["power_result"] = "sign_error"
        else:
            row["power_result"] = "none"

    return row


# -----------------------------------------
# One group (dataset, protocol, n_sub)
# -----------------------------------------

def analyse_group(df_group, dataset_id, protocol_id, true_by_dataset, pair=PAIR):
    """Returns (summary, log) for one group."""
    log = []
    summary = {"dataset_id": dataset_id,
               "protocol_id": protocol_id,
               "n_sub": df_group["n_sub"].iloc[0]}

    # Problems that affect the whole group
    group_problem = None
    if dataset_id not in true_by_dataset:
        group_problem = f"dataset {dataset_id} not in truth file"
    elif protocol_id not in FOLDS_PER_PROTOCOL:
        group_problem = f"unknown protocol {protocol_id}"

    true_auc = true_by_dataset.get(dataset_id, {})
    if true_auc:
        true_best = find_true_best(true_auc)
        pair_info = check_pair(true_auc, pair)
    else:
        true_best = []
        pair_info = (None, None, "no truth")

    for rep_id, rep in df_group.groupby("replicate_id", sort=True):
        if group_problem:
            row = {"status": "dropped", "reason": group_problem}
        else:
            row = analyse_replicate(rep, true_auc, true_best,
                                    FOLDS_PER_PROTOCOL[protocol_id], pair_info)

        log_row = dict(summary)
        log_row["replicate_id"] = rep_id
        log_row.update(row)
        log.append(log_row)

    used = [r for r in log if r["status"] == "used"]
    dropped = [r for r in log if r["status"] == "dropped"]

    # Average of one column over the used replicates, skipping NaN
    def average(key):
        values = [r[key] for r in used if not pd.isna(r.get(key, np.nan))]
        if not values:
            return np.nan
        return float(np.mean(values))

    # Power is only out of the replicates where the t-test actually ran
    tested = [r for r in used
              if r.get("power_result") in ("correct", "sign_error", "none")]
    not_tested = [r for r in used if r.get("power_result") == "not_tested"]

    def share(result):
        if not tested:
            return np.nan
        count = sum(1 for r in tested if r["power_result"] == result)
        return count / len(tested)

    better, worse, pair_problem = pair_info
    if pair_problem:
        pair_label = " vs ".join(pair)
    else:
        pair_label = f"{better} > {worse}"

    summary.update({
        "true_best": " ".join(true_best),
        "truth_tie": len(true_best) > 1,
        "replicates_total": len(log),
        "replicates_used": len(used),
        "replicates_dropped": len(dropped),
        "dropped_replicate_ids": " ".join(str(r["replicate_id"]) for r in dropped),
        "observed_winner_ties": sum(1 for r in used if r.get("observed_tie")),
        "winner_correct_rate": average("winner_correct"),
        "mean_kendall_tau": average("kendall_tau"),
        "mean_optimism": average("optimism"),
        "power_pair": pair_label,
        "power_pair_problem": pair_problem or "",
        "power_replicates_tested": len(tested),
        "power_replicates_not_tested": len(not_tested),
        "power": share("correct"),
        "sign_error_rate": share("sign_error"),
        "no_detection_rate": share("none"),
    })
    return summary, log


def run(truth_path, results_path, pair=PAIR):
    true_by_dataset = load_truth(truth_path)
    results = load_results(results_path)

    summaries = []
    logs = []
    for (ds, prot, n), grp in results.groupby(
            ["dataset_id", "protocol_id", "n_sub"], sort=True):
        s, log = analyse_group(grp, ds, prot, true_by_dataset, pair)
        summaries.append(s)
        logs.extend(log)

    return pd.DataFrame(summaries), pd.DataFrame(logs)


# -----------------------------------------
# Printing and main
# -----------------------------------------

def print_summary(summary):
    show = ["true_best", "truth_tie", "replicates_used", "replicates_dropped",
            "dropped_replicate_ids", "observed_winner_ties",
            "winner_correct_rate", "mean_kendall_tau", "mean_optimism",
            "power_pair", "power_pair_problem", "power_replicates_tested",
            "power_replicates_not_tested", "power", "sign_error_rate",
            "no_detection_rate"]

    for _, s in summary.iterrows():
        print(f"--- dataset = {s['dataset_id']}, protocol = {s['protocol_id']}, "
              f"n_sub = {s['n_sub']} ---")
        for key in show:
            value = s[key]
            if isinstance(value, float) and np.isnan(value):
                value = "not defined"
            elif isinstance(value, float):
                value = round(value, 6)
            print(f"  {key}: {value}")
        print()


def main():
    parser = argparse.ArgumentParser(description="Component C Week 1 statistics")
    parser.add_argument("--truth", default=DEFAULT_TRUTH, type=Path)
    parser.add_argument("--results", default=DEFAULT_RESULTS, type=Path)
    args = parser.parse_args()

    summary, log = run(args.truth, args.results)
    print_summary(summary)

    stem = args.results.with_suffix("")
    summary.to_csv(f"{stem}_summary.csv", index=False)
    log.to_csv(f"{stem}_replicate_log.csv", index=False)
    print(f"Saved {stem.name}_summary.csv and {stem.name}_replicate_log.csv "
          f"in {args.results.parent}")

    for _, r in log[log["status"] == "dropped"].iterrows():
        print(f"  DROPPED {r['dataset_id']} n_sub={r['n_sub']} "
              f"replicate {r['replicate_id']}: {r['reason']}")


if __name__ == "__main__":
    main()
