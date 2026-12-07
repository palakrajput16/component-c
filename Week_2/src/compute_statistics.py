"""
Component C - Week 2 statistics code (Tasks 1 and 3)

task2_compare_truth.py also imports the functions from this file, so all
three tasks use the same tie rule and the same invalid-fold rule.

Reads reference_truth.csv and reference_results.csv from ../data and works
out, for each sample size (n_sub = 50, 100, 200 and 500):

1. winner_correct_rate - how often the classifier with the highest mean
   AUC is the best classifier according to the truth
2. mean_kendall_tau - how close the observed ranking of classifiers is to
   the true ranking
3. mean_optimism - how much the winning classifier's cross-validated score
   is higher than its own true value
4. power and sign_error_rate - how often a paired t-test between two
   classifiers picks the truly better one (power) or the wrong one (sign
   error)

The truth file has an n_sub column. For each classifier there is a true AUC
at each sample size, and one row where n_sub is the word "asymptotic".
All four numbers above change depending on which truth we use, so we work
every one of them out both ways:
    Version A - truth at that sample size
    Version B - asymptotic truth (this is what Week 1 used)

Changes after the Week 2 feedback
---------------------------------
1. Ties: if two or more classifiers have exactly the same top mean AUC,
   there is no winner for that replicate. We now leave it out of
   winner-correct and optimism and count how many we left out. Before, we
   counted a tie as incorrect, which pulled the winner-correct rate down.
   Tau and power don't need a winner, so they still use the replicate.

2. Invalid folds: if any classifier in a replicate has a bad fold, we now
   drop the whole replicate (for every classifier) and count it. Before,
   we averaged over the folds that were left, which meant comparing a
   classifier with 3 folds against one with 5. A fold is bad if it is
   missing, the fold number isn't 1-5, the auc is blank or not between
   0 and 1, or the same fold shows up twice with different auc values.
   (If the same row is just repeated with the same value, we keep one.)
   None of the reference replicates have a bad fold, but real data will.

3. Both truths: Version A and Version B for all four quantities, not just
   winner-correct and optimism.

How to run (from any folder):

    python compute_statistics.py            runs Task 1 and Task 3
    python compute_statistics.py task1      Task 1 only
    python compute_statistics.py task3      Task 3 only

Everything is read from and saved to the data folder next to this one.
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
from scipy.stats import kendalltau, ttest_rel

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
TRUTH_PATH = DATA_DIR / "reference_truth.csv"
RESULTS_PATH = DATA_DIR / "reference_results.csv"
EXPECTED_FOLDS = [1, 2, 3, 4, 5]
VERSIONS = {"A": "truth at n", "B": "asymptotic truth"}


# ---------------------------------------------------------------------
# Loading the truth file
# ---------------------------------------------------------------------

def load_truth(path=TRUTH_PATH):
    """
    Load truth values by sample size and classifier.
    Returns true_auc, a dictionary keyed by (n_sub as text, classifier),
    for example true_auc[("50", "gb")] or true_auc[("asymptotic", "gb")],
    plus the asymptotic values on their own and the list of classifiers.
    """
    # n_sub holds numbers AND the word "asymptotic", so read it as text
    truth = pd.read_csv(path, dtype={"n_sub": str})

    true_auc = {}
    for _, row in truth.iterrows():
        classifier = row["classifier_id"]
        n_sub = str(row["n_sub"]).strip()
        true_auc[(n_sub, classifier)] = float(row["true_auc"])

    classifiers = sorted(truth["classifier_id"].unique())

    asymptotic_auc = {}
    for c in classifiers:
        asymptotic_auc[c] = true_auc[("asymptotic", c)]

    return true_auc, asymptotic_auc, classifiers


def truth_for(true_auc, classifiers, which):
    """
    One kind of truth as a simple {classifier: true_auc} dictionary.
    `which` is a sample size like 50, or the word "asymptotic".
    """
    if str(which) == "asymptotic":
        key = "asymptotic"
    else:
        key = str(int(which))
    return {c: true_auc[(key, c)] for c in classifiers}


def truth_version(true_auc, classifiers, version, n_sub):
    """Version A gives the truth at n_sub, Version B gives the asymptotic truth."""
    if version == "A":
        return truth_for(true_auc, classifiers, n_sub)
    return truth_for(true_auc, classifiers, "asymptotic")


def find_true_best(truth_dict):
    """Return the true best classifier and whether there is a tie for it."""
    best_value = max(truth_dict.values())
    best_classifiers = sorted([c for c in truth_dict if truth_dict[c] == best_value])
    return best_classifiers[0], len(best_classifiers) > 1


def pick_power_pair(truth_dict):
    """The two classifiers with the highest true AUC."""
    ranked = sorted(truth_dict, key=lambda c: truth_dict[c], reverse=True)
    return (ranked[0], ranked[1])


# ---------------------------------------------------------------------
# Checking a replicate for bad folds
# ---------------------------------------------------------------------

def invalid_reason(rep_data, classifiers):
    """
    Goes through every classifier in one replicate. Returns a short note
    saying what is wrong, or None if every classifier has folds 1-5 with
    a usable auc.
    """
    for c in classifiers:
        c_rows = rep_data[rep_data["classifier_id"] == c]

        if len(c_rows) == 0:
            return c + ": no rows"

        auc_for_fold = {}
        for _, row in c_rows.iterrows():
            fold = pd.to_numeric(row["fold_id"], errors="coerce")
            auc = pd.to_numeric(row["auc"], errors="coerce")

            if fold not in EXPECTED_FOLDS:
                return c + ": unexpected fold_id"

            if pd.isna(auc) or auc < 0 or auc > 1:
                return c + ": invalid auc"

            if fold in auc_for_fold and auc_for_fold[fold] != auc:
                return c + ": conflicting duplicate fold"
            auc_for_fold[fold] = auc

        for fold in EXPECTED_FOLDS:
            if fold not in auc_for_fold:
                return c + ": missing fold"

    return None


def fold_table(rep_data, classifiers):
    """
    Turns one replicate into a small table: one row per fold (1-5) and
    one column per classifier.
    Returns (table, reason). If the replicate has a bad fold, table is
    None and reason says why.
    """
    reason = invalid_reason(rep_data, classifiers)
    if reason is not None:
        return None, reason

    rows = rep_data[rep_data["classifier_id"].isin(classifiers)].copy()
    rows["fold_id"] = pd.to_numeric(rows["fold_id"])
    rows["auc"] = pd.to_numeric(rows["auc"])

    # any duplicates left at this point have the same value, keep one
    rows = rows.drop_duplicates(subset=["classifier_id", "fold_id"])

    table = rows.pivot(index="fold_id", columns="classifier_id", values="auc")
    table = table.loc[EXPECTED_FOLDS, classifiers]
    return table, None


def get_mean_auc(rep_data, classifiers):
    """
    Mean AUC for each classifier in one replicate, like {"gb": 0.81}.
    Returns an empty dictionary if the replicate has a bad fold.
    """
    table, reason = fold_table(rep_data, classifiers)
    if table is None:
        return {}
    return table.mean().to_dict()


def declared_winner(mean_auc):
    """
    Returns (winner, top_classifiers). winner is None if there is a tie.
    We round to 12 decimal places only so tiny floating point noise
    doesn't hide a real tie. It is not display rounding.
    """
    rounded = {c: round(v, 12) for c, v in mean_auc.items()}
    best_value = max(rounded.values())
    top_classifiers = sorted([c for c in rounded if rounded[c] == best_value])

    if len(top_classifiers) > 1:
        return None, top_classifiers
    return top_classifiers[0], top_classifiers


def paired_test(table, a, b, truth_dict):
    """
    Paired t-test on the 5 fold scores of a and b.
    Returns "correct", "sign_error", "no_detection", or "truth_tie" if
    the truth has a and b exactly equal (then neither is truly better).
    """
    if truth_dict[a] == truth_dict[b]:
        return "truth_tie"

    if truth_dict[a] > truth_dict[b]:
        truly_better = a
    else:
        truly_better = b

    # if every fold difference is the same, scipy warns and gives nan.
    # we count that as no detection, so we hide the warning
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        t_stat, p_value = ttest_rel(table[a], table[b])

    diff = (table[a] - table[b]).mean()

    if pd.isna(p_value) or p_value >= 0.05 or diff == 0:
        return "no_detection"

    if diff > 0:
        observed_better = a
    else:
        observed_better = b

    if observed_better == truly_better:
        return "correct"
    return "sign_error"


# ---------------------------------------------------------------------
# The four quantities for one sample size and one truth (Task 1)
# ---------------------------------------------------------------------

def compute_stats(df, truth_dict, classifiers, pair, detail_rows=None, dropped_rows=None):
    """
    Compute all four statistics for one sample size under one truth.
    truth_dict is a {classifier: value} dictionary (Version A or B).
    pair = the two classifiers for the power test. Which one is truly
    better is decided by truth_dict.
    detail_rows: optional list. If you pass one, a line describing every
    replicate is added to it, so you can see where the averages come from.
    dropped_rows: optional list. Gets one line per dropped replicate.
    """
    true_best, truth_tie = find_true_best(truth_dict)
    a, b = pair

    winner_correct = []
    tau_list = []
    optimism_list = []
    detections = []
    ties_excluded = 0
    truth_tie_skipped = 0
    dropped = 0
    used = 0

    for rep_id, rep_data in df.groupby("replicate_id"):

        table, reason = fold_table(rep_data, classifiers)

        # a bad fold anywhere means we skip the whole replicate
        if table is None:
            dropped += 1
            if dropped_rows is not None:
                dropped_rows.append({"replicate_id": rep_id, "reason": reason})
            continue
        used += 1

        mean_auc = table.mean().to_dict()
        winner, top_classifiers = declared_winner(mean_auc)

        row = {"replicate_id": rep_id}
        for c in classifiers:
            row["mean_auc_" + c] = round(mean_auc[c], 6)

        if winner is None:
            row["winner"] = ""
            row["tied_for_first"] = " ".join(top_classifiers)
        else:
            row["winner"] = winner
            row["tied_for_first"] = ""

        # winner-correct and optimism
        if winner is None:
            # tie for first: no winner, so leave it out and count it
            ties_excluded += 1
            row["winner_correct"] = "excluded_tie"
            row["optimism"] = ""
        else:
            if truth_tie:
                # the truth has no single best classifier, so we can't
                # say if this winner is right
                truth_tie_skipped += 1
                row["winner_correct"] = "skipped_truth_tie"
            else:
                if winner == true_best:
                    winner_correct.append(1)
                else:
                    winner_correct.append(0)
                row["winner_correct"] = winner_correct[-1]

            # optimism: winner's own cross-validated score minus its own true value
            optimism = mean_auc[winner] - truth_dict[winner]
            optimism_list.append(optimism)
            row["optimism"] = round(optimism, 6)

        # Kendall's tau: compare the observed order to the true order
        observed = [mean_auc[c] for c in classifiers]
        true = [truth_dict[c] for c in classifiers]
        tau, _ = kendalltau(observed, true)
        tau_list.append(tau)
        row["kendall_tau"] = round(tau, 6)

        # power: paired t-test between the two named classifiers
        result = paired_test(table, a, b, truth_dict)
        detections.append(result)
        row["power_result"] = result

        if detail_rows is not None:
            detail_rows.append(row)

    # a pair that is tied in the truth can't count for power either way
    judged = [d for d in detections if d != "truth_tie"]

    def average(values):
        if len(values) == 0:
            return None
        return sum(values) / len(values)

    if len(judged) > 0:
        power = judged.count("correct") / len(judged)
        sign_error_rate = judged.count("sign_error") / len(judged)
    else:
        power = None
        sign_error_rate = None

    return {
        "n_classifiers": len(classifiers),
        "true_best": true_best,
        "truth_has_a_tie": truth_tie,
        "replicates_used": used,
        "replicates_dropped_invalid": dropped,
        "ties_excluded": ties_excluded,
        "replicates_skipped_for_truth_tie": truth_tie_skipped,
        "winner_correct_rate": average(winner_correct),
        "mean_kendall_tau": average(tau_list),
        "mean_optimism": average(optimism_list),
        "power": power,
        "sign_error_rate": sign_error_rate,
    }


# ---------------------------------------------------------------------
# Power for one named pair at one sample size (Task 3)
# ---------------------------------------------------------------------

def compute_pair_power(df, truth_dict, classifiers, pair):
    """
    Power and sign-error rate for one pair at one sample size, under one
    truth. Uses the same bad-fold rule as above, so a bad fold in ANY
    classifier drops the replicate, even if it's not one of the pair.
    """
    c1, c2 = pair
    results = []
    dropped = 0

    for _, rep_data in df.groupby("replicate_id"):
        table, reason = fold_table(rep_data, classifiers)
        if table is None:
            dropped += 1
            continue
        results.append(paired_test(table, c1, c2, truth_dict))

    valid_tests = len(results)
    truth_tie = truth_dict[c1] == truth_dict[c2]

    if truth_tie:
        true_better = "tie"
    elif truth_dict[c1] > truth_dict[c2]:
        true_better = c1
    else:
        true_better = c2

    if valid_tests > 0 and not truth_tie:
        power = results.count("correct") / valid_tests
        sign_error_rate = results.count("sign_error") / valid_tests
    else:
        power = None
        sign_error_rate = None

    return {
        "pair": f"{c1} vs {c2}",
        "true_auc_gap": abs(truth_dict[c1] - truth_dict[c2]),
        "true_better": true_better,
        "power": power,
        "sign_error_rate": sign_error_rate,
        "no_detection": results.count("no_detection"),
        "valid_tests": valid_tests,
        "replicates_dropped_invalid": dropped,
    }


# ---------------------------------------------------------------------
# The tasks
# ---------------------------------------------------------------------

def run_task1(df, true_auc, classifiers):
    """Task 1: the Week 1 definitions on the reference files, both truths."""
    # same pair for both truths, so the only thing that changes is the truth
    pair = pick_power_pair(truth_for(true_auc, classifiers, "asymptotic"))

    print("=== TASK 1: Week 1 definitions, both truths ===")
    print("Rows read:", len(df), "| classifiers:", len(classifiers), classifiers)
    print("Power is calculated for the pair:", pair)
    print()

    rows = []
    all_detail = []
    all_dropped = []

    for n in sorted(df["n_sub"].unique()):
        df_n = df[df["n_sub"] == n]
        table_row = {"n_sub": int(n)}

        for version in VERSIONS:
            truth = truth_version(true_auc, classifiers, version, n)
            detail = []
            dropped = []
            results = compute_stats(df_n, truth, classifiers, pair, detail, dropped)

            for d in detail:
                d["n_sub"] = int(n)
                d["truth"] = version
            for d in dropped:
                d["n_sub"] = int(n)
                d["truth"] = version
            all_detail.extend(detail)
            all_dropped.extend(dropped)

            print(f"--- n_sub = {n}, Version {version} ({VERSIONS[version]}),"
                  f" true best: {results['true_best']} ---")
            for key in ["winner_correct_rate", "mean_kendall_tau", "mean_optimism",
                        "power", "sign_error_rate", "ties_excluded",
                        "replicates_dropped_invalid"]:
                print(f"  {key}: {results[key]}")

            for key in ["winner_correct_rate", "mean_kendall_tau", "mean_optimism",
                        "power", "sign_error_rate"]:
                if results[key] is None:
                    table_row[key + "_" + version] = None
                else:
                    table_row[key + "_" + version] = round(results[key], 4)

        table_row["power_pair"] = f"{pair[0]} vs {pair[1]}"
        table_row["replicates_used"] = results["replicates_used"]
        table_row["ties_excluded"] = results["ties_excluded"]
        table_row["replicates_dropped_invalid"] = results["replicates_dropped_invalid"]
        rows.append(table_row)
        print()

    out_path = DATA_DIR / "Task1_results_table.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print("Saved table to", out_path)

    # one line per replicate: the table above is just the averages of this file
    detail_df = pd.DataFrame(all_detail)
    first = ["truth", "n_sub", "replicate_id"] + ["mean_auc_" + c for c in classifiers]
    last = ["winner", "tied_for_first", "winner_correct", "kendall_tau", "optimism", "power_result"]
    detail_df = detail_df[first + last]
    detail_path = DATA_DIR / "Task1_per_replicate.csv"
    detail_df.to_csv(detail_path, index=False)
    print("Saved replicate-by-replicate results to", detail_path)

    # list of dropped replicates (a replicate is dropped for both truths,
    # so only list it once). This is empty for the reference files.
    dropped_df = pd.DataFrame(all_dropped, columns=["truth", "n_sub", "replicate_id", "reason"])
    dropped_df = dropped_df.drop_duplicates(["n_sub", "replicate_id"]).drop(columns="truth")
    dropped_path = DATA_DIR / "dropped_replicates.csv"
    dropped_df.to_csv(dropped_path, index=False)
    print("Saved dropped replicates to", dropped_path)
    print()


def run_task3(df, true_auc, classifiers):
    """Task 3: power for a close pair and a wide-gap pair, at every sample size."""
    print("=== TASK 3: power for a close pair and a wide-gap pair ===")

    close_pair = ("gb", "knn")
    wide_pair = ("dtree", "logreg")
    pairs = [
        ("Close pair", close_pair),
        ("Wide-gap pair", wide_pair),
    ]

    # the pairs are picked using the truth at n = 50
    truth_50 = truth_for(true_auc, classifiers, 50)
    for label, pair in pairs:
        c1, c2 = pair
        gap_50 = abs(truth_50[c1] - truth_50[c2])

        print(f"{label} selected at n=50: {c1} vs {c2}; true AUC gap = {gap_50:.6f}")

        if label == "Close pair" and gap_50 >= 0.01:
            raise ValueError("Close pair must have an AUC gap below 0.01.")
        if label == "Wide-gap pair" and gap_50 <= 0.05:
            raise ValueError("Wide-gap pair must have an AUC gap above 0.05.")

    print()

    all_results = []
    for n in sorted(df["n_sub"].unique()):
        df_n = df[df["n_sub"] == n]

        for label, pair in pairs:
            for version in VERSIONS:
                truth = truth_version(true_auc, classifiers, version, n)
                result = compute_pair_power(df_n, truth, classifiers, pair)

                row = {"sample_size": int(n), "pair_type": label, "truth": version}
                row.update(result)
                all_results.append(row)

                print(
                    f"n={n}, {label}, Version {version}, pair={result['pair']}, "
                    f"gap={result['true_auc_gap']:.6f}, "
                    f"better={result['true_better']}, "
                    f"power={result['power']}, "
                    f"sign_error_rate={result['sign_error_rate']}"
                )

    results_df = pd.DataFrame(all_results)
    out_path = DATA_DIR / "task3_power_results.csv"
    results_df.to_csv(out_path, index=False)
    print("\nSaved results to", out_path)
    print()


def main():
    which = "all"
    if len(sys.argv) > 1:
        which = sys.argv[1].lower()
    if which not in ("all", "task1", "task3"):
        print("Use one of: task1, task3 (or nothing, to run both)")
        return

    true_auc, asymptotic_auc, classifiers = load_truth()
    df = pd.read_csv(RESULTS_PATH)

    if which in ("all", "task1"):
        run_task1(df, true_auc, classifiers)
    if which in ("all", "task3"):
        run_task3(df, true_auc, classifiers)


if __name__ == "__main__":
    main()
