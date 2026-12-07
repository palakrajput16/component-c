"""
Simple tests for compute_statistics.py.

Each test builds a tiny, made-up dataset where we already know what the
answer should be, runs it through our actual functions, and checks that
we get that answer. This is how we prove the edge cases are actually
handled, since truth.csv and results.csv don't contain any of them.

Updated after the Week 2 feedback:
  - a tie for first place should be left out and counted, not scored 0
  - any bad fold should drop the whole replicate, not just that fold
  - the truth version (A or B) should change all four quantities

Run this with: python3 test_edge_cases.py
"""

import pandas as pd

from compute_statistics import get_mean_auc, compute_stats, compute_pair_power

passed = 0
failed = 0


def check(description, condition):
    global passed, failed
    if condition:
        passed += 1
        print("PASS:", description)
    else:
        failed += 1
        print("FAIL:", description)


def build_data(classifier_folds, replicate_id=1):
    """
    classifier_folds looks like:
        {"c1": {1: 0.80, 2: 0.82, 3: 0.81, 4: 0.83, 5: 0.79}, "c2": {...}}
    fold_id -> auc value. A missing fold_id means that row just doesn't
    exist. A value of None means the row exists but auc is missing.
    All rows are put in n_sub 100, protocol cv5.
    """
    rows = []
    for classifier, folds in classifier_folds.items():
        for fold_id, auc in folds.items():
            rows.append(["toy", "cv5", 100, replicate_id, classifier, fold_id, auc])

    columns = ["dataset_id", "protocol_id", "n_sub", "replicate_id",
               "classifier_id", "fold_id", "auc"]
    return pd.DataFrame(rows, columns=columns)


def same_value(auc):
    """All 5 folds with the same auc."""
    return {f: auc for f in range(1, 6)}


# Most tests use these three classifiers and this truth (c1 is truly best)
TRUE_AUC = {"c1": 0.85, "c2": 0.82, "c3": 0.76}
CLASSIFIERS = ["c1", "c2", "c3"]
PAIR = ("c1", "c2")


def clean_replicate(replicate_id):
    """A normal replicate where c1 wins with 0.86."""
    return build_data({
        "c1": same_value(0.86),
        "c2": same_value(0.80),
        "c3": same_value(0.70),
    }, replicate_id)


def with_one_bad_replicate(c1_folds):
    """Replicate 1 uses the given folds for c1, replicate 2 is clean."""
    bad = build_data({
        "c1": c1_folds,
        "c2": same_value(0.80),
        "c3": same_value(0.70),
    }, 1)
    return pd.concat([bad, clean_replicate(2)], ignore_index=True)


# ---------------------------------------------------------------------
# Test 1: works for more than 3 classifiers
# ---------------------------------------------------------------------
def test_more_than_3_classifiers():
    true_auc = {"c1": 0.90, "c2": 0.85, "c3": 0.80, "c4": 0.75, "c5": 0.70, "c6": 0.65}
    classifiers = sorted(true_auc.keys())

    folds = {}
    for c in classifiers:
        folds[c] = same_value(true_auc[c])

    df = build_data(folds)
    results = compute_stats(df, true_auc, classifiers, ("c1", "c2"))

    check("6 classifiers: winner_correct_rate is 1.0", results["winner_correct_rate"] == 1.0)
    check("6 classifiers: n_classifiers is 6", results["n_classifiers"] == 6)
    check("6 classifiers: perfect order gives tau = 1", abs(results["mean_kendall_tau"] - 1) < 1e-9)


# ---------------------------------------------------------------------
# Test 2: a tie for first place is left out, not counted as wrong
# ---------------------------------------------------------------------
def test_observed_tie():
    tied = build_data({
        "c1": same_value(0.80),  # c1 and c2 tie exactly
        "c2": same_value(0.80),
        "c3": same_value(0.70),
    }, 1)
    df = pd.concat([tied, clean_replicate(2)], ignore_index=True)

    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("observed tie: ties_excluded is 1", results["ties_excluded"] == 1)
    check("observed tie: winner_correct_rate is 1.0 (the tie isn't scored as 0)",
          results["winner_correct_rate"] == 1.0)
    check("observed tie: optimism only uses the replicate with a winner",
          abs(results["mean_optimism"] - (0.86 - 0.85)) < 1e-9)
    check("observed tie: the tied replicate is still used for tau and power",
          results["replicates_used"] == 2)


# ---------------------------------------------------------------------
# Test 3: if every replicate is a tie, there is no rate at all
# ---------------------------------------------------------------------
def test_only_ties():
    df = build_data({
        "c1": same_value(0.80),
        "c2": same_value(0.80),
        "c3": same_value(0.70),
    })
    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("only ties: winner_correct_rate is None, not 0",
          results["winner_correct_rate"] is None)


# ---------------------------------------------------------------------
# Test 4: floating point noise still counts as a tie
# ---------------------------------------------------------------------
def test_float_noise_tie():
    # 0.1 + 0.2 is 0.30000000000000004 in Python, but it should tie with 0.3
    df = build_data({
        "c1": same_value(0.1 + 0.2),
        "c2": same_value(0.3),
        "c3": same_value(0.1),
    })
    results = compute_stats(df, {"c1": 0.4, "c2": 0.3, "c3": 0.2}, CLASSIFIERS, PAIR)
    check("float noise: counted as a tie", results["ties_excluded"] == 1)


# ---------------------------------------------------------------------
# Test 5: a tie in the truth itself
# ---------------------------------------------------------------------
def test_truth_tie():
    true_auc = {"c1": 0.85, "c2": 0.85, "c3": 0.76}  # c1 and c2 tied in truth
    df = clean_replicate(1)

    results = compute_stats(df, true_auc, CLASSIFIERS, PAIR)
    check("truth tie: winner_correct_rate is None (nothing to compare against)",
          results["winner_correct_rate"] is None)
    check("truth tie: replicates_skipped_for_truth_tie is 1",
          results["replicates_skipped_for_truth_tie"] == 1)
    check("truth tie: power is None for a pair tied in the truth",
          results["power"] is None)


# ---------------------------------------------------------------------
# Test 6: a classifier is completely missing from a replicate
# ---------------------------------------------------------------------
def test_missing_classifier():
    df = build_data({
        "c1": same_value(0.86),
        "c2": same_value(0.80),
        # c3 is missing entirely
    })

    check("missing classifier: get_mean_auc gives nothing back",
          get_mean_auc(df, CLASSIFIERS) == {})

    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("missing classifier: replicate is dropped", results["replicates_dropped_invalid"] == 1)
    check("missing classifier: winner_correct_rate is None", results["winner_correct_rate"] is None)


# ---------------------------------------------------------------------
# Test 7: a missing/blank AUC value drops the whole replicate
# ---------------------------------------------------------------------
def test_missing_auc_value():
    df = with_one_bad_replicate({1: 0.86, 2: 0.85, 3: None, 4: 0.84, 5: 0.83})
    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("missing auc: the replicate is dropped, not averaged over 4 folds",
          results["replicates_dropped_invalid"] == 1)
    check("missing auc: only the clean replicate is used", results["replicates_used"] == 1)


# ---------------------------------------------------------------------
# Test 8: fewer than 5 fold rows drops the whole replicate
# ---------------------------------------------------------------------
def test_missing_fold_rows():
    df = with_one_bad_replicate({1: 0.86, 2: 0.85, 3: 0.84})  # only 3 folds
    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("missing fold rows: the replicate is dropped, not averaged over 3 folds",
          results["replicates_dropped_invalid"] == 1)


# ---------------------------------------------------------------------
# Test 9: a fold number outside 1-5 drops the whole replicate
# ---------------------------------------------------------------------
def test_unexpected_fold_number():
    df = with_one_bad_replicate({1: 0.86, 2: 0.85, 3: 0.84, 4: 0.83, 5: 0.82, 9: 0.10})
    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("fold 9: the replicate is dropped", results["replicates_dropped_invalid"] == 1)


# ---------------------------------------------------------------------
# Test 10: an auc outside 0-1 drops the whole replicate
# ---------------------------------------------------------------------
def test_auc_out_of_range():
    df = with_one_bad_replicate({1: 0.86, 2: 0.85, 3: 1.40, 4: 0.84, 5: 0.83})
    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("auc of 1.40: the replicate is dropped", results["replicates_dropped_invalid"] == 1)


# ---------------------------------------------------------------------
# Test 11: the same fold twice with DIFFERENT values drops the replicate
# ---------------------------------------------------------------------
def test_conflicting_duplicate_fold():
    df = clean_replicate(1)
    extra_row = pd.DataFrame([["toy", "cv5", 100, 1, "c1", 1, 0.10]], columns=df.columns)
    df = pd.concat([df, extra_row], ignore_index=True)

    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("fold 1 twice (0.86 and 0.10): replicate is dropped",
          results["replicates_dropped_invalid"] == 1)


# ---------------------------------------------------------------------
# Test 12: the same row repeated with the SAME value is fine
# ---------------------------------------------------------------------
def test_exact_duplicate_row():
    df = clean_replicate(1)
    extra_row = pd.DataFrame([["toy", "cv5", 100, 1, "c1", 1, 0.86]], columns=df.columns)
    df = pd.concat([df, extra_row], ignore_index=True)

    results = compute_stats(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("repeated row: replicate is kept", results["replicates_dropped_invalid"] == 0)
    check("repeated row: mean stays 0.86", abs(get_mean_auc(df, CLASSIFIERS)["c1"] - 0.86) < 1e-9)


# ---------------------------------------------------------------------
# Test 13: Task 3 power uses the same drop rule
# ---------------------------------------------------------------------
def test_pair_power_drop_rule():
    # c3 is bad in replicate 1, but we're testing c1 vs c2
    bad = build_data({
        "c1": same_value(0.86),
        "c2": same_value(0.80),
        "c3": {1: 0.70, 2: 0.70},
    }, 1)
    df = pd.concat([bad, clean_replicate(2)], ignore_index=True)

    result = compute_pair_power(df, TRUE_AUC, CLASSIFIERS, PAIR)
    check("pair power: a bad fold in c3 still drops the replicate for c1 vs c2",
          result["replicates_dropped_invalid"] == 1 and result["valid_tests"] == 1)


# ---------------------------------------------------------------------
# Test 14: switching the truth changes all four quantities
# ---------------------------------------------------------------------
def test_both_truths():
    truth_a = {"c1": 0.85, "c2": 0.82, "c3": 0.76}  # c1 truly best
    truth_b = {"c1": 0.80, "c2": 0.90, "c3": 0.76}  # c2 truly best

    # c1 clearly beats c2 on every fold, in 5 replicates
    parts = []
    for rep in range(1, 6):
        parts.append(build_data({
            "c1": {f: 0.86 + 0.01 * f for f in range(1, 6)},
            "c2": {f: 0.80 + 0.005 * f for f in range(1, 6)},
            "c3": same_value(0.70),
        }, rep))
    df = pd.concat(parts, ignore_index=True)

    a = compute_stats(df, truth_a, CLASSIFIERS, PAIR)
    b = compute_stats(df, truth_b, CLASSIFIERS, PAIR)

    check("both truths: winner-correct is 1 under A and 0 under B",
          a["winner_correct_rate"] == 1 and b["winner_correct_rate"] == 0)
    check("both truths: tau is different", a["mean_kendall_tau"] != b["mean_kendall_tau"])
    check("both truths: optimism is different", a["mean_optimism"] != b["mean_optimism"])
    check("both truths: same result is power under A but a sign error under B",
          a["power"] == 1 and b["sign_error_rate"] == 1)


if __name__ == "__main__":
    test_more_than_3_classifiers()
    test_observed_tie()
    test_only_ties()
    test_float_noise_tie()
    test_truth_tie()
    test_missing_classifier()
    test_missing_auc_value()
    test_missing_fold_rows()
    test_unexpected_fold_number()
    test_auc_out_of_range()
    test_conflicting_duplicate_fold()
    test_exact_duplicate_row()
    test_pair_power_drop_rule()
    test_both_truths()

    print()
    print(passed, "passed,", failed, "failed")
