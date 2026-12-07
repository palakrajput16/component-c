"""
Component C, Week 1 - makes a small dataset full of edge cases (added after feedback)

Our toy data (results_extended.csv) doesn't have any of the edge cases from
Edge_Cases.pdf, so we never actually showed that our rules work. This script
makes a small file where each replicate has one problem on purpose. The
numbers are simple so we could work out the right answers by hand.
test_edge_cases.py then runs our code on this file and checks the answers.

It saves:
    ../data/edge_case_truth.csv
    ../data/edge_case_results.csv

Dataset "edge" (truth: c1 = 0.85, c2 = 0.82, c3 = 0.76), cv5, n_sub = 100

  rep  what's wrong with it               what should happen
  ---  ---------------------------------  -------------------------------------
   1   nothing (normal replicate)         used, c1 wins, correct detection
   2   c1 and c2 tie on mean AUC          used, counted as a tie, not correct,
                                          c1 chosen by tie-break, no detection
   3   c2 clearly beats c1                used, wrong winner, sign error
   4   c3 fold 2 AUC is blank             used, fold 2 left out for everyone
   5   c2 fold 1 AUC is 1.70              used, fold 1 left out for everyone
   6   c1 only has one usable fold        used, but power not tested
   7   all of c2's AUCs are blank         dropped
   8   no rows for c3                     dropped (missing classifier)
   9   rows for c1, c2, c4 (no c3)        dropped (c3 missing, c4 unexpected)
  10   c2 fold 3 is in there twice        dropped (duplicate row)
  11   c1 has an extra fold 6             dropped (unexpected fold)
  12   c2 has no fold 4 row               dropped (missing fold row)
  13   c1 is c2 + 0.03 on every fold      used, but power not tested
                                          (all differences are the same)

Dataset "edge_truthtie" (truth: c1 = c2 = 0.85, c3 = 0.76)

   1   tie in the truth file              used, winner-correct and power
                                          both "not defined"
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BLANK = None   # saved as an empty cell, meaning the AUC couldn't be computed

# Normal fold values that we reuse in a lot of the replicates
C1 = [0.86, 0.87, 0.85, 0.86, 0.88]   # mean 0.864
C2 = [0.82, 0.83, 0.81, 0.82, 0.83]   # mean 0.822
C3 = [0.75, 0.76, 0.74, 0.77, 0.75]   # mean 0.754


def folds(values):
    """[a, b, c, d, e] -> {1: a, 2: b, ...}"""
    return {i + 1: v for i, v in enumerate(values)}


def with_changes(values, changes):
    """Copy of a fold dict with some folds overwritten."""
    out = folds(values)
    out.update(changes)
    return out


# Each replicate is {classifier: [(fold_id, auc), ...]}.
# We use a list instead of a dict so we can add a duplicate fold on purpose.
def rows_of(d):
    return [(f, v) for f, v in d.items()]


EDGE = {
    1: {"c1": rows_of(folds(C1)), "c2": rows_of(folds(C2)), "c3": rows_of(folds(C3))},

    2: {"c1": rows_of(folds([0.80, 0.84, 0.82, 0.83, 0.81])),   # mean 0.82
        "c2": rows_of(folds([0.81, 0.83, 0.82, 0.82, 0.82])),   # mean 0.82
        "c3": rows_of(folds(C3))},

    3: {"c1": rows_of(folds([0.78, 0.79, 0.78, 0.80, 0.79])),   # mean 0.788
        "c2": rows_of(folds([0.83, 0.84, 0.83, 0.84, 0.85])),   # mean 0.838
        "c3": rows_of(folds(C3))},

    4: {"c1": rows_of(folds(C1)), "c2": rows_of(folds(C2)),
        "c3": rows_of(with_changes(C3, {2: BLANK}))},

    5: {"c1": rows_of(folds(C1)),
        "c2": rows_of(with_changes(C2, {1: 1.70})),
        "c3": rows_of(folds(C3))},

    6: {"c1": rows_of(with_changes(C1, {2: BLANK, 3: BLANK, 4: BLANK, 5: BLANK})),
        "c2": rows_of(folds(C2)), "c3": rows_of(folds(C3))},

    7: {"c1": rows_of(folds(C1)),
        "c2": rows_of(folds([BLANK] * 5)),
        "c3": rows_of(folds(C3))},

    8: {"c1": rows_of(folds(C1)), "c2": rows_of(folds(C2))},

    9: {"c1": rows_of(folds(C1)), "c2": rows_of(folds(C2)), "c4": rows_of(folds(C3))},

    10: {"c1": rows_of(folds(C1)),
         "c2": rows_of(folds(C2)) + [(3, 0.90)],
         "c3": rows_of(folds(C3))},

    11: {"c1": rows_of(folds(C1)) + [(6, 0.87)],
         "c2": rows_of(folds(C2)), "c3": rows_of(folds(C3))},

    12: {"c1": rows_of(folds(C1)),
         "c2": [r for r in rows_of(folds(C2)) if r[0] != 4],
         "c3": rows_of(folds(C3))},

    # c1 is exactly c2 + 0.03 on every fold. Because of floating point the
    # differences aren't perfectly equal, and a normal t-test gives t ~ 1e15
    # and p ~ 0. Our code should notice this and skip the test.
    13: {"c1": rows_of(folds([0.85, 0.86, 0.84, 0.85, 0.86])),
         "c2": rows_of(folds([0.82, 0.83, 0.81, 0.82, 0.83])),
         "c3": rows_of(folds(C3))},
}

TRUTH_TIE = {
    1: {"c1": rows_of(folds(C1)), "c2": rows_of(folds(C2)), "c3": rows_of(folds(C3))},
}


def build(dataset_id, replicates):
    rows = []
    for rep_id, by_clf in replicates.items():
        for clf, fold_rows in by_clf.items():
            for fold_id, auc in fold_rows:
                rows.append((dataset_id, "cv5", 100, rep_id, clf, fold_id, auc))
    return rows


def main():
    truth = pd.DataFrame(
        [("edge", "c1", 0.85), ("edge", "c2", 0.82), ("edge", "c3", 0.76),
         ("edge_truthtie", "c1", 0.85), ("edge_truthtie", "c2", 0.85),
         ("edge_truthtie", "c3", 0.76)],
        columns=["dataset_id", "classifier_id", "true_auc"])

    results = pd.DataFrame(
        build("edge", EDGE) + build("edge_truthtie", TRUTH_TIE),
        columns=["dataset_id", "protocol_id", "n_sub", "replicate_id",
                 "classifier_id", "fold_id", "auc"])

    truth.to_csv(DATA_DIR / "edge_case_truth.csv", index=False)
    results.to_csv(DATA_DIR / "edge_case_results.csv", index=False)
    print(f"Wrote edge_case_truth.csv ({len(truth)} rows) and "
          f"edge_case_results.csv ({len(results)} rows) in {DATA_DIR}")


if __name__ == "__main__":
    main()
