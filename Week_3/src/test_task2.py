"""
Tests for task2_candidate_count.py on small made-up data where the answer
is known. Run with: python test_task2.py   (should print: all passed)
"""

import warnings

import pandas as pd

from task2_candidate_count import run

warnings.filterwarnings("ignore")
COLS = ["dataset_id", "protocol_id", "n_sub", "replicate_id",
        "classifier_id", "repeat_id", "fold_id", "auc"]
CLFS = ["a", "b", "c", "d", "e", "f"]
TRUTH = {"50": {"a": .90, "b": .85, "c": .80, "d": .75, "e": .70, "f": .65},
         "asymptotic": {"a": .70, "b": .95, "c": .80, "d": .75, "e": .85, "f": .65}}
failures = []


def check(name, cond):
    print(("PASS: " if cond else "FAIL: ") + name)
    if not cond:
        failures.append(name)


def make(reps, protocol="cv5"):
    """reps = {replicate_id: {classifier: auc or {fold: auc}}}"""
    rows = []
    for rep, clfs in reps.items():
        for c, v in clfs.items():
            folds = v if isinstance(v, dict) else {f: v for f in range(1, 6)}
            for f, auc in folds.items():
                rows.append(["toy", protocol, 50, rep, c, 1, f, auc])
    return pd.DataFrame(rows, columns=COLS)


def table_row(table, k, truth="A_truth_at_n"):
    return table[(table["truth"] == truth) & (table["k"] == k)].iloc[0]


# 1. observed order == true order: every subset picks right, optimism known
perfect = {1: {c: TRUTH["50"][c] + 0.01 for c in CLFS}}
per, table, _ = run(make(perfect), TRUTH, CLFS)
check("subset counts are 15, 20, 15, 6, 1",
      [int(table_row(table, k)["subsets"]) for k in [2, 3, 4, 5, 6]] == [15, 20, 15, 6, 1])
check("perfect ranking: winner-correct 1 at every k",
      all(table_row(table, k)["winner_correct"] == 1 for k in [2, 3, 4, 5, 6]))
check("perfect ranking: optimism is exactly +0.01 at every k",
      all(abs(table_row(table, k)["mean_optimism"] - 0.01) < 1e-9 for k in [2, 3, 4, 5, 6]))
check("1/k column", list(table[table.truth == "A_truth_at_n"]["chance_1_over_k"].round(4))
      == [0.5, 0.3333, 0.25, 0.2, 0.1667])

# 2. asymptotic truth is judged separately: b is the asymptotic best
check("asymptotic truth: full set picks a, which is not the asymptotic best",
      table_row(table, 6, "B_asymptotic")["winner_correct"] == 0)

# 3. a tie for first inside a subset excludes it there only
tied = {1: {**{c: TRUTH["50"][c] for c in CLFS}, "b": TRUTH["50"]["a"]}}
per, table, _ = run(make(tied), TRUTH, CLFS)
ab = per[(per.truth == "A_truth_at_n") & (per.subset == "a b")].iloc[0]
cd = per[(per.truth == "A_truth_at_n") & (per.subset == "c d")].iloc[0]
check("tie a = b: subset 'a b' excluded and counted", ab.ties_excluded == 1 and ab.replicates_used == 0)
check("tie a = b: subset 'c d' unaffected", cd.ties_excluded == 0 and cd.winner_correct == 1)
check("tie a = b: only 1 of the 15 pairs is affected",
      table_row(table, 2)["ties_excluded"] == 1)

# 4. an invalid fold drops the replicate for every subset
bad = {1: {c: TRUTH["50"][c] for c in CLFS},
       2: {**{c: TRUTH["50"][c] for c in CLFS}, "f": {1: .6, 2: .6, 3: None, 4: .6, 5: .6}}}
per, table, dropped = run(make(bad), TRUTH, CLFS)
check("invalid fold in f: replicate 2 dropped once, listed",
      len(dropped) == 1 and dropped.iloc[0].replicate_id == 2)
check("invalid fold in f: subset without f also loses replicate 2",
      per[(per.truth == "A_truth_at_n") & (per.subset == "a b")].iloc[0].replicates_used == 1)

missing = {1: {c: TRUTH["50"][c] for c in CLFS},
           2: {**{c: TRUTH["50"][c] for c in CLFS}, "c": {1: .8, 2: .8, 3: .8, 4: .8}}}
_, _, dropped = run(make(missing), TRUTH, CLFS)
check("missing fold 5: replicate dropped", len(dropped) == 1)

# 5. only cv5 rows are used
mixed = pd.concat([make(perfect), make({1: {c: 0.5 for c in CLFS}}, protocol="split80")])
_, table, _ = run(mixed, TRUTH, CLFS)
check("split80 rows are ignored", table_row(table, 6)["winner_correct"] == 1)

# 6. winner-correct is averaged per subset, then across subsets
# replicate 1 perfect; replicate 2 reverses a and b only
rev = {1: {c: TRUTH["50"][c] for c in CLFS},
       2: {**{c: TRUTH["50"][c] for c in CLFS}, "a": .84}}
per, table, _ = run(make(rev), TRUTH, CLFS)
# k=2: only subset 'a b' is affected (0.5); the other 14 are 1 -> mean 14.5/15
check("averaging: k=2 winner-correct = 14.5/15",
      abs(table_row(table, 2)["winner_correct"] - 14.5 / 15) < 1e-9)

print("\nall passed" if not failures else f"\n{len(failures)} FAILED")
