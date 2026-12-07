"""
Component C, Week 1 - tests for compute_statistics.py (updated after feedback)

Each test runs our real code on data where we already know the answer,
and checks we get that answer. This is how we show the edge-case rules
actually work, since the toy data doesn't contain any of them.

  Part A - the edge_case files from make_edge_case_data.py. Each replicate
           has one problem, and we worked out the expected answers by hand.
  Part B - small made-up examples for problems with a whole file (duplicate
           in truth, unknown protocol, dataset not in truth, etc.)
  Part C - checks that replicate 1 of the toy data still matches our hand
           calculation, and that the toy results didn't change.

Run with: python test_edge_cases.py
It should end with "56 passed, 0 failed".
"""

import math
import sys
from pathlib import Path

import pandas as pd

import make_edge_case_data
from compute_statistics import (DataError, analyse_group, load_truth, run,
                                DATA_DIR)

passed = failed = 0


def check(description, condition):
    global passed, failed
    if condition:
        passed += 1
        print("PASS:", description)
    else:
        failed += 1
        print("FAIL:", description)


def close(a, b, tol=1e-9):
    return a is not None and not pd.isna(a) and abs(a - b) <= tol


def isnan(x):
    return isinstance(x, float) and math.isnan(x)


def frame(rows):
    return pd.DataFrame(rows, columns=["dataset_id", "protocol_id", "n_sub",
                                       "replicate_id", "classifier_id",
                                       "fold_id", "auc"])


def clean_rep(dataset="d", protocol="cv5", rep=1, values=None):
    values = values or {"c1": 0.86, "c2": 0.82, "c3": 0.75}
    rows = []
    for c, base in values.items():
        for f in range(1, 6):
            rows.append((dataset, protocol, 100, rep, c, f, base + 0.01 * (f % 2)))
    return rows


# =====================================================================
# Part A - the edge-case file
# =====================================================================

make_edge_case_data.main()
summary, log = run(DATA_DIR / "edge_case_truth.csv",
                   DATA_DIR / "edge_case_results.csv")
rep = {(r.dataset_id, r.replicate_id): r for r in log.itertuples()}
edge = summary[summary["dataset_id"] == "edge"].iloc[0]
tie = summary[summary["dataset_id"] == "edge_truthtie"].iloc[0]

print("\n--- Part A: one replicate per edge case ---")

r = rep[("edge", 1)]
check("rep 1 clean: c1 wins, counted correct", r.winner == "c1" and r.winner_correct == 1)
check("rep 1 clean: optimism = 0.864 - 0.85 = 0.014", close(r.optimism, 0.014))
check("rep 1 clean: correct detection", r.power_result == "correct")

r = rep[("edge", 2)]
check("rep 2 observed tie: c1 and c2 reported as tied", r.observed_tie == "c1 c2")
check("rep 2 observed tie: tie is never counted correct", r.winner_correct == 0)
check("rep 2 observed tie: tie-break picks c1 (alphabetical)", r.winner == "c1")
check("rep 2 observed tie: optimism = 0.82 - 0.85 = -0.03", close(r.optimism, -0.03))
check("rep 2 observed tie: tau-b = 2/sqrt(6) = 0.8165", close(r.kendall_tau, 2 / 6 ** 0.5))

r = rep[("edge", 3)]
check("rep 3 sign error: c2 declared winner, not correct",
      r.winner == "c2" and r.winner_correct == 0)
check("rep 3 sign error: optimism uses c2's own truth: 0.838 - 0.82 = 0.018",
      close(r.optimism, 0.018))
check("rep 3 sign error: classified as sign_error", r.power_result == "sign_error")

r = rep[("edge", 4)]
check("rep 4 blank AUC: replicate kept", r.status == "used")
check("rep 4 blank AUC: fold 2 dropped for ALL classifiers (4 folds used)", r.folds_used == 4)
check("rep 4 blank AUC: c1 mean over folds 1,3,4,5 = 0.8625", close(r.mean_c1, 0.8625))
check("rep 4 blank AUC: c3 mean over folds 1,3,4,5 = 0.7525", close(r.mean_c3, 0.7525))

r = rep[("edge", 5)]
check("rep 5 AUC = 1.70: treated as unusable, 4 folds used",
      r.status == "used" and r.folds_used == 4)
check("rep 5 AUC = 1.70: c2 mean over folds 2-5 = 0.8225", close(r.mean_c2, 0.8225))

r = rep[("edge", 6)]
check("rep 6 one usable fold: still used for winner/tau/optimism",
      r.status == "used" and r.winner_correct == 1 and close(r.optimism, 0.01))
check("rep 6 one usable fold: power not tested", r.power_result == "not_tested")

for rid, words, label in [
        (7, "no fold has a usable AUC", "every c2 AUC blank"),
        (8, "missing classifier(s) ['c3']", "classifier c3 absent"),
        (9, "unexpected classifier(s) ['c4']", "c1, c2, c4 present"),
        (10, "duplicate row(s) c2 fold 3", "duplicate fold row"),
        (11, "unexpected fold_id(s) c1 fold 6", "extra fold 6"),
        (12, "missing fold row(s) c2 [4]", "missing fold row")]:
    r = rep[("edge", rid)]
    check(f"rep {rid} {label}: dropped with reason '{words}'",
          r.status == "dropped" and words in r.reason)

check("rep 9 (feedback example c1,c2,c4): c3 reported missing as well",
      "missing classifier(s) ['c3']" in rep[("edge", 9)].reason)
check("rep 12: unequal fold structure reported",
      "same set of folds" in rep[("edge", 12)].reason)

r = rep[("edge", 13)]
check("rep 13 zero-variance differences: power not tested (no fake p ~ 0)",
      r.power_result == "not_tested" and isnan(r.p_value))

print("\n--- Part A: totals for dataset 'edge' ---")
check("7 replicates used (1-6, 13), 6 dropped",
      edge.replicates_used == 7 and edge.replicates_dropped == 6)
check("dropped ids are 7-12", edge.dropped_replicate_ids == "7 8 9 10 11 12")
check("winner-correct rate = 5/7 (reps 1,4,5,6,13)", close(edge.winner_correct_rate, 5 / 7))
check("one observed tie counted", edge.observed_winner_ties == 1)
check("power uses only tested reps: 3 correct of 5", close(edge.power, 3 / 5))
check("sign-error rate = 1/5", close(edge.sign_error_rate, 1 / 5))
check("no-detection rate = 1/5", close(edge.no_detection_rate, 1 / 5))
check("2 replicates not tested for power", edge.power_replicates_not_tested == 2)

print("\n--- Part A: truth tie ---")
check("truth tie detected (c1 and c2 both 0.85)",
      bool(tie.truth_tie) and tie.true_best == "c1 c2")
check("winner-correct rate not defined under a truth tie", isnan(tie.winner_correct_rate))
check("Kendall's tau still computed (tau-b = 0.8165)", close(tie.mean_kendall_tau, 2 / 6 ** 0.5))
check("optimism still computed (0.864 - 0.85 = 0.014)", close(tie.mean_optimism, 0.014))
check("power not defined: pair has tied true AUCs",
      isnan(tie.power) and "tied true AUCs" in tie.power_pair_problem)


# =====================================================================
# Part B - problems with a whole file
# =====================================================================

print("\n--- Part B: file-level rules ---")
tmp = Path(DATA_DIR) / "_tmp_truth.csv"

pd.DataFrame([("d", "c1", 0.8), ("d", "c1", 0.7)],
             columns=["dataset_id", "classifier_id", "true_auc"]).to_csv(tmp, index=False)
try:
    load_truth(tmp)
    check("duplicate classifier in truth stops the program", False)
except DataError:
    check("duplicate classifier in truth stops the program", True)

pd.DataFrame([("d", "c1", None), ("d", "c2", 0.7)],
             columns=["dataset_id", "classifier_id", "true_auc"]).to_csv(tmp, index=False)
try:
    load_truth(tmp)
    check("blank true_auc stops the program", False)
except DataError:
    check("blank true_auc stops the program", True)
tmp.unlink()

truth3 = {"d": {"c1": 0.85, "c2": 0.82, "c3": 0.76}}

s, lg = analyse_group(frame(clean_rep(protocol="loo")), "d", "loo", truth3)
check("unknown protocol: replicates dropped and logged",
      s["replicates_dropped"] == 1 and "unknown protocol" in lg[0]["reason"])

s, lg = analyse_group(frame(clean_rep(dataset="x")), "x", "cv5", truth3)
check("dataset missing from truth: replicates dropped and logged",
      s["replicates_dropped"] == 1 and "not in truth" in lg[0]["reason"])

# Here c2 is better than c1, so the code should work that out from truth
truth_rev = {"d": {"c1": 0.80, "c2": 0.88, "c3": 0.70}}
s, _ = analyse_group(frame(clean_rep(values={"c1": 0.80, "c2": 0.88, "c3": 0.70})),
                     "d", "cv5", truth_rev)
check("pair direction read from truth (c2 > c1 here)", s["power_pair"] == "c2 > c1")

# 6 classifiers should work without changing any code
six = {f"c{i}": 0.90 - 0.03 * i for i in range(1, 7)}
s, _ = analyse_group(frame(clean_rep(values=six)), "d", "cv5", {"d": six})
check("6 classifiers handled without code change",
      s["replicates_used"] == 1 and s["winner_correct_rate"] == 1.0)

# The case from the feedback: there are still 3 classifiers, but c3 is
# missing. The old len(mean_auc) < 3 check would not have caught this.
four = {"c1": 0.85, "c2": 0.82, "c3": 0.76, "c4": 0.70}
s, lg = analyse_group(frame(clean_rep(values={"c1": 0.85, "c2": 0.82, "c4": 0.70})),
                      "d", "cv5", {"d": four})
check("c1,c2,c4 present but truth expects c3 too: dropped",
      s["replicates_dropped"] == 1 and "['c3']" in lg[0]["reason"])


# =====================================================================
# Part C - hand calculation and toy results
# =====================================================================

print("\n--- Part C: hand calculation (toy replicate 1, n_sub = 100) ---")
toy_summary, toy_log = run(DATA_DIR / "truth.csv", DATA_DIR / "results_extended.csv")
r1 = toy_log[(toy_log.n_sub == 100) & (toy_log.replicate_id == 1)].iloc[0]
check("means 0.810 / 0.830 / 0.754",
      close(r1.mean_c1, 0.81) and close(r1.mean_c2, 0.83) and close(r1.mean_c3, 0.754))
check("declared winner c2, winner_correct = 0", r1.winner == "c2" and r1.winner_correct == 0)
check("Kendall's tau = 1/3", close(r1.kendall_tau, 1 / 3))
check("optimism = 0.830 - 0.820 = 0.010", close(r1.optimism, 0.01))
check("p = 0.351, no detection", close(r1.p_value, 0.3513, 1e-4) and r1.power_result == "none")

print("\n--- Part C: toy totals unchanged by the revision ---")
t100 = toy_summary[toy_summary.n_sub == 100].iloc[0]
t500 = toy_summary[toy_summary.n_sub == 500].iloc[0]
check("n=100: 0.90 / 0.9333 / 0.004081 / power 0.30",
      close(t100.winner_correct_rate, 0.9) and close(t100.mean_kendall_tau, 14 / 15)
      and close(t100.mean_optimism, 0.004081, 1e-6) and close(t100.power, 0.3))
check("n=500: 1.00 / 1.0000 / -0.001884 / power 0.85",
      close(t500.winner_correct_rate, 1.0) and close(t500.mean_kendall_tau, 1.0)
      and close(t500.mean_optimism, -0.001884, 1e-6) and close(t500.power, 0.85))
check("toy data: nothing dropped", toy_summary.replicates_dropped.sum() == 0)


print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
