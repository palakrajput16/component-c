"""
Builds a SIMULATED results/truth pair in the v2 schema, only to test
task3_pair_power.py when the real LMS files are not at hand.
NOT real results - never submit its outputs.
Fold AUCs share a per-replicate-per-classifier effect (like overlapping
training sets), so the ordinary test should be overconfident here.
"""
import sys
import numpy as np, pandas as pd
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
clfs = ["dtree", "gb", "knn", "logreg", "rf", "svm"]
sizes = [50, 100, 200, 500, 1000, 2000]
true = {c: 0.70 + 0.03 * i for i, c in enumerate(clfs)}
true["knn"] = true["gb"] + 0.002          # a near-tie pair
rows, trows = [], []
for n in sizes:
    sd_rep, sd_fold = 0.6 / np.sqrt(n) ** 1, 0.5 / np.sqrt(n) ** 0.5 * 0.5
    for c in clfs:
        trows.append(("sim", c, n, true[c]))
    for proto, reps, rpts in (("cv5", 100, 1), ("repcv5x10", 50 if n <= 500 else 0, 10)):
        for r in range(1, reps + 1):
            shared = rng.normal(0, sd_rep * 0.5)            # whole-sample effect
            for c in clfs:
                ce = rng.normal(0, sd_rep * 0.3)            # classifier x sample
                for rp in range(1, rpts + 1):
                    for f in range(1, 6):
                        fe = rng.normal(0, sd_fold * 0.5)
                        rows.append(("sim", proto, n, r, c, rp, f,
                                     true[c] + shared + ce + fe))
pd.DataFrame(rows, columns=["dataset_id", "protocol_id", "n_sub", "replicate_id",
    "classifier_id", "repeat_id", "fold_id", "auc"]).to_csv(out / "sim_results_v2.csv", index=False)
trows += [("sim", c, "asymptotic", true[c] + 0.03) for c in clfs]
pd.DataFrame(trows, columns=["dataset_id", "classifier_id", "n_sub", "true_auc"]).to_csv(out / "sim_truth_v2.csv", index=False)
