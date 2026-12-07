"""
CSIT332 Component C - Week 2 Task 2

Version A uses sample-size-specific truth.
Version B uses asymptotic truth.

After the Week 2 feedback we report all four quantities (winner-correct,
Kendall's tau, optimism and power / sign error) under both versions, since
all of them depend on which truth is used.

Input files:
    data/reference_results.csv
    data/reference_truth.csv

Run (from the Week_2 folder):
    python src/task2_compare_truth.py

Output files (saved in data/):
    task2_per_replicate.csv
    task2_summary.csv
    Task1_Task2_combined_results.csv

Tie rule and invalid-fold rule:
    These come from compute_statistics.py, so Task 1, 2 and 3 all use the
    same rules.
    - If classifiers share the highest mean AUC, there is no winner for
      that replicate. It is left out of winner-correct and optimism and
      counted in observed_tie_replicates (it is no longer counted as
      incorrect).
    - If any classifier has a bad fold in a replicate, the whole replicate
      is dropped and counted in replicates_dropped_invalid.
"""

from pathlib import Path
import sys

import pandas as pd

# so we can import compute_statistics.py from the same folder
sys.path.insert(0, str(Path(__file__).resolve().parent))
from compute_statistics import (
    DATA_DIR, RESULTS_PATH, VERSIONS, compute_stats, load_truth,
    pick_power_pair, truth_for, truth_version,
)

# File locations
DETAILS_FILE = DATA_DIR / "task2_per_replicate.csv"
SUMMARY_FILE = DATA_DIR / "task2_summary.csv"
COMBINED_FILE = DATA_DIR / "Task1_Task2_combined_results.csv"

SAMPLE_SIZES = [50, 100, 200, 500]
EXPECTED_REPLICATES = 100


def main():
    # Read the results file and check the columns are there
    results = pd.read_csv(RESULTS_PATH)

    results_columns = {"n_sub", "replicate_id", "classifier_id", "fold_id", "auc"}
    if not results_columns.issubset(results.columns):
        missing = results_columns - set(results.columns)
        raise ValueError(f"Missing columns in results file: {missing}")

    true_auc, asymptotic_auc, classifiers = load_truth()

    # Use the same power pair for both versions, so the only thing that
    # changes between A and B is the truth
    pair = pick_power_pair(truth_for(true_auc, classifiers, "asymptotic"))

    replicate_rows = {}
    combined_rows = []

    # Calculate results separately for each sample size
    for n in SAMPLE_SIZES:
        results_at_n = results[results["n_sub"] == n]

        number_of_replicates = results_at_n["replicate_id"].nunique()
        if number_of_replicates != EXPECTED_REPLICATES:
            raise ValueError(
                f"Expected {EXPECTED_REPLICATES} replicates at n={n}, "
                f"but found {number_of_replicates}"
            )

        row = {"n_sub": n}

        for version in VERSIONS:
            truth = truth_version(true_auc, classifiers, version, n)
            detail = []
            stats = compute_stats(results_at_n, truth, classifiers, pair, detail)

            row["best_classifier_" + version] = stats["true_best"]
            row["winner_correct_rate_" + version] = stats["winner_correct_rate"]
            row["kendall_tau_" + version] = stats["mean_kendall_tau"]
            row["optimism_" + version] = stats["mean_optimism"]
            row["power_" + version] = stats["power"]
            row["sign_error_rate_" + version] = stats["sign_error_rate"]

            # Save one row per replicate, with A and B next to each other
            for d in detail:
                key = (n, d["replicate_id"])
                if key not in replicate_rows:
                    replicate_rows[key] = {
                        "n_sub": n,
                        "replicate_id": d["replicate_id"],
                        "declared_winner": d["winner"],
                        "tied_for_first": d["tied_for_first"],
                    }
                    for c in classifiers:
                        replicate_rows[key]["mean_auc_" + c] = d["mean_auc_" + c]

                replicate_rows[key]["winner_correct_" + version] = d["winner_correct"]
                replicate_rows[key]["kendall_tau_" + version] = d["kendall_tau"]
                replicate_rows[key]["optimism_" + version] = d["optimism"]
                replicate_rows[key]["power_result_" + version] = d["power_result"]

        # The counts are the same for A and B, so take them from the last one
        row["power_pair"] = f"{pair[0]} vs {pair[1]}"
        row["replicates_used"] = stats["replicates_used"]
        row["observed_tie_replicates"] = stats["ties_excluded"]
        row["replicates_dropped_invalid"] = stats["replicates_dropped_invalid"]
        combined_rows.append(row)

    combined = pd.DataFrame(combined_rows)
    per_replicate = pd.DataFrame(list(replicate_rows.values()))

    # Task 2 summary: winner-correct and optimism
    summary = combined[[
        "n_sub", "replicates_used", "best_classifier_A", "best_classifier_B",
        "winner_correct_rate_A", "winner_correct_rate_B",
        "optimism_A", "optimism_B",
        "observed_tie_replicates", "replicates_dropped_invalid",
    ]]
    summary = summary.rename(columns={
        "optimism_A": "mean_optimism_A",
        "optimism_B": "mean_optimism_B",
    })

    # Combined table: all four quantities, A and B
    combined = combined[[
        "n_sub",
        "winner_correct_rate_A", "winner_correct_rate_B",
        "kendall_tau_A", "kendall_tau_B",
        "optimism_A", "optimism_B",
        "power_A", "power_B",
        "sign_error_rate_A", "sign_error_rate_B",
        "power_pair", "replicates_used",
        "observed_tie_replicates", "replicates_dropped_invalid",
    ]]

    # Write the output files
    per_replicate.to_csv(DETAILS_FILE, index=False, float_format="%.6f")
    summary.to_csv(SUMMARY_FILE, index=False, float_format="%.6f")
    combined.to_csv(COMBINED_FILE, index=False, float_format="%.6f")

    print(f"Saved replicate results to {DETAILS_FILE.name}")
    print(f"Saved summary results to {SUMMARY_FILE.name}")
    print(f"Saved combined results to {COMBINED_FILE.name}")
    print()
    pd.set_option("display.width", 220)
    print(combined.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
