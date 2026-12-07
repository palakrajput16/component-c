"""
Component C (Group 4) - Step 4, Task 4: map the published papers onto the calculator.

Inputs:
  ../data/audit_merged.csv                   Component D's 107-paper table
  ../Results/task3_logistic_coefficients.csv Task 3 fit per protocol:
        P(correct order) = logistic(b0 + b1*gap + b2*ln(n) + b3*gap*ln(n))
  ../Results/task2_calculator_table.csv      Task 2 pooled power table (used for the
                                  Nadeau-Bengio power of k-fold papers)

Rules (from the Step 4 sheet):
  Include   gap_metric == AUC and sample_size, winner_score, runner_up_score
            all numeric. Everything else is "indeterminate" (counted, with reasons).
  Gap       observed_gap = winner_score - runner_up_score
  Protocol  holdout -> split80; kfold -> cv5; repeated_kfold -> repcv5x10;
            nested_cv -> cv5. external, bootstrap, loocv, other -> indeterminate.
  Sample    n < 50 -> 50; n above the protocol's largest size (2000; 500 for
            repcv5x10) -> that size, flagged "n_above_range".
  Verdict   reliable if estimated reliability >= 0.80, else unreliable;
            counts also at 0.70 and 0.90.
Decisions not in the sheet (flagged in the flags column):
  - observed_gap <= 0 (winner not above runner-up in the table): the fit only
    covers gaps >= 0, so the gap is set to 0 for the estimate, flag "gap_not_positive".
  - observed_gap above the largest true gap used in the fit (0.208): the
    estimate is an extrapolation, flag "gap_above_fit_range".
  - Nadeau-Bengio power (k-fold papers only) is read from the pooled Task 2 table
    (all datasets, cv5, nb) for the paper's gap group, linearly interpolated in
    ln(n) between the six grid sizes; flagged "power_interpolated" when n is not
    on the grid. For gaps <= 0 the [0,0.01) group is used.
Headline: share of mapped papers judged unreliable, with a Wilson 95% interval.

Run Task 2 and Task 3 first, then:
      python task4_map_papers.py [--data-dir DIR] [--results-dir DIR] [--out-dir DIR]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
PROTO_MAP = {"holdout": "split80", "kfold": "cv5", "repeated_kfold": "repcv5x10", "nested_cv": "cv5"}
MAX_N = {"split80": 2000, "cv5": 2000, "repcv5x10": 500}
GRID = np.array([50, 100, 200, 500, 1000, 2000])
THRESHOLDS = (0.70, 0.80, 0.90)
FIT_MAX_GAP = 0.2082          # largest true gap in Task 3's fitted cells (0.2081)
GAP_EDGES = [0.0, 0.01, 0.02, 0.05, 0.10, np.inf]
GAP_LABELS = ["[0,0.01)", "[0.01,0.02)", "[0.02,0.05)", "[0.05,0.10)", ">=0.10"]


def num(x):
    return pd.to_numeric(x, errors="coerce")


def reliability(coefs, proto, gap, n):
    b = coefs[proto]
    z = b["intercept"] + b["gap"] * gap + b["log_n"] * np.log(n) + b["gap_x_log_n"] * gap * np.log(n)
    return 1 / (1 + np.exp(-z))


def gap_group(gap):
    return GAP_LABELS[int(np.searchsorted(GAP_EDGES, max(gap, 0.0), side="right") - 1)]


def nb_power(calc, n, gap):
    """Pooled NB power (all datasets, cv5) for the gap group, interpolated in ln(n)."""
    t = calc[(calc.datasets == "all datasets") & (calc.protocol_id == "cv5") & (calc.test == "nb")
             & (calc.gap_group == gap_group(gap))].sort_values("n_sub")
    return float(np.interp(np.log(n), np.log(t.n_sub.to_numpy(float)), t.mean_power.to_numpy(float)))


def wilson(k, n, z=1.959964):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(HERE.parent / "data"))
    ap.add_argument("--results-dir", default=str(HERE.parent / "Results"),
                    help="where the Task 2 and Task 3 outputs are")
    ap.add_argument("--out-dir", default=str(HERE.parent / "Results"))
    a = ap.parse_args()
    d, r, out = Path(a.data_dir), Path(a.results_dir), Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    papers = pd.read_csv(d / "audit_merged.csv")
    cf = pd.read_csv(r / "task3_logistic_coefficients.csv")
    coefs = {p: dict(zip(g.term, g.coef)) for p, g in cf.groupby("protocol_id")}
    calc = pd.read_csv(r / "task2_calculator_table.csv")

    rows = []
    for r in papers.itertuples(index=False):
        n_raw, ws, ru = num(r.sample_size), num(r.winner_score), num(r.runner_up_score)
        reasons = []
        if r.gap_metric != "AUC":
            reasons.append(f"gap_metric={r.gap_metric}")
        for name, v in (("sample_size", n_raw), ("winner_score", ws), ("runner_up_score", ru)):
            if pd.isna(v):
                reasons.append(f"{name}_not_numeric")
        if r.protocol not in PROTO_MAP:
            reasons.append(f"protocol={r.protocol}")
        base = {"paper_id": r.paper_id, "doi": r.doi, "year": r.year, "protocol_reported": r.protocol,
                "test_comparison": r.test_comparison}
        if reasons:
            rows.append({**base, "sample_size": n_raw, "protocol": PROTO_MAP.get(r.protocol, ""),
                         "observed_gap": np.nan, "estimated_reliability": np.nan,
                         "verdict": "indeterminate", "flags": "; ".join(reasons)})
            continue
        proto = PROTO_MAP[r.protocol]
        gap = ws - ru
        flags = []
        if gap <= 0:
            flags.append("gap_not_positive")
        if gap > FIT_MAX_GAP:
            flags.append("gap_above_fit_range")
        n_used = float(n_raw)
        if n_used < 50:
            n_used = 50.0
            flags.append("n_below_50_set_to_50")
        if n_used > MAX_N[proto]:
            n_used = float(MAX_N[proto])
            flags.append("n_above_range")
        rel = float(reliability(coefs, proto, max(gap, 0.0), n_used))
        rec = {**base, "sample_size": int(n_raw) if float(n_raw).is_integer() else n_raw, "protocol": proto,
               "observed_gap": round(gap, 4), "n_used": int(n_used), "estimated_reliability": round(rel, 4),
               "verdict": "reliable" if rel >= 0.80 else "unreliable"}
        if r.protocol == "kfold":
            p = nb_power(calc, n_used, gap)
            rec["nb_power_kfold"] = round(p, 4)
            if n_used not in GRID:
                flags.append("power_interpolated")
        rec["flags"] = "; ".join(flags)
        rows.append(rec)

    m = pd.DataFrame(rows)
    for t in THRESHOLDS:
        m[f"reliable_at_{t:.2f}"] = np.where(m.verdict == "indeterminate", "", np.where(m.estimated_reliability >= t, "Y", "N"))
    cols = ["paper_id", "sample_size", "protocol", "observed_gap", "estimated_reliability", "verdict", "flags",
            "n_used", "nb_power_kfold", "reliable_at_0.70", "reliable_at_0.80", "reliable_at_0.90",
            "protocol_reported", "year", "test_comparison", "doi"]
    m = m[[c for c in cols if c in m.columns]]
    m.to_csv(out / "mapping.csv", index=False)

    mapped = m[m.verdict != "indeterminate"]
    ind = m[m.verdict == "indeterminate"]
    head = []
    for t in THRESHOLDS:
        k = int((mapped.estimated_reliability < t).sum())
        lo, hi = wilson(k, len(mapped))
        k2 = int((mapped[~mapped["flags"].str.contains("n_above_range")].estimated_reliability < t).sum())
        sub = mapped[~mapped["flags"].str.contains("n_above_range")]
        lo2, hi2 = wilson(k2, len(sub))
        head.append({"threshold": t, "mapped_papers": len(mapped), "unreliable": k,
                     "pct_unreliable": round(100 * k / len(mapped), 1),
                     "ci95_low_pct": round(100 * lo, 1), "ci95_high_pct": round(100 * hi, 1),
                     "papers_within_calculator_range": len(sub), "unreliable_within_range": k2,
                     "pct_unreliable_within_range": round(100 * k2 / len(sub), 1) if len(sub) else np.nan,
                     "ci95_low_within_range": round(100 * lo2, 1), "ci95_high_within_range": round(100 * hi2, 1)})
    pd.DataFrame(head).to_csv(out / "task4_headline.csv", index=False)

    # why papers were indeterminate (a paper can have several reasons)
    reasons = ind["flags"].str.split("; ").explode().value_counts().rename_axis("reason").reset_index(name="papers")
    reasons.to_csv(out / "task4_indeterminate_reasons.csv", index=False)

    by_proto = (mapped.groupby("protocol").agg(papers=("paper_id", "size"),
                median_reliability=("estimated_reliability", "median"),
                unreliable_at_0_80=("verdict", lambda s: int((s == "unreliable").sum()))).reset_index())
    by_proto.to_csv(out / "task4_by_protocol.csv", index=False)

    print("papers:", len(m), "| mapped:", len(mapped), "| indeterminate:", len(ind))
    print(reasons.to_string(index=False))
    print(pd.DataFrame(head).to_string(index=False))
    print(by_proto.to_string(index=False))
    print("flags:", mapped["flags"].str.split("; ").explode().replace("", np.nan).value_counts().to_dict())


if __name__ == "__main__":
    main()
