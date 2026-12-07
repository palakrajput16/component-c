"""
Component C (Group 4) - Step 4, Task 2: the planning calculator.

For every classifier pair on every dataset, under cv5 and repcv5x10, with the
ordinary paired t-test and the Nadeau-Bengio corrected test: power and
sign-error rate (as in Week 3). Then all pairs are pooled across datasets and
grouped by their TRUE gap (truth at that sample size):
    [0,0.01)  [0.01,0.02)  [0.02,0.05)  [0.05,0.10)  0.10 and above
and the average power is reported at each sample size, with the smallest
sample size at which it reaches 0.80. Repeated for the low-prevalence
datasets (bank_marketing, diabetes130, kick) and for the rest.

Input: Group 5's results, in either layout
    <results_dir>/results_<dataset_id>.csv               (our Week_4/data copy, the default)
    <results_dir>/<dataset_id>/results_<dataset_id>.csv  (Group 5's repository)
and the matching truth_<dataset_id>.csv.

Run (from any folder):
    python task2_calculator.py
    python task2_calculator.py --results-dir /path/to/CSIT332-Component-B/results
Options:
    --datasets a b c   (default: the seven datasets named in Step 4)
    --out-dir DIR      (default: ../Results)
    --jobs N           processes (default: 1 per dataset, up to CPU count)

Rules (same as Week 3):
  - d = AUC(first) - AUC(second) paired on (repeat_id, fold_id); J = 5 for
    cv5, 50 for repcv5x10; cv5 uses replicates 1-100, repcv5x10 1-50.
  - ordinary: paired t on d, J-1 df. NB: t = mean(d)/sqrt((1/J+1/4)var(d)).
  - power = significant (two-sided p<0.05) AND pointing at the truly better
    classifier; sign-error = significant but pointing at the worse one; both
    over valid replicates. A pair with identical truth has no better
    classifier and is left out of the averages.
  - A replicate with fewer than J valid paired folds is dropped and counted.
  - The pooled average gives every (dataset, pair) cell at that sample size
    equal weight. A pair moves between gap groups as n changes, because
    truth at n changes with n.
  - "Reaches 0.80" means pooled mean power >= 0.80, at the smallest n.
  - repcv5x10 was only run to n=500, so beyond that the table says
    "beyond 500 (not run)" rather than "beyond 2000".
"""
import argparse
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
DEFAULT_DATASETS = ["adult", "bank_marketing", "covertype", "credit_default",
                    "diabetes130", "kick", "magic_gamma"]
LOW_PREV = ["bank_marketing", "diabetes130", "kick"]
PROTOCOLS = {"cv5": 5, "repcv5x10": 50}
MAX_REP = {"cv5": 100, "repcv5x10": 50}
TESTS = ("ordinary", "nb")
TEST_NAMES = {"ordinary": "ordinary paired t", "nb": "Nadeau-Bengio"}
ALPHA = 0.05
RATIO = 0.25
GAP_EDGES = [0.0, 0.01, 0.02, 0.05, 0.10, np.inf]
GAP_LABELS = ["[0,0.01)", "[0.01,0.02)", "[0.02,0.05)", "[0.05,0.10)", ">=0.10"]
TARGET = 0.80


def ordinary_p(d):
    d = np.asarray(d, float)
    j, var, mean = len(d), d.var(ddof=1), d.mean()
    if var == 0:
        return 0.0 if mean != 0 else 1.0
    t = mean / np.sqrt(var / j)
    return float(2 * stats.t.sf(abs(t), j - 1))


def nb_p(d, ratio=RATIO):
    d = np.asarray(d, float)
    j, var, mean = len(d), d.var(ddof=1), d.mean()
    if var == 0:
        return 0.0 if mean != 0 else 1.0
    t = mean / np.sqrt((1 / j + ratio) * var)
    return float(2 * stats.t.sf(abs(t), j - 1))


def find_file(results_dir, ds, kind):
    base = Path(results_dir)
    for p in (base / f"{kind}_{ds}.csv", base / ds / f"{kind}_{ds}.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no {kind}_{ds}.csv under {base} or {base / ds}")


def load_dataset(results_dir, ds):
    res = pd.read_csv(find_file(results_dir, ds, "results"))
    need = {"protocol_id", "n_sub", "replicate_id", "classifier_id",
            "repeat_id", "fold_id", "auc"}
    if need - set(res.columns):
        raise ValueError(f"{ds}: results file missing {sorted(need - set(res.columns))}")
    truth = pd.read_csv(find_file(results_dir, ds, "truth"), dtype={"n_sub": str})
    tru = {(str(r.n_sub).strip(), r.classifier_id): r.true_auc for r in truth.itertuples()}
    return res, tru


def fold_diffs(g, a, b, j):
    """Fold differences for one replicate; (None, False) if not J valid pairs."""
    key = ["repeat_id", "fold_id"]
    ra = g[g.classifier_id == a].drop_duplicates(key)
    rb = g[g.classifier_id == b].drop_duplicates(key)
    m = ra.merge(rb, on=key, suffixes=("_a", "_b")).dropna(subset=["auc_a", "auc_b"])
    if len(m) != j:
        return None, False
    return (m["auc_a"] - m["auc_b"]).to_numpy(), True


def dataset_pair_power(results_dir, ds):
    res, tru = load_dataset(results_dir, ds)
    classifiers = sorted(res.classifier_id.unique())
    pairs = list(combinations(classifiers, 2))
    out = []
    for proto, j in PROTOCOLS.items():
        sub = res[res.protocol_id == proto]
        for n in sorted(sub.n_sub.unique()):
            sn = sub[sub.n_sub == n]
            by_rep = {r: g for r, g in sn.groupby("replicate_id") if r <= MAX_REP[proto]}
            for a, b in pairs:
                ta, tb = tru[(str(int(n)), a)], tru[(str(int(n)), b)]
                better = None if ta == tb else (a if ta > tb else b)
                recs, dropped = [], 0
                for g in by_rep.values():
                    d, ok = fold_diffs(g, a, b, j)
                    if not ok:
                        dropped += 1
                        continue
                    recs.append((d.mean(), ordinary_p(d), nb_p(d)))
                for ti, test in enumerate(TESTS):
                    corr = err = 0
                    for rec in recs:
                        if rec[1 + ti] < ALPHA and rec[0] != 0 and better:
                            obs = a if rec[0] > 0 else b
                            corr += obs == better
                            err += obs != better
                    v = len(recs)
                    out.append({
                        "dataset_id": ds, "protocol_id": proto, "n_sub": int(n),
                        "pair": f"{a} vs {b}", "true_gap": abs(ta - tb),
                        "true_better": better or "tie", "test": test,
                        "valid_replicates": v, "dropped_replicates": dropped,
                        "power": corr / v if v and better else np.nan,
                        "sign_error_rate": err / v if v and better else np.nan})
    return pd.DataFrame(out)


def pool(pairs, datasets, label):
    p = pairs[pairs.dataset_id.isin(datasets)].dropna(subset=["power"]).copy()
    p["gap_group"] = pd.cut(p.true_gap, GAP_EDGES, labels=GAP_LABELS, right=False)
    t = (p.groupby(["protocol_id", "test", "gap_group", "n_sub"], observed=False)
           .agg(mean_power=("power", "mean"), mean_sign_error=("sign_error_rate", "mean"),
                n_cells=("power", "size")).reset_index())
    t.insert(0, "datasets", label)
    return t


def smallest_n(tab):
    rows = []
    for (ds, proto, test, gg), g in tab.groupby(["datasets", "protocol_id", "test", "gap_group"], observed=False):
        g = g.sort_values("n_sub")
        hit = g[(g.mean_power >= TARGET)]
        top = int(g[g.n_cells > 0].n_sub.max()) if (g.n_cells > 0).any() else None
        if (g.n_cells > 0).sum() == 0:
            res = "no pairs in this gap group"
        elif len(hit):
            res = int(hit.n_sub.iloc[0])
        else:
            res = "beyond 2000" if proto == "cv5" else "beyond 500 (not run)"
        rows.append({"datasets": ds, "protocol_id": proto, "test": test, "gap_group": gg,
                     "smallest_n_power_ge_0.80": res,
                     "best_mean_power": round(float(g.mean_power.max()), 3) if g.mean_power.notna().any() else np.nan,
                     "sizes_with_pairs": int((g.n_cells > 0).sum())})
    return pd.DataFrame(rows)


def plot(tab, label, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = tab[tab.datasets == label]
    protos = list(PROTOCOLS)
    fig, axes = plt.subplots(len(TESTS), len(protos), figsize=(11, 8), sharey=True, squeeze=False)
    cmap = plt.get_cmap("viridis")
    for i, test in enumerate(TESTS):
        for k, proto in enumerate(protos):
            ax = axes[i][k]
            for gi, gg in enumerate(GAP_LABELS):
                g = t[(t.protocol_id == proto) & (t.test == test) & (t.gap_group == gg) & (t.n_cells > 0)]
                if g.empty:
                    continue
                ax.plot(g.n_sub, g.mean_power, "o-", ms=4, color=cmap(gi / 4), label=f"gap {gg}")
            ax.axhline(TARGET, ls="--", c="grey", lw=0.8)
            ax.set_xscale("log")
            ax.set_xticks([50, 100, 200, 500, 1000, 2000])
            ax.set_xticklabels(["50", "100", "200", "500", "1000", "2000"])
            ax.set_ylim(-0.02, 1.02)
            ax.set_title(f"{proto} - {TEST_NAMES[test]}")
            ax.set_xlabel("sample size n")
            ax.set_ylabel("average power")
            ax.legend(fontsize=7, loc="best")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default=str(HERE.parent / "data"))
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--out-dir", default=str(HERE.parent / "Results"))
    ap.add_argument("--jobs", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    from joblib import Parallel, delayed
    jobs = a.jobs or min(len(a.datasets), os.cpu_count() or 1)
    parts = Parallel(n_jobs=jobs)(delayed(dataset_pair_power)(a.results_dir, d) for d in a.datasets)
    pairs = pd.concat(parts, ignore_index=True)
    pairs.round(5).to_csv(out / "task2_pair_power_all_datasets.csv", index=False)
    print("datasets:", a.datasets)
    print("pair-level rows:", len(pairs), "| dropped replicates:", int(pairs.dropped_replicates.sum()),
          "| tied-truth cells:", int(((pairs.true_better == "tie") & (pairs.test == "nb")).sum()))

    rest = [d for d in a.datasets if d not in LOW_PREV]
    low = [d for d in a.datasets if d in LOW_PREV]
    groups = [("all datasets", a.datasets), ("low prevalence (" + ", ".join(low) + ")", low),
              ("rest (" + ", ".join(rest) + ")", rest)]
    tab = pd.concat([pool(pairs, ds, lab) for lab, ds in groups if ds], ignore_index=True)
    tab["mean_power"] = tab.mean_power.round(4)
    tab["mean_sign_error"] = tab.mean_sign_error.round(4)
    tab.to_csv(out / "task2_calculator_table.csv", index=False)
    sm = smallest_n(tab)
    sm.to_csv(out / "task2_smallest_n.csv", index=False)
    labels = list(tab.datasets.unique())
    plot(tab, labels[0], out / "task2_power_plot_overall.png",
         f"Average power by true-gap group: all datasets ({len(a.datasets)})")
    if len(labels) > 2:
        plot(tab, labels[1], out / "task2_power_plot_low_prevalence.png", f"Average power: {labels[1]}")
        plot(tab, labels[2], out / "task2_power_plot_rest.png", f"Average power: {labels[2]}")
    print("\nSmallest n with pooled power >= 0.80 (cv5):")
    w = sm[sm.protocol_id == "cv5"].pivot_table(index=["datasets", "gap_group"], columns="test",
            values="smallest_n_power_ge_0.80", aggfunc="first", observed=True)
    print(w.to_string())


if __name__ == "__main__":
    main()
