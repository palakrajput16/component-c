"""
Component C (Group 4) - Step 4, Task 3: ordering reliability.

Most published papers use one holdout split and no statistical test, so power
does not describe them. Ordering reliability does: if two classifiers truly
differ by some gap, how often does a study of this size and design rank the
truly better one first?

1. For every classifier pair, dataset, protocol and sample size: the fraction
   of replicates in which the truly better classifier (truth at n) has the
   higher replicate AUC. Chance is 0.5.
2. Pool across datasets and group by true gap (same groups as Task 2):
       [0,0.01)  [0.01,0.02)  [0.02,0.05)  [0.05,0.10)  0.10 and above
3. Smooth it with a logistic regression per protocol:
       P(correct order) = logistic(b0 + b1*gap + b2*log(n) + b3*gap*log(n))
   fitted on replicate-level 0/1 outcomes, then checked against the table.

Input: Group 5's results, in either layout
    <results_dir>/<dataset_id>/results_<dataset_id>.csv  (Group 5's repository)
    <results_dir>/results_<dataset_id>.csv               (our Week_4/data copy)
and the matching truth_<dataset_id>.csv.

Run (from Week_4/src):
    python task3_ordering_reliability.py
    python task3_ordering_reliability.py --results-dir /path/to/CSIT332-Component-B/results
Options:
    --datasets a b c   (default: the seven datasets named in Step 4)
    --out-dir DIR      (default: ../Results)

Rules:
  - Replicate AUC = mean of that replicate's fold AUCs (1 fold for split80,
    5 for cv5, 50 for repcv5x10). Replicates: 1-100 for split80 and cv5,
    1-50 for repcv5x10.
  - Correct = replicate AUC of the truly better classifier is strictly higher.
    An exact tie in replicate AUC counts as not correct (it did not rank the
    better one first); ties are counted in the output so this can be checked.
  - A pair whose two classifiers have identical truth at n has no better
    classifier and is left out (counted).
  - A replicate missing a classifier's AUC on any fold is dropped (counted).
  - Pooled table: plain average over (dataset, pair) cells, each cell equal
    weight - the same pooling as Task 2. A pair can move between gap groups
    as n changes, because truth at n changes with n.
  - The logistic fit uses every replicate of every cell (0/1 outcome), with
    gap in AUC units and natural log of n. Fitted by Newton-Raphson (IRLS);
    standard errors from the inverse information matrix.

Only numpy, pandas and matplotlib are needed (no statsmodels).
"""
import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT_DATASETS = ["adult", "bank_marketing", "covertype", "credit_default",
                    "diabetes130", "kick", "magic_gamma"]
PROTOCOLS = ["split80", "cv5", "repcv5x10"]
N_FOLDS = {"split80": 1, "cv5": 5, "repcv5x10": 50}
MAX_REP = {"split80": 100, "cv5": 100, "repcv5x10": 50}
GAP_EDGES = [0.0, 0.01, 0.02, 0.05, 0.10, np.inf]
GAP_LABELS = ["[0,0.01)", "[0.01,0.02)", "[0.02,0.05)", "[0.05,0.10)", ">=0.10"]
SIZES = [50, 100, 200, 500, 1000, 2000]


# ---------------------------------------------------------------- loading
def find_file(results_dir, ds, kind):
    base = Path(results_dir)
    for p in (base / ds / f"{kind}_{ds}.csv", base / f"{kind}_{ds}.csv"):
        if p.exists():
            return p
    raise FileNotFoundError(f"no {kind}_{ds}.csv under {base} or {base / ds}")


def load_dataset(results_dir, ds):
    res = pd.read_csv(find_file(results_dir, ds, "results"))
    truth = pd.read_csv(find_file(results_dir, ds, "truth"))
    # truth at n only; the 'asymptotic' rows are not used (truth at n throughout)
    tru = {(int(r.n_sub), r.classifier_id): float(r.true_auc)
           for r in truth.itertuples() if str(r.n_sub).strip().isdigit()}
    return res, tru


# ---------------------------------------------------------------- step 1
def replicate_aucs(res):
    """One row per (protocol, n, replicate, classifier): mean fold AUC,
    or NaN if the replicate does not have every fold."""
    res = res[res.protocol_id.isin(PROTOCOLS)].copy()
    res = res[res.replicate_id <= res.protocol_id.map(MAX_REP)]
    g = (res.groupby(["protocol_id", "n_sub", "replicate_id", "classifier_id"])
            .agg(auc=("auc", "mean"), folds=("auc", "count")).reset_index())
    g.loc[g.folds != g.protocol_id.map(N_FOLDS), "auc"] = np.nan
    return g


def dataset_cells(results_dir, ds):
    """Per-cell reliabilities and per-replicate 0/1 outcomes for one dataset."""
    res, tru = load_dataset(results_dir, ds)
    rep = replicate_aucs(res)
    # pivot (not pivot_table) keeps only combinations that were actually run,
    # and keeps NaN where a replicate is missing folds
    wide = rep.pivot(index=["protocol_id", "n_sub", "replicate_id"],
                     columns="classifier_id", values="auc")
    classifiers = sorted(wide.columns)
    cells, outcomes = [], []
    for (proto, n), w in wide.groupby(level=["protocol_id", "n_sub"]):
        n = int(n)
        for a, b in combinations(classifiers, 2):
            ta, tb = tru[(n, a)], tru[(n, b)]
            gap = abs(ta - tb)
            if ta == tb:
                cells.append(dict(dataset_id=ds, protocol_id=proto, n_sub=n,
                                  pair=f"{a} vs {b}", true_better="tie", true_gap=0.0,
                                  valid_replicates=0, dropped_replicates=0,
                                  tied_replicates=0, reliability=np.nan))
                continue
            better, worse = (a, b) if ta > tb else (b, a)
            d = (w[better] - w[worse]).to_numpy()
            ok = ~np.isnan(d)
            d = d[ok]
            correct = (d > 0).astype(int)
            cells.append(dict(dataset_id=ds, protocol_id=proto, n_sub=n,
                              pair=f"{a} vs {b}", true_better=better, true_gap=gap,
                              valid_replicates=int(ok.sum()),
                              dropped_replicates=int((~ok).sum()),
                              tied_replicates=int((d == 0).sum()),
                              reliability=correct.mean() if len(d) else np.nan))
            outcomes.append(pd.DataFrame(dict(protocol_id=proto, n_sub=n,
                                              true_gap=gap, correct=correct)))
    return pd.DataFrame(cells), pd.concat(outcomes, ignore_index=True)


# ---------------------------------------------------------------- step 2
def pooled_table(cells):
    c = cells.dropna(subset=["reliability"]).copy()
    c["gap_group"] = pd.cut(c.true_gap, GAP_EDGES, labels=GAP_LABELS, right=False)
    t = (c.groupby(["protocol_id", "gap_group", "n_sub"], observed=False)
           .agg(mean_reliability=("reliability", "mean"),
                mean_true_gap=("true_gap", "mean"),
                n_cells=("reliability", "size")).reset_index())
    return t


# ---------------------------------------------------------------- step 3
def design(gap, n):
    gap = np.asarray(gap, float)
    ln = np.log(np.asarray(n, float))
    return np.column_stack([np.ones_like(gap), gap, ln, gap * ln])


def fit_logistic(X, y, iters=100, tol=1e-10):
    """Maximum-likelihood logistic regression by Newton-Raphson."""
    beta = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(X @ beta)))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    p = 1 / (1 + np.exp(-(X @ beta)))
    H = X.T @ (X * (p * (1 - p))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    return beta, se


def predict(beta, gap, n):
    return 1 / (1 + np.exp(-(design(gap, n) @ beta)))


def fit_all(outcomes):
    coefs, models = [], {}
    names = ["intercept", "gap", "log_n", "gap_x_log_n"]
    for proto in PROTOCOLS:
        o = outcomes[outcomes.protocol_id == proto]
        if o.empty:
            continue
        beta, se = fit_logistic(design(o.true_gap, o.n_sub), o.correct.to_numpy(float))
        models[proto] = beta
        for nm, b, s in zip(names, beta, se):
            coefs.append(dict(protocol_id=proto, term=nm, coef=b, std_error=s,
                              z=b / s, n_obs=len(o)))
    return pd.DataFrame(coefs), models


def check_fit(cells, table, models):
    """Fitted value for each table cell = mean of the fitted probabilities of
    the cells in it (so it is compared like with like)."""
    c = cells.dropna(subset=["reliability"]).copy()
    c["gap_group"] = pd.cut(c.true_gap, GAP_EDGES, labels=GAP_LABELS, right=False)
    c["fitted"] = np.nan
    for proto, beta in models.items():
        m = c.protocol_id == proto
        c.loc[m, "fitted"] = predict(beta, c.loc[m, "true_gap"], c.loc[m, "n_sub"])
    f = (c.groupby(["protocol_id", "gap_group", "n_sub"], observed=False)
           .fitted.mean().rename("fitted_reliability").reset_index())
    t = table.merge(f, on=["protocol_id", "gap_group", "n_sub"], how="left")
    t["difference"] = t.fitted_reliability - t.mean_reliability
    return t


# ---------------------------------------------------------------- output
def wide_view(t, value):
    w = t[t.n_cells > 0].pivot_table(index=["protocol_id", "gap_group"], columns="n_sub",
                                     values=value, observed=True)
    w = w.reindex(columns=[n for n in SIZES if n in w.columns])
    order = {p: i for i, p in enumerate(PROTOCOLS)}
    return w.sort_index(key=lambda s: s.map(order) if s.name == "protocol_id"
                        else s.map({g: i for i, g in enumerate(GAP_LABELS)}))


def plot(table, models, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cmap = plt.get_cmap("viridis")
    fig, axes = plt.subplots(1, len(PROTOCOLS), figsize=(15, 4.8), sharey=True)
    grid = np.geomspace(50, 2000, 100)
    for ax, proto in zip(axes, PROTOCOLS):
        t = table[(table.protocol_id == proto) & (table.n_cells > 0)]
        beta = models.get(proto)
        for gi, gg in enumerate(GAP_LABELS):
            g = t[t.gap_group == gg]
            if g.empty:
                continue
            col = cmap(gi / 4)
            ax.plot(g.n_sub, g.mean_reliability, "o", ms=5, color=col, label=f"gap {gg}")
            # fitted curve at the group's average true gap
            gbar = np.average(g.mean_true_gap, weights=g.n_cells)
            nmax = g.n_sub.max()
            gg_grid = grid[grid <= nmax]
            ax.plot(gg_grid, predict(beta, np.full_like(gg_grid, gbar), gg_grid), "-",
                    color=col, lw=1.2)
        ax.axhline(0.5, ls=":", c="grey", lw=0.8)
        ax.axhline(0.8, ls="--", c="grey", lw=0.8)
        ax.set_xscale("log")
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.set_ylim(0.4, 1.02)
        ax.set_title(proto)
        ax.set_xlabel("sample size n")
    axes[0].set_ylabel("ordering reliability")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle("Ordering reliability: pooled table (points) and logistic fit at each "
                 "group's mean true gap (lines). Dotted = chance, dashed = 0.80")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results-dir", default=str(HERE.parent / "data"))
    ap.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    ap.add_argument("--out-dir", default=str(HERE.parent / "Results"))
    a = ap.parse_args()
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    parts = [dataset_cells(a.results_dir, ds) for ds in a.datasets]
    cells = pd.concat([p[0] for p in parts], ignore_index=True)
    outcomes = pd.concat([p[1] for p in parts], ignore_index=True)

    table = pooled_table(cells)
    coefs, models = fit_all(outcomes)
    check = check_fit(cells, table, models)

    cells.to_csv(out / "task3_reliability_per_cell.csv", index=False)
    check.to_csv(out / "task3_reliability_table.csv", index=False)
    coefs.to_csv(out / "task3_logistic_coefficients.csv", index=False)
    plot(check, models, out / "task3_reliability_plot.png")

    pd.set_option("display.width", 160)
    print("Datasets:", ", ".join(a.datasets))
    print(f"Tied-truth pairs left out: {(cells.true_better == 'tie').sum()}; "
          f"dropped replicates: {int(cells.dropped_replicates.sum())}; "
          f"replicates with exactly equal AUC (counted as not correct): "
          f"{int(cells.tied_replicates.sum())}")
    print("\nOrdering reliability (pooled table):")
    print(wide_view(check, "mean_reliability").round(2))
    print("\nFitted (logistic) for the same cells:")
    print(wide_view(check, "fitted_reliability").round(2))
    print("\nLargest |fitted - table| per protocol (cells with >= 5 pairs):")
    big = check[check.n_cells >= 5]
    print(big.groupby("protocol_id").difference.apply(lambda s: s.abs().max()).round(3))
    print("\nCoefficients:")
    print(coefs.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
