"""
Component C - Week 3, Tasks 3 and 4
Power for every classifier pair, with two tests, plus the first calculator.

Inputs (put them in ../data):
    reference_results_v2.csv  dataset_id, protocol_id, n_sub, replicate_id,
                              classifier_id, repeat_id, fold_id, auc
    reference_truth_v2.csv    dataset_id, classifier_id, n_sub, true_auc
                              (n_sub is a number or the word "asymptotic")

Task 3: for each of the 15 pairs, each sample size, protocols cv5 and
repcv5x10, two tests:
    ordinary   paired t-test on the fold differences d (treats them as
               independent), t(J-1)
    nb         Nadeau-Bengio corrected test
               t = mean(d) / sqrt((1/J + 1/4) * var(d)),  t(J-1)
               J = 5 for cv5, 50 for repcv5x10; var uses ddof=1
Power = share of valid replicates that are significant (p < 0.05) AND point
at the truly better classifier. Sign-error rate = share significant but
pointing at the truly worse one. Both are per valid replicate. "Truly
better" comes from truth at that sample size.

Task 4: power-vs-gap curves (one per sample size, both tests) and the table
"smallest n at which power > 0.80" for gaps 0.01, 0.02 and 0.05.

Run (from any folder):
    python task3_pair_power.py                  # uses ../data/reference_*_v2.csv
    python task3_pair_power.py results.csv truth.csv [outdir]
Split80 has one fold and gets no test.
"""
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
ALPHA = 0.05
TEST_TRAIN_RATIO = 1 / 4            # test/train ratio of five-fold CV
PROTOCOLS = {"cv5": 5, "repcv5x10": 50}   # protocol -> J
MAX_REP = {"cv5": 100, "repcv5x10": 50}   # replicates per spec
TESTS = ("ordinary", "nb")
TARGET_GAPS = (0.01, 0.02, 0.05)
POWER_TARGET = 0.80


# ---------------------------------------------------------------- tests
def ordinary_p(d):
    """Paired t-test p-value on fold differences d (two-sided)."""
    d = np.asarray(d, float)
    j = len(d)
    var = d.var(ddof=1)
    mean = d.mean()
    if var == 0:
        return 0.0 if mean != 0 else 1.0
    t = mean / np.sqrt(var / j)
    return float(2 * stats.t.sf(abs(t), j - 1))


def nb_p(d, ratio=TEST_TRAIN_RATIO):
    """Nadeau-Bengio corrected p-value (two-sided), t with J-1 df."""
    d = np.asarray(d, float)
    j = len(d)
    var = d.var(ddof=1)
    mean = d.mean()
    if var == 0:
        return 0.0 if mean != 0 else 1.0
    t = mean / np.sqrt((1 / j + ratio) * var)
    return float(2 * stats.t.sf(abs(t), j - 1))


P_FUNCS = {"ordinary": ordinary_p, "nb": nb_p}


# --------------------------------------------------------------- loading
def load(results_path, truth_path):
    res = pd.read_csv(results_path)
    need = {"protocol_id", "n_sub", "replicate_id", "classifier_id",
            "repeat_id", "fold_id", "auc"}
    missing = need - set(res.columns)
    if missing:
        raise ValueError(f"results file is missing columns: {sorted(missing)}")
    truth = pd.read_csv(truth_path, dtype={"n_sub": str})
    tru = {(str(r.n_sub).strip(), r.classifier_id): r.true_auc
           for r in truth.itertuples()}
    return res, tru


def fold_table(rep_rows, a, b, j):
    """
    Fold differences d = auc_a - auc_b for one replicate, paired on
    (repeat_id, fold_id). Rules (same as Week 2 / Group 4 rule): duplicate
    (repeat, fold) rows keep the first; missing auc dropped. Returns
    (d, ok). ok is False when fewer than J valid pairs exist, in which case
    the replicate is dropped and counted.
    """
    key = ["repeat_id", "fold_id"]
    ra = rep_rows[rep_rows.classifier_id == a].drop_duplicates(key)
    rb = rep_rows[rep_rows.classifier_id == b].drop_duplicates(key)
    m = ra.merge(rb, on=key, suffixes=("_a", "_b")).dropna(subset=["auc_a", "auc_b"])
    if len(m) != j:
        return None, False
    return (m["auc_a"] - m["auc_b"]).to_numpy(), True


# ----------------------------------------------------------------- Task 3
def pair_power_table(res, tru, classifiers=None):
    """One row per (protocol, n_sub, pair, test)."""
    if classifiers is None:
        classifiers = sorted(res.classifier_id.unique())
    pairs = list(combinations(classifiers, 2))
    out = []
    for proto, j in PROTOCOLS.items():
        sub = res[res.protocol_id == proto]
        if sub.empty:
            continue
        for n in sorted(sub.n_sub.unique()):
            sn = sub[sub.n_sub == n]
            reps = sorted(r for r in sn.replicate_id.unique() if r <= MAX_REP[proto])
            by_rep = {r: g for r, g in sn.groupby("replicate_id") if r in reps}
            for a, b in pairs:
                ta, tb = tru[(str(int(n)), a)], tru[(str(int(n)), b)]
                gap = abs(ta - tb)
                better = None if ta == tb else (a if ta > tb else b)
                # p-values and sign of mean difference per replicate
                recs = []
                dropped = 0
                for r, g in by_rep.items():
                    d, ok = fold_table(g, a, b, j)
                    if not ok:
                        dropped += 1
                        continue
                    recs.append((d.mean(), ordinary_p(d), nb_p(d)))
                for ti, test in enumerate(TESTS):
                    valid = len(recs)
                    corr = err = 0
                    for rec in recs:
                        mean, p = rec[0], rec[1 + ti]
                        if p < ALPHA and mean != 0 and better is not None:
                            obs = a if mean > 0 else b
                            corr += obs == better
                            err += obs != better
                    out.append({
                        "protocol_id": proto, "n_sub": int(n),
                        "pair": f"{a} vs {b}", "true_gap": gap,
                        "true_better": better if better else "tie",
                        "test": test, "J": j,
                        "valid_replicates": valid, "dropped_replicates": dropped,
                        "power": corr / valid if valid and better else np.nan,
                        "sign_error_rate": err / valid if valid and better else np.nan,
                    })
    return pd.DataFrame(out)


# ----------------------------------------------------------------- Task 4
def fit_power_curve(gap, power, weight):
    """
    Smooth power(gap) = Phi(b0 + b1*gap), b1 >= 0, by weighted binomial
    maximum likelihood. Used only to read the table at gaps 0.01/0.02/0.05,
    which fall between the 15 observed pair gaps. Returns (b0, b1).
    """
    gap, power, weight = map(np.asarray, (gap, power, weight))

    def nll(p):
        b0, b1 = p[0], np.exp(p[1])
        mu = np.clip(stats.norm.cdf(b0 + b1 * gap), 1e-9, 1 - 1e-9)
        return -np.sum(weight * (power * np.log(mu) + (1 - power) * np.log(1 - mu)))

    best = min((minimize(nll, x0, method="Nelder-Mead") for x0 in
                ([-1, np.log(20)], [-2, np.log(5)], [0, np.log(50)])),
               key=lambda r: r.fun)
    return best.x[0], float(np.exp(best.x[1]))


def calculator_table(tab):
    """Smallest n with fitted power > 0.80 at each target gap."""
    rows = []
    for (proto, test), g in tab.groupby(["protocol_id", "test"]):
        g = g.dropna(subset=["power"])
        fits, sizes = {}, sorted(g.n_sub.unique())
        for n in sizes:
            gn = g[g.n_sub == n]
            fits[n] = fit_power_curve(gn.true_gap, gn.power, gn.valid_replicates)
        for gap in TARGET_GAPS:
            pw = {n: float(stats.norm.cdf(b0 + b1 * gap)) for n, (b0, b1) in fits.items()}
            hit = [n for n in sizes if pw[n] > POWER_TARGET]
            rows.append({
                "protocol_id": proto, "test": test, "true_gap": gap,
                "smallest_n_power_gt_0.80": hit[0] if hit else f"> {max(sizes)}" + (" (protocol only run to 500)" if proto == "repcv5x10" else ""),
                **{f"fitted_power_n{n}": round(pw[n], 3) for n in sizes},
            })
    return pd.DataFrame(rows)


def calculator_plot(tab, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    protos = [p for p in PROTOCOLS if p in set(tab.protocol_id)]
    fig, axes = plt.subplots(len(TESTS), len(protos), figsize=(6.2 * len(protos), 9),
                             sharex=True, sharey=True, squeeze=False)
    sizes = sorted(tab.n_sub.unique())
    cmap = plt.get_cmap("viridis")
    for i, test in enumerate(TESTS):
        for k, proto in enumerate(protos):
            ax = axes[i][k]
            for si, n in enumerate(sizes):
                g = tab[(tab.protocol_id == proto) & (tab.test == test) & (tab.n_sub == n)]
                g = g.dropna(subset=["power"]).sort_values("true_gap")
                if g.empty:
                    continue
                ax.plot(g.true_gap, g.power, "o-", ms=3, lw=1.3,
                        color=cmap(si / max(1, len(sizes) - 1)), label=f"n = {n}")
            ax.axhline(POWER_TARGET, ls="--", c="grey", lw=0.8)
            for gp in TARGET_GAPS:
                ax.axvline(gp, ls=":", c="grey", lw=0.6)
            ax.set_title(f"{proto} - {'ordinary paired t' if test == 'ordinary' else 'Nadeau-Bengio'}")
            ax.set_ylim(-0.02, 1.02)
            ax.set_xlabel("true AUC gap (truth at n)")
            ax.set_ylabel("power")
            ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# -------------------------------------------------------------- disagreement
def disagreement_summary(tab):
    """Numbers for the 'where the two tests disagree' paragraph."""
    w = tab.pivot_table(index=["protocol_id", "n_sub", "pair", "true_gap"],
                        columns="test", values=["power", "sign_error_rate"]).reset_index()
    w.columns = ["_".join(c).strip("_") for c in w.columns]
    w["power_drop_nb"] = w["power_ordinary"] - w["power_nb"]
    w["sign_err_drop_nb"] = w["sign_error_rate_ordinary"] - w["sign_error_rate_nb"]
    # false-positive-like behaviour: pairs with tiny true gap
    near = w[w.true_gap < 0.01]
    lines = []
    for proto, g in w.groupby("protocol_id"):
        gn = near[near.protocol_id == proto]
        lines.append(
            f"{proto}: mean power ordinary {g.power_ordinary.mean():.3f} vs NB {g.power_nb.mean():.3f}; "
            f"mean sign-error ordinary {g.sign_error_rate_ordinary.mean():.3f} vs NB {g.sign_error_rate_nb.mean():.3f}; "
            f"for pairs with gap < 0.01 (n={len(gn)} cells) sign-error ordinary "
            f"{gn.sign_error_rate_ordinary.mean():.3f} vs NB {gn.sign_error_rate_nb.mean():.3f}; "
            f"largest power loss from the correction {g.power_drop_nb.max():.3f}")
    return w, "\n".join(lines)


# ------------------------------------------------------------------- main
def main(argv):
    rpath = Path(argv[0]) if len(argv) > 0 else DATA_DIR / "reference_results_v2.csv"
    tpath = Path(argv[1]) if len(argv) > 1 else DATA_DIR / "reference_truth_v2.csv"
    out = Path(argv[2]) if len(argv) > 2 else DATA_DIR
    out.mkdir(parents=True, exist_ok=True)
    res, tru = load(rpath, tpath)
    print("rows:", len(res), "| protocols:", sorted(res.protocol_id.unique()))

    tab = pair_power_table(res, tru)
    tab.round(4).to_csv(out / "task3_pair_power_table.csv", index=False)
    print("pair-level table:", len(tab), "rows ->", out / "task3_pair_power_table.csv")
    if tab.dropped_replicates.sum():
        print("replicates dropped for invalid/missing folds:", int(tab.dropped_replicates.sum()))
    if (tab.true_better == "tie").any():
        print("WARNING: pairs with tied truth have no power/sign-error:",
              tab[tab.true_better == "tie"][["protocol_id", "n_sub", "pair"]].drop_duplicates().values.tolist())

    cal = calculator_table(tab)
    cal.to_csv(out / "task4_calculator_table.csv", index=False)
    print("\nCalculator (smallest n with power > 0.80):")
    print(cal.iloc[:, :4].to_string(index=False))

    calculator_plot(tab, out / "task4_calculator_plot.png")
    _, text = disagreement_summary(tab)
    (out / "task3_test_disagreement_numbers.txt").write_text(text + "\n")
    print("\nTest comparison numbers:\n" + text)


if __name__ == "__main__":
    main(sys.argv[1:])
