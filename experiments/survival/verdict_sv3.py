"""Read sv3 by the rules in LOG.md: python verdict_sv3.py results.jsonl"""
import sys

import pandas as pd
from verdict_sv1 import compare, load, passes, summary

PAIRS = [  # (arm, reference)
    ("start_placebo", "start"), ("start_rotate", "start"), ("start_rotate", "ridge_rotate"), ("refit", "start"), ("cv_refit", "start"), ("cv_refit", "ridge_all"), ("cv_refit", "start_rotate"),
    ("refit", "cv_refit"), ("cv_refit", "refit"), ("cv_refit_mean", "cv_refit"), ("cv_refit", "cv_refit_mean"), ("cv_refit_placebo", "cv_refit"), ("cv_refit_four", "start_rotate"),
    ("cv_refit_four", "cv_refit"), ("cv_leaves4", "cv_refit"), ("cv_leaves4", "cv_refit_placebo"), ("start_two_heads", "start"), ("cv_two_heads", "cv_refit"), ("cv_two_heads", "cv_refit_placebo"),
    ("ridge_all", "ridge"), ("ridge_all", "ridge_rotate"), ("start", "ridge"),
]
NEAR_I, NEAR_C = 0.2, -0.15  # set by hand before the run


def interval(x, seed=0, n=4000):
    import numpy as np

    v = x.to_numpy()
    return np.percentile(v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])


def read(d):
    events, rows = d.groupby("table").events.first(), []
    for arm, base in PAIRS:
        x = compare(d[d.arm.isin([arm, base])], base)
        few = x.index.get_level_values(1).map(events) < 500
        for name, part, level in (("all", x, 0.025), ("<500", x[few], 0.005), (">=500", x[~few], 0.005)):
            s = summary(part)
            low, high = interval(part.dC)
            r = s.iloc[0]
            rows.append(dict(arm=arm, base=base, tables=name, n=len(part), dI=r.dI, lo=r.lo, hi=r.hi, median=r["median"], better=r.better, pI=r.pI, pIworse=r.pIworse, dC=r.dC, loC=low, hiC=high, pC=r.pC,
                             pCworse=r.pCworse, dS=r.dS, worst=part.dI.max(), beats=bool(passes(s, level).iloc[0]), near=bool(r.hi < NEAR_I and low > NEAR_C),
                             worse=bool(r.pIworse < 0.025 or r.pCworse < 0.025)))
    return pd.DataFrame(rows).set_index(["arm", "base", "tables"])


def decide(t):
    """The branches of LOG.md, from the table of ``read``."""
    def beats(a, b, g="all"):
        return bool(t.loc[(a, b, g), "beats"])

    def near(a, b):
        return bool(t.loc[(a, b, "all"), "near"])

    out, placebo = [], beats("cv_refit_placebo", "cv_refit")
    if beats("cv_refit", "start") and beats("cv_refit", "ridge_all") and near("cv_refit", "start_rotate"):
        out.append("1: one model on all rows; " + ("no new code, refit_factor=1 is the advice" if near("refit", "cv_refit") else "the library learns the rounds by cross-fitting"))
    elif beats("cv_refit", "start") and not near("cv_refit", "start_rotate"):
        out.append("2: averaging is part of the gain; " + ("one model on all rows, four times" if beats("cv_refit_four", "start_rotate") else "the library gets the mean of the fold models"))
    elif not beats("cv_refit", "start"):
        out.append("3: " + ("the library gets the mean of the fold models" if beats("start_rotate", "start") else "sv2 is not confirmed, nothing is built"))
    else:
        out.append("cv_refit is no better than the linear model on all rows: nothing is built for the trees")
    two = beats("cv_two_heads", "cv_refit") and not t.loc[("cv_two_heads", "cv_refit", ">=500"), "worse"] and (not placebo or beats("cv_two_heads", "cv_refit_placebo"))
    out.append("4: the second score " + ("goes on to the library" if two else "is given up"))
    four = beats("cv_leaves4", "cv_refit") and (not placebo or beats("cv_leaves4", "cv_refit_placebo"))
    out.append("5: " + ("4 leaves become the default" if four else "8 leaves stay"))
    out.append("6: the placebo " + ("passes: every accepted arm has to beat it too" if placebo else "does not pass"))
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 200)
    d = load(sys.argv[1:])
    f = d[d.failed].groupby(["arm", "table"]).size()
    print("failed fits:", {f"{a} on {t}": int(n) for (a, t), n in f.items()}, "of", len(d))
    t = read(d)
    small = {k: 4 for k in ("pI", "pIworse", "pC", "pCworse")}
    print(t.round({**{k: 2 for k in t.columns if t[k].dtype == float}, **small}).to_string())
    print("\ntables where cv_refit is worse than start by more than 2 in dI:", compare(d[d.arm.isin(["cv_refit", "start"])], "start").dI.loc[lambda v: v > 2].round(1).to_dict())
    k = d[d.arm.isin(["cv_refit", "refit", "cv_refit_mean", "start"])]
    print("\nrounds, slope of the repair, share without trees\n", k.assign(none=k.rounds == 0).groupby("arm")[["rounds", "slope", "none"]].mean().round(2).to_string())
    print("\n" + "\n".join(decide(t)))
