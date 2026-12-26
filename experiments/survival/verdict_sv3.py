"""Read sv3 by the rules in LOG.md: python verdict_sv3.py results.jsonl"""
import sys

import pandas as pd
from verdict_sv1 import compare, load, passes, summary

CV, DRAW = "cv_refit", "cv_refit_placebo"  # two draws of one method
PAIRS = [  # (arm, reference)
    ("start_placebo", "start"), ("start_rotate", "start"), ("start_rotate", "ridge_rotate"), ("start", "ridge"), ("ridge_all", "ridge"), ("ridge_all", "ridge_rotate"),
    (CV, "start"), (CV, "ridge_all"), (CV, "start_rotate"), (DRAW, CV), (DRAW, "start"), (DRAW, "ridge_all"), (DRAW, "start_rotate"), ("start_rotate", CV), ("start_rotate", DRAW),
    ("refit", "start"), ("refit", CV), ("refit", DRAW), ("refit", "start_rotate"), (CV, "refit"), ("cv_refit_mean", CV), (CV, "cv_refit_mean"),
    ("cv_refit_four", CV), ("cv_refit_four", DRAW), ("cv_refit_four", "start_rotate"), ("cv_leaves4", CV), ("cv_leaves4", DRAW),
    ("start_two_heads", "start"), ("cv_two_heads", CV), ("cv_two_heads", DRAW),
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
    placebo = bool(t.loc[(DRAW, CV, "all"), "beats"])
    draws = [CV, DRAW] if placebo else [CV]

    def ask(what, arm, base):
        """Whether it holds; for both draws of the method if chance is large."""
        pairs = [(a, b) for a in (draws if arm == CV else [arm]) for b in (draws if base == CV else [base])]
        return all(bool(t.loc[(a, b, "all"), what]) for a, b in pairs)

    out = []
    if not ask("beats", CV, "start"):
        out.append("3: " + ("the library gets the mean of the fold models" if ask("beats", "start_rotate", "start") else "sv2 is not confirmed, nothing is built"))
    elif not ask("beats", CV, "ridge_all"):
        out.append("7: the trees add nothing to a linear model on every row, nothing is built for them")
    elif ask("near", CV, "start_rotate"):
        simple = ask("beats", "refit", "start") and ask("near", "refit", CV) and ask("near", "refit", "start_rotate")
        out.append("1: one model on all rows; " + ("no new code, refit_factor=1 is the advice" if simple else "the library learns the rounds by cross-fitting"))
    elif ask("beats", "start_rotate", CV) or ask("beats", "cv_refit_four", CV):
        out.append("2a: averaging is part of the gain; " + ("four models on all rows" if ask("beats", "cv_refit_four", "start_rotate") else "the library gets the mean of the fold models"))
    else:
        out.append("2b: undecided whether averaging matters; one model on all rows, because it is simpler")
    two = ask("beats", "cv_two_heads", CV) and not t.loc[("cv_two_heads", CV, ">=500"), "worse"]
    out.append("4: the second score " + ("goes on to the library" if two else "is given up"))
    out.append("5: " + ("4 leaves become the default" if ask("beats", "cv_leaves4", CV) else "8 leaves stay"))
    out.append("6: the placebo " + ("passes: everything was asked of both draws" if placebo else "does not pass"))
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
