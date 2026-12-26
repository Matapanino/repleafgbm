"""Read sv3 by the rules in LOG.md: python verdict_sv3.py results.jsonl"""
import sys

import pandas as pd
from verdict_sv1 import compare, load, passes, summary

CV, DRAW = "cv_refit", "cv_refit_placebo"  # two draws of one method
PAIRS = [  # (arm, reference)
    ("start_placebo", "start"), ("start_rotate", "start"), ("start_rotate", "ridge_all"), ("start_rotate", "ridge_rotate"), ("start", "ridge"), ("ridge_all", "ridge"), ("ridge_all", "ridge_rotate"),
    (CV, "start"), (CV, "ridge_all"), (CV, "start_rotate"), (CV, DRAW), (DRAW, CV), (DRAW, "start"), (DRAW, "ridge_all"), (DRAW, "start_rotate"), ("start_rotate", CV), ("start_rotate", DRAW),
    ("refit", "start"), ("refit", "ridge_all"), ("refit", CV), ("refit", DRAW), ("refit", "start_rotate"), (CV, "refit"), ("cv_refit_mean", CV), ("cv_refit_mean", DRAW), (CV, "cv_refit_mean"),
    ("cv_refit_four", CV), ("cv_refit_four", DRAW), ("cv_refit_four", "start_rotate"), ("cv_leaves4", "start"), ("cv_leaves4", "ridge_all"), ("cv_leaves4", CV), ("cv_leaves4", DRAW),
    ("start_two_heads", "start"), ("cv_two_heads", "start"), ("cv_two_heads", "ridge_all"), ("cv_two_heads", CV), ("cv_two_heads", DRAW),
]
NEAR_I, NEAR_C = 0.2, -0.15  # set by hand before the run


def interval(x, seed=0, n=4000):
    import numpy as np

    v = x.to_numpy()
    return np.percentile(v[np.random.default_rng(seed).integers(0, len(v), (n, len(v)))].mean(1), [2.5, 97.5])


def read(d, pairs=PAIRS):
    events, rows = d.groupby("table").events.first(), []
    for arm, base in pairs:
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
    chance = bool(t.loc[(DRAW, CV, "all"), "beats"] or t.loc[(CV, DRAW, "all"), "beats"])
    draws = [CV, DRAW] if chance else [CV]

    def each(what, arm, base, group="all"):
        """The answers of all pairs that count: both draws of the method if chance is large."""
        return [bool(t.loc[(a, b, group), what]) for a in (draws if arm == CV else [arm]) for b in (draws if base == CV else [base])]

    beats, near = lambda a, b: all(each("beats", a, b)), lambda a, b: all(each("near", a, b))  # noqa: E731
    good = lambda a: beats(a, "start") and beats(a, "ridge_all")  # noqa: E731
    one, mean, rotate = "one model on all rows", "the mean of the fold models", "start_rotate"
    if good(CV) and near(CV, rotate):
        n, build = "1", one
    elif good(CV) and good(rotate):
        n, build = (("2a", "four models on all rows") if beats("cv_refit_four", CV) and beats("cv_refit_four", rotate) else ("2b", mean) if beats(rotate, CV) else ("2c", one + " (undecided)"))
    elif good(CV) or good(rotate):
        n, build = "3", one if good(CV) else mean
    else:
        n, build = "4", "nothing is built: " + ("the trees add nothing to a linear model on every row" if beats(rotate, "start") else "sv2 is not confirmed")
    out = [f"{n}: {build}"]
    if build.startswith(one):
        simple = good("refit") and near("refit", CV) and near("refit", rotate)
        out.append("5: " + ("no new code, refit_factor=1 is the advice" if simple else "the library learns the rounds by cross-fitting")
                   + (", but look at the rule for the rounds first: the mean beats the pooled one" if beats("cv_refit_mean", CV) else ""))
    two = good("cv_two_heads") and beats("cv_two_heads", CV) and not any(each("worse", "cv_two_heads", CV, ">=500"))
    out.append("6: the second score " + ("goes on to the library" if two else "is given up"))
    out.append("7: " + ("4 leaves become the default" if good("cv_leaves4") and beats("cv_leaves4", CV) else "8 leaves stay"))
    out.append("8: chance " + ("is large: everything was asked of both draws" if chance else "is small: the two draws do not beat each other"))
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
