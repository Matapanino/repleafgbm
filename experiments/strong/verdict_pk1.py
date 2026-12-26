"""Read pk1 next to u1, once, by the rules written in LOG.md before launch: ``python3 verdict_pk1.py pk1.jsonl u1.jsonl``"""
import json
import sys

import numpy as np
import pandas as pd
from arms_pk1 import ARMS, ORDER
from scipy import stats

K, FLOOR, SPLITS, RECIPE, RIVAL = ["dataset", "seed"], 0.01, (3, 4, 16, 17), "E_slow_refit", "C_tuned_slow_refit"


def f(v):
    return float(100 * np.expm1(v))


def line(name, x):
    v = x.groupby(level=0).mean()
    lo, hi = stats.t.interval(0.95, len(v) - 1, v.mean(), stats.sem(v))
    p, each = (stats.wilcoxon(v).pvalue if (v != 0).any() else 1.0), x.groupby(level=1).mean()
    print(f"{name:<50} n {len(v)} mean {f(v.mean()):+.2f} [{f(lo):+.2f}, {f(hi):+.2f}] median {f(v.median()):+.2f} p {p:.4f} better {(v < 0).sum()} worse {(v > 0).sum()} splits {[round(f(m), 2) for m in each]}")
    return v, bool(p < 0.05 and v.mean() < 0 and v.median() < 0 and (each < 0).all())


def main():
    new, old = (pd.DataFrame(map(json.loads, open(p))) for p in sys.argv[1:3])
    bad = new[new.error.notna()] if "error" in new else new[:0]
    if len(bad) or len(new.drop_duplicates(K)) != 140 or len(new) != 140 * len(ARMS) or set(new.seed) != set(SPLITS):
        sys.exit(f"not read: {len(bad)} failed fits, {len(new)} of {140 * len(ARMS)} rows")
    for a, b in ((RECIPE, RECIPE), ("P_base", "E_base")):
        m = new[new.arm == a].merge(old[old.arm == b], on=K)
        print(a, "repeats u1 in", int(np.isclose(m.test_x, m.test_y, rtol=1e-6).sum()), "of", len(m), "cells")
    guess = new.groupby(K).guess.first()
    log = lambda d: np.log(d.pivot_table(index=K, columns="arm", values="test").add(FLOOR * guess, axis=0).dropna(how="all"))  # noqa: E731
    t, u = log(new), log(old)
    u = u[u.index.isin(t.index)]
    print("== THE QUESTION: does the choice among eight help, all four splits")
    v, passed = line("P8_slow_refit against the recipe", t.P8_slow_refit - t[RECIPE])
    gain = f(v.mean())
    print("RESULT:", "the choice enters the recipe" if passed else "no gain shown", "|",
          "a new final comparison is worth its price" if passed and gain <= -1.5 else "the line of shapes ends here" if gain > -0.5 else "no new final comparison for this alone")
    s = v.sort_values()
    print("without the three best and three worst", round(f(s[3:-3].mean()), 2), "best", s.head(5).map(f).round(1).to_dict(), "worst", s.tail(5).map(f).round(1).to_dict())
    print("== only descriptive")
    line("P4_slow_refit against the recipe", t.P4_slow_refit - t[RECIPE])
    for a in ("P8_slow_refit", "P4_slow_refit", RECIPE):
        line(f"{a} against the best of 20 CatBoost, 3 and 4", (t[a] - u[RIVAL]).dropna())
    singles = [f"P_{n}" for n in ORDER]
    line("perfect choice of eight, before half rate and refit", t[singles].min(axis=1) - t.P_base)
    print("chosen", new[new.arm == "P8_slow_refit"].trial.map(dict(enumerate(ORDER))).value_counts().to_dict())
    print("hours", (new.groupby("arm").sec.sum() / 3600).round(2).to_dict())


if __name__ == "__main__":
    main()
