"""Read svw once: python verdict_wide.py results_svf.jsonl results_svw.jsonl"""
import json
import sys
from collections import Counter

import pandas as pd
from arms_wide import ARMS
from verdict_final import LEVEL, TABLES, holm, p_less
from verdict_sv1 import compare
from verdict_sv3 import interval

WIDE = ["aft_wide", "xgb_wide", "forest_wide"]


def load(old, new):
    """The new run, after its ``lib_folds`` has repeated the old one, on the same units."""
    a, b = ([json.loads(line) for line in open(p)] for p in (old, new))
    units = {(r["dataset"], r["seed"]) for r in a}
    keys = [(r["dataset"], r["seed"], r["arm"]) for r in b]
    if len(set(keys)) != len(keys) or set(keys) != {(*u, arm) for u in units for arm, *_ in ARMS}:
        raise ValueError("the new run does not cover the old units and all arms exactly once")
    if any("failed" in f for r in b for f in r["folds"]):
        raise ValueError("a fit failed")
    lib = [{(r["dataset"], r["seed"], k): (f["ibs"], f["c"]) for r in x if r["arm"] == "lib_folds"
            for k, f in enumerate(r["folds"])} for x in (a, b)]
    if lib[0] != lib[1]:
        raise ValueError("lib_folds differs between the runs")
    if {u[0] for u in units} != set(TABLES):
        raise ValueError("not the ten tables")
    return pd.DataFrame([dict(f, table=r["dataset"], arm=r["arm"], sec=r["sec"])
                         for r in b for f in r["folds"]])


def read(d):
    rows = {}
    for arm in [*WIDE, "aft_folds"]:
        x = compare(d[d.arm.isin(["lib_folds", arm])], arm)
        i, c = x.dI, x.dC
        (lo, hi), (lc, hc) = interval(i), interval(c)
        rows[arm] = dict(dI=i.mean(), lo=lo, hi=hi, median=i.median(), better=(i < 0).sum(),
                         pI=p_less(i), pIworse=p_less(-i), dC=c.mean(), loC=lc, hiC=hc,
                         betterC=(c > 0).sum(), pC=p_less(-c), pCworse=p_less(c))
    t = pd.DataFrame.from_dict(rows, orient="index")
    pi, pc = t.pI.copy(), t.pC.copy()
    pi[WIDE], pc[WIDE] = holm(t.pI[WIDE]), holm(t.pC[WIDE])
    t["beats"] = ((pi < LEVEL) & (t.pCworse >= LEVEL)) | ((pc < LEVEL) & (t.pIworse >= LEVEL))
    t["worse"] = ((t.pIworse < LEVEL) & (t.pC >= LEVEL)) | ((t.pCworse < LEVEL) & (t.pI >= LEVEL))
    return t


if __name__ == "__main__":
    d = load(*sys.argv[1:])
    print(read(d).round(5).to_string())
    print((d.groupby("arm").sec.mean() / 3).round(2).to_string())
    for name, family, p in ARMS[1:]:
        cols = ["picked"] if family == "pick" else [f"picked_{k}" for k in range(4)]
        grid = p["among"]
        n = Counter(d.loc[d.arm == name, cols].to_numpy().ravel())
        for k in sorted(n):
            print(name, n[k], "x", grid[int(k)])
