"""The lead of our one setting without the hint in the order of category codes; a description, the verdicts stand (LOG.md, rl1 and rl2).

python3 verdict_relabel.py TABLES RELABELLED.jsonl FINAL.jsonl...
"""
import json
import sys

import numpy as np
import pandas as pd
from verdict_final2 import FLOOR, K, f, line

NEW, OLD, RIVAL = "E_slow_refit_relabelled", "E_slow_refit", "C_half_refit"


def main():
    tables, new, *old = sys.argv[1:]
    d = pd.DataFrame([json.loads(row) for p in (new, *old) for row in open(p)])
    d = d[d.arm.isin([NEW, OLD, RIVAL])]
    n_cat = {r["name"]: r["n_cat"] for r in json.load(open(tables)) if r["name"] in set(d.dataset)}
    t = np.log(d.assign(loss=d.test + FLOOR * d.guess).pivot(index=K, columns="arm", values="loss"))
    cats = np.array([n_cat[n] > 0 for n in t.index.get_level_values(0)])
    if len(t) != 2 * len(n_cat) or t[[OLD, RIVAL]].isna().any(axis=None) or t.loc[cats, NEW].isna().any():
        sys.exit("not read: results missing")
    same = t[~cats & t[NEW].notna()]
    print("tables without categories, must repeat:", len(same), "cells, largest difference in log loss", float((same[NEW] - same[OLD]).abs().max()))
    t[NEW] = t[NEW].where(cats, t[OLD])
    line("as it was, all tables", t[OLD] - t[RIVAL])
    v, _ = line("relabelled, all tables", t[NEW] - t[RIVAL])
    line("as it was, tables with categories", (t[OLD] - t[RIVAL])[cats])
    line("relabelled, tables with categories", (t[NEW] - t[RIVAL])[cats])
    w, _ = line("relabelled against as it was", (t[NEW] - t[OLD])[cats])
    s = w.sort_values()
    print("lost most without the hint", s.tail(5).map(f).round(1).to_dict(), "gained most", s.head(3).map(f).round(1).to_dict())


if __name__ == "__main__":
    main()
