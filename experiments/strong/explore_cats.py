"""Exploration after the final comparison: does the gap to tuned CatBoost follow the share of categorical columns?

``python3 explore_cats.py u1.jsonl``: 50 tables of the final comparison and the 35 of u1, one setting of ours against the best of 20.
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

info = {}
for name in ("splits.json", "splits_cat.json", "dev2.json", "dev2_cat.json"):
    for r in json.load(open(name)):
        info.setdefault(r["name"], r)


def gaps(paths, ours, rival, tag):
    d = pd.DataFrame([json.loads(line) for p in paths for line in open(p)])
    if "guess" not in d:  # older records: the spread of the target from R2, equal odds for classes
        spread = d.test / np.sqrt((1 - d.test2).clip(lower=1e-12))
        odds = np.log(d.dataset.map(lambda k: max(2, info[k].get("classes") or 2)))
        d["guess"] = np.where(d.dataset.map(lambda k: info[k]["task"]) == "regression", spread, odds)
    d["loss"] = np.log(d.test + 0.01 * d.guess)
    t = d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss")
    return pd.DataFrame({"gap": (t[ours] - t[rival]).groupby(level=0).mean(), "set": tag})


def f(v):
    return round(100 * (np.exp(v) - 1), 2)


o = pd.concat([gaps(["results_final_s0.jsonl", "results_final_s1.jsonl"], "E_slow_refit", "C_half_refit", "final"),
               gaps([sys.argv[1]], "E_slow_refit", "C_tuned_slow_refit", "u1")])
o["share"] = [info[k]["n_cat"] / info[k]["d"] for k in o.index]
o["n_cat"] = [info[k]["n_cat"] for k in o.index]
o["task"] = [info[k]["task"] for k in o.index]
o["cut"] = pd.cut(o.share, [-1, 0, 0.5, 0.99, 1], labels=["none", "to half", "most", "all"])
for tag, g in [*o.groupby("set"), ("both", o)]:
    print(tag, {str(k): (len(v), "mean", f(v.gap.mean()), "median", f(v.gap.median()), "better", int((v.gap < 0).sum())) for k, v in g.groupby("cut", observed=True)},
          "| rank correlation of gap and share", round(spearmanr(g.share, g.gap)[0], 2), "p", round(spearmanr(g.share, g.gap)[1], 3))
print("tables with more than half categories:", {k: (r.set, r.task[:5], f(r.gap)) for k, r in o[o.share > 0.5].sort_values("gap").iterrows()})
o.assign(gap_percent=[f(v) for v in o.gap]).drop(columns=["gap", "cut"]).round(3).sort_values("gap_percent").to_csv(sys.argv[2]) if len(sys.argv) > 2 else None
