"""Exploration AFTER the verdict on the final comparison. Nothing here changes the verdict."""
import json

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

pd.set_option("display.width", 230)
d = pd.DataFrame([json.loads(line) for s in (0, 1) for line in open(f"results_final_s{s}.jsonl")])
info = pd.DataFrame([r for r in json.load(open("splits.json")) if r["role"] == "holdout"]).set_index("name")
d["loss"] = d.test + 0.01 * d.guess
t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss"))
raw = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))


def f(v):
    return 100 * (np.exp(v) - 1)


def cols(name, x):
    u = f(x).unstack().round(1)
    u.columns = [f"{name}_s{c}" for c in u.columns]
    return u


ours, rival = "E_slow_refit", "C_half_refit"
o = pd.concat([cols("final", t[ours] - t[rival]), cols("raw", raw[ours] - raw[rival]), cols("norefit", t.E_slow - t.C_half)], axis=1)
g = d[d.arm == rival].groupby("dataset")[["test", "guess"]].mean()
o["level"] = (g.test / g.guess).round(3)
o = o.join(info[["task", "n", "d", "n_cat", "classes"]])
o["m"] = f((t[ours] - t[rival]).groupby(level=0).mean()).round(1)
o = o.sort_values("m")
print(o.tail(13).to_string(), "\n", o.head(6).to_string(header=False))
h = pd.DataFrame(map(json.loads, open("results_h1.jsonl")))
h["base"] = h.arm.str.split("#").str[0]
e = d[(d.arm == "E_base") & (d.seed == 0)].set_index("dataset")
print("one setting against one setting, split 0, 3000 rounds")
for a in ("cat_tuned#0", "cat_tuned#1", "lgb_tuned#0", "lgb_tuned#1", "xgb_tuned#0", "xgb_tuned#1"):
    q = h[h.arm == a].set_index("dataset").reindex(e.index)
    if len(q) and q.test.notna().all():
        w = np.log(e.loss) - np.log(q.test + 0.01 * e.guess)
        print(f"  E_base against {a}: mean {f(w.mean()):+.2f} median {f(w.median()):+.2f} better on {(w < 0).sum()} of {len(w)}, p {wilcoxon(w).pvalue:.4f}")
