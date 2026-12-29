"""Write the CatBoost trial with the lowest validation loss per cell. ``python3 choose_u1.py i1.jsonl i2.jsonl``"""
import json
import sys

from arms_rivals_tuned import ARMS
from bench import resolve

T = {a: p for a, f, p in ARMS if f == "catboost"}
T.update(cat_default=T["cat_tuned#0"], cat_td=T["cat_tuned#1"])
best = {}
for path in sys.argv[1:]:
    for r in map(json.loads, open(path)):
        if r["arm"].startswith("cat") and (k := f"{r['dataset']}/{r['seed']}") and (k not in best or r["valid"] < best[k]["valid"]):
            best[k] = r
json.dump({k: resolve(T[r["arm"]], r["task"]) for k, r in sorted(best.items())}, open("chosen_catboost.json", "w"), indent=0)
print(len(best), "cells")
