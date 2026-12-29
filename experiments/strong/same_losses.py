"""First check of df1t: the losses of two runs of the same arms, times left out. python3 same_losses.py OLD NEW"""
import json
import sys
from math import log

old, new = ({(r["dataset"], r["seed"], r["arm"]): r for r in map(json.loads, open(p))} for p in sys.argv[1:3])
print("cells and arms", len(old), len(new), "same keys", old.keys() == new.keys())
for arm in sorted({k[2] for k in new}):
    d = [abs(log(new[k]["test"] + 0.01 * new[k]["guess"]) - log(old[k]["test"] + 0.01 * old[k]["guess"])) for k in new if k[2] == arm]
    print(f"{arm:12} largest difference {max(d):.3g}  rounds differ in {sum(new[k]['rounds'] != old[k]['rounds'] for k in new if k[2] == arm)} of {len(d)}")
