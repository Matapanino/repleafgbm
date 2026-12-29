"""Every number of docs/survival.md that comes from the ten tables, without the project's scoring code:
python guide_numbers.py results.jsonl. Means over folds and repeats per table, then over tables."""
import json
import statistics as st
import sys
from collections import defaultdict

d = defaultdict(list)
for line in open(sys.argv[1]):
    r = json.loads(line)
    for f in r["folds"]:
        d[r["arm"], r["dataset"]].append(f)
tables = sorted({t for _, t in d})


def mean(arm, table, score):
    return st.fmean(f[score] for f in d[arm, table])


def against(a, b, score="ibs"):
    return [100 * (mean(a, t, score) / mean(b, t, score) - 1) for t in tables]


rivals = "cat_tuned xgb_tuned aft_tuned sk_boost sk_forest lib_one cat_folds xgb_folds ridge_all lib_time"
for b in rivals.split():
    i, own = against("lib_folds", b), against("lib_folds", b, "ibs_own")
    c = [100 * (mean("lib_folds", t, "c") - mean(b, t, "c")) for t in tables]
    print(f"{b:10s} IBS {st.fmean(i):+.2f}% median {st.median(i):+.2f}% lower on {sum(v < 0 for v in i)}"
          f" | own curves {st.fmean(own):+.2f}% on {sum(v < 0 for v in own)}"
          f" | C {st.fmean(c):+.2f} higher on {sum(v > 0 for v in c)}")
