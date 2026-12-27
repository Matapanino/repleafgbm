"""The library before and after the repair of integer categories; a description after the fact, not a verdict: ``python3 read_libfix.py``"""
import json
import sys

import pandas as pd
from verdict_final2 import OURS, RIVAL, f, line, read

LIB, KEY = "N_full_slow_refit", ["dataset", "seed"]


def rows(*files):
    return pd.DataFrame([json.loads(row) for p in files for row in open(p)])


if __name__ == "__main__":
    old, new = rows("results_final2_lib_s0.jsonl"), rows("results_libfix_s0.jsonl")
    rest = rows("results_final2_ours_s0.jsonl", *(f"results_final2_cat_s{i}.jsonl" for i in range(3)))
    if len(new) != 84 or new.duplicated(KEY).any() or ("error" in new and new.error.notna().any()):
        sys.exit("not read: incomplete")
    both = old.merge(new, on=KEY, suffixes=("_old", "_new"), validate="one_to_one")
    acted = {r["name"] for r in json.load(open("dev3_final.json")) if r["role"] == "dev" and r["n_cat"] > 0 and r["nan"] > 0}
    both["acted"] = both.dataset.isin(acted)
    both["same"] = (both.test_old == both.test_new) & (both.valid_old == both.valid_new) & (both.rounds_old == both.rounds_new)
    print("cells", len(both), "| identical where the defect could not act:", f"{both[~both.acted].same.sum()} of {(~both.acted).sum()}",
          "| identical where it could:", f"{both[both.acted].same.sum()} of {both.acted.sum()}")
    if not both[~both.acted].same.all():
        sys.exit("the controls moved: old and new cannot be compared")
    keep = old[~old.set_index(KEY).index.isin(new.set_index(KEY).index)]
    names = {LIB, RIVAL, OURS, "E_slow_refit", "C_best"}
    for title, lib in (("before", old), ("after the repair", pd.concat([keep, new]))):
        d = pd.concat([rest, lib])
        info, t = read(json.load(open("dev3_final.json")), d[d.arm.isin(names)], names)
        print("==", title)
        for b in (RIVAL, "E_slow_refit", OURS, "C_best"):
            v, _ = line(f"{LIB} against {b}", t[LIB] - t[b])
            if b in (RIVAL, "E_slow_refit"):
                g = pd.Series(v.index.isin(acted), v.index).map({True: "could act", False: "could not"})
                print("  ", {k: (len(q), round(f(q.mean()), 2), round(f(q.median()), 2), int((q < 0).sum())) for k, q in v.groupby(g)})
            if b == RIVAL:
                last = v
        print("   worst against", RIVAL, {k: round(f(x), 1) for k, x in last.sort_values().tail(6)[::-1].items()})
