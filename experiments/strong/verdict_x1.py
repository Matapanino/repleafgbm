"""Read x1 and x2 by the rules written in LOG.md before launch. ``python3 verdict_x1.py x1.jsonl x2.jsonl``"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import verdict_s1 as V

HERE, FLOOR = Path(__file__).parent, 0.01


def main():
    info = pd.DataFrame([r for m in ("cls_dev.json", "cls_dev2.json") for r in json.loads((HERE / m).read_text())]).set_index("name")
    d = pd.concat([pd.DataFrame(map(json.loads, open(p))) for p in sys.argv[1:]])
    bad = d[d.error.notna()] if "error" in d else d[:0]
    print("tables", d.dataset.nunique(), "of", len(info), "cells", d.groupby(["dataset", "seed"]).ngroups, "errors", len(bad), bad[["dataset", "seed", "arm", "error"]].values.tolist()[:4] if len(bad) else "")
    d["loss"] = d.test + FLOOR * d.guess
    t = np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="loss"))
    t.index = pd.MultiIndex.from_arrays([t.index.get_level_values(0), t.groupby(level=0).cumcount()])  # first and second split of a table
    numeric = t.index.get_level_values(0).map(lambda k: info.d[k] > info.n_cat[k]).to_numpy(bool)
    t = t[numeric]  # without a numeric column all arms are the same constant leaves
    print("== THE QUESTION")
    good = V.line("shipped_level against shipped", t.shipped_level - t.shipped)
    print("RESULT:", "the shrunken level is proposed as the default for the log loss" if good else "the default stays")
    print("== only descriptive")
    for a, b in (("adaptive_level", "adaptive"), ("adaptive", "shipped"), ("constant", "shipped"), ("constant", "shipped_level"), ("adaptive_level", "shipped_level")):
        V.line(f"{a} against {b}", t[a] - t[b])
    for task in ("binary", "multiclass"):
        rows = t.index.get_level_values(0).map(lambda k: info.task[k] == task).to_numpy(bool)
        V.line(f"{task}: shipped_level against shipped", (t.shipped_level - t.shipped)[rows])


if __name__ == "__main__":
    main()
