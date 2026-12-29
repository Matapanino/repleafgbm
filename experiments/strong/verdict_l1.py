"""Does the round limit make the win of i2? ``python3 verdict_l1.py l1.jsonl i1.jsonl i2.jsonl``: rows of l1 replace those of the same tables."""
import sys
import json
from pathlib import Path

import analyze as A
import numpy as np
import pandas as pd
from judge import CATS, choose
from verdict_i1 import OURS, show, summary, with_floor


def t95(x):
    """95% t interval of the mean over tables, percent."""
    from scipy.stats import t
    v = x.groupby(level=0).mean().to_numpy()
    h = t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
    return [round(float(100 * np.expm1(v.mean() + s * h)), 2) for s in (-1, 1)]


def main(long, *before):
    info = {r["name"]: r["classes"] for r in json.loads((Path(__file__).parent / "dev2.json").read_text())}
    old, new = A.load(before), A.load([long])
    base = old[(old.arm == "S_full_node")]  # the floor is taken from the same model in both
    merged = pd.concat([new, old[~old.dataset.isin(new.dataset) | (old.arm == "S_full_node")]])
    names = set(new.dataset)
    print("tables with longer runs", len(names), "| cells", new.groupby(["dataset", "seed"]).ngroups, "| still at the limit", int((new.rounds >= 9900).sum()), "fits | base rows", len(base))
    for label, d in (("before", old), ("after", merged)):
        d = with_floor(d, info)
        cat = choose(d, [c for c in CATS if c in set(d.arm)])
        for ours in (OURS[:1], OURS, ["S_fn_cat"]):
            x = (choose(d, ours) - cat).dropna()
            show(f"{label}: {ours[0] if len(ours) == 1 else 'four settings'} against 20", summary(x))
            print("      95%", t95(x), "| the longer tables alone", round(summary(x[x.index.get_level_values(0).isin(names)])["mean"], 2))


if __name__ == "__main__":
    main(*sys.argv[1:])
