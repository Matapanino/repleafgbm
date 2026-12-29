"""Read n1 (new splits of the development tables) and n2 (second table set) by the rules in LOG.md: ``python3 verdict_n1.py n1.jsonl n2.jsonl i1.jsonl i2.jsonl``."""
import json
import sys
from pathlib import Path

import analyze as A
import numpy as np
import pandas as pd
from judge import CATS, choose
from verdict_i1 import show, summary, with_floor
from verdict_k1 import harms, wins

PAIRS = [("N_two", "N_base"), ("N_slow", "N_base"), ("N_both", "N_base"), ("N_keep", "N_base"), ("N_keep_both", "N_both")]


def floored(df, manifest):
    info = {r["name"]: r.get("classes") or 0 for r in json.loads((Path(__file__).parent / manifest).read_text())}
    return with_floor(pd.concat([df[df.arm != "S_full_node"], df[df.arm == "N_base"].assign(arm="S_full_node")]), info)


def read(df, arm, ref, drop=()):
    t = np.log(df.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
    same = df[(df.arm == arm) & (df["copied"] == True)] if "copied" in df else df[:0]  # noqa: E712
    x = (t[arm] - t[ref]).dropna()
    return summary(x[~x.index.isin(list(zip(same.dataset, same.seed))) & ~x.index.get_level_values(0).isin(drop)])


def main():
    new, second, *rivals = sys.argv[1:]
    a, b = floored(A.load([new]), "splits.json"), floored(A.load([second, *rivals]), "dev2.json")
    out = {}
    for arm, ref in PAIRS:
        out[arm] = r, q = read(a, arm, ref), read(b, arm, ref, ("NATICUSdroid",) if arm == "N_two" else ())  # that table gave the idea
        show(f"{arm} against {ref}, new splits", r)
        show("  second table set", q)
    enters = {x: wins(out[x][0]) and out[x][1]["mean"] < 0 for x in ("N_two", "N_slow")}
    keep = all(q["mean"] < 0 for q in out["N_keep"]) and not any(map(harms, out["N_keep"]))
    print("enter the recipe:", enters, "| corrections:", keep)
    w = A.load([second, *rivals]).pivot_table(index=["dataset", "seed"], columns="arm", values="test")
    if "S_fn_cat" in w:
        print("base equals S_fn_cat of i1 in", int((w.S_fn_cat == w.N_base).sum()), "of", len(w))
    if all(c in w for c in CATS):
        t = np.log(b.pivot_table(index=["dataset", "seed"], columns="arm", values="test"))
        for arm in ("N_base", "N_both", "N_keep_both"):
            show(f"{arm} against 20 CatBoost trials", summary((t[arm] - choose(b, CATS)).dropna()))


if __name__ == "__main__":
    main()
