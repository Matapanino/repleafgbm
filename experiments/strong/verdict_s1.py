"""Read s1 and t1 by the rules written in LOG.md before launch. ``python3 verdict_s1.py s1.jsonl [t1.jsonl]``"""
import json
import sys
from pathlib import Path

import analyze as A
import numpy as np
import pandas as pd
from scipy import stats
from verdict_i1 import with_floor

f = lambda v: float(100 * np.expm1(v))
INFO = {r["name"]: r.get("classes") or 0 for r in json.loads((Path(__file__).parent / "splits.json").read_text())}


def logs(path, base, cells):
    rows = [json.loads(line) for line in open(path)]
    bad = [(r["dataset"], r["arm"], str(r["error"])[:160]) for r in rows if r.get("error")]
    print(path, "cells", len({(r["dataset"], r["seed"]) for r in rows}), "of", cells, "errors", len(bad), bad[:4])
    d = A.load([path])
    d = with_floor(pd.concat([d, d[d.arm == base].assign(arm="S_full_node")], ignore_index=True), INFO)
    return np.log(d.pivot_table(index=["dataset", "seed"], columns="arm", values="test")), d


def line(name, x, alpha=0.05):
    """A step pays if the signed-rank test, the median and both splits agree."""
    v = x.dropna().groupby(level=0).mean()
    p, (lo, hi) = stats.wilcoxon(v).pvalue, stats.t.interval(0.95, len(v) - 1, v.mean(), stats.sem(v))
    both = all(m < 0 for m in x.groupby(level=1).mean())
    good = p < alpha and v.median() < 0 and v.mean() < 0 and both
    print(f"{'PAYS' if good else 'no':<5}{name:<58}mean {f(v.mean()):+.2f} [{f(lo):+.2f}, {f(hi):+.2f}] median {f(v.median()):+.2f} p {p:.4f} better on {(v < 0).sum()} of {len(v)}, worst {v.idxmax()} {f(v.max()):+.1f}, best {v.idxmin()} {f(v.min()):+.1f}")
    return good


def main():
    t, d = logs(sys.argv[1], "A_base", 74)
    for a, b in (("A_bag2", "A_base"), ("A_bag4", "A_base"), ("A_mix4", "A_bag4"), ("A_turn4", "A_bag4"), ("A_mixturn4", "A_turn4"), ("A_mixturn4", "A_base"), ("A_refit", "A_base"),
                 ("A_nopair", "A_base"), ("A_race", "A_base"), ("A_race", "A_bag2"), ("C_bag4", "C_base"), ("C_turn4", "C_bag4"), ("C_refit", "C_base")):
        line(f"{a} against {b}", t[a] - t[b])
    print("-- the lead: how much more we gain than CatBoost from the same treatment")
    for step in ("bag4", "turn4", "refit"):
        line(f"{step}: ours minus CatBoost's", (t[f"A_{step}"] - t.A_base) - (t[f"C_{step}"] - t.C_base))
    line("mixturn4: ours minus CatBoost's turn4", (t.A_mixturn4 - t.A_base) - (t.C_turn4 - t.C_base))
    for a, c in (("A_base", "C_base"), ("A_bag4", "C_bag4"), ("A_turn4", "C_turn4"), ("A_mixturn4", "C_turn4"), ("A_refit", "C_refit")):
        line(f"level: {a} against {c}", t[a] - t[c])
    r = d[d.arm.isin(["A_refit", "C_refit"])]
    print("refits that kept less than 95% of the rounds they were asked for:", r[r.rounds < 0.95 * r.asked][["dataset", "seed", "arm", "rounds", "asked"]].values.tolist())
    if len(sys.argv) > 2:
        t, _ = logs(sys.argv[2], "D_base", 36)
        for a in ("D_half", "D_full"):
            line(f"{a} against D_base", t[a] - t.D_base, 0.025)
            line(f"{a} against D_slow", t[a] - t.D_slow)
        line("D_slow against D_base", t.D_slow - t.D_base)
        line("D_teachers against D_base", t.D_teachers - t.D_base)


if __name__ == "__main__":
    main()
