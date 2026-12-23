"""Read the c2 (optimiser) screen by the rules written in LOG.md before launch."""
import argparse

import analyze as A
from arms_c2 import ARMS, STEP
from verdict_c1 import compare, passes


def judge(df, arm):
    """(passed, comparisons): step rules must also beat both plain rates; clipping only acts on regression."""
    base, _, kind = arm.partition("_")
    rates = [f"{base}_lr025", f"{base}_lr10"]
    refs = [base, *(rates if kind in STEP or kind == "opt" else [])]
    keep = set(df.dataset[df.task == "regression"]) if kind == "clip" else None
    rows = {ref: compare(df, arm, ref, keep) for ref in refs}
    return all(passes(r) for r in rows.values()), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="c2 results; add b1 or c1 results to see the distance to CatBoost")
    df = A.load(ap.parse_args().paths)
    print("tables", df.dataset.nunique(), "cells", df[df.arm == "S"].groupby(["dataset", "seed"]).ngroups)
    line = lambda ref, r: f"    vs {ref:<10}{r['mean']:+7.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] better on {r['win']:.0%} of {r['n']}, seeds {r['seeds']}, worst table {r['worst']:+.1f}"
    for arm, *_ in ARMS:
        if "_" in arm:
            ok, rows = judge(df, arm)
            print(f"{'PASS' if ok else '  no'} {arm}", *[line(k, r) for k, r in rows.items()], sep="\n")
    if {"cat_default", "cat_td"} <= set(df.arm):
        df = A.race(df, "cats_race", ["cat_default", "cat_td"])
        for arm, *_ in ARMS:
            print(f"  {arm:<10}", line("cats_race", compare(df, arm, "cats_race")).strip())


if __name__ == "__main__":
    main()
