"""Read the d1 (bending trees) screen by the rules written in LOG.md before launch."""
import argparse

import analyze as A
from verdict_c1 import compare, passes

REFS = {"S_soft1": ["S"], "S_soft3": ["S"], "S_tune3": ["S"], "S_tune8": ["S"], "S_auto": ["S"], "C_soft3": ["C"], "C_auto": ["C"], "sym_auto": ["sym"], "D4_auto": ["D4"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="d1 results; add b1 or b2 results to see the distance to CatBoost")
    df = A.load(ap.parse_args().paths)
    print("tables", df.dataset.nunique(), "cells", df[df.arm == "S"].groupby(["dataset", "seed"]).ngroups)
    line = lambda ref, r: f"    vs {ref:<10}{r['mean']:+7.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] better on {r['win']:.0%} of {r['n']}, seeds {r['seeds']}, worst table {r['worst']:+.1f}"
    regression = set(df.dataset[df.task == "regression"])
    for arm, refs in REFS.items():
        for ref in refs:
            r = compare(df, arm, ref)
            print(f"{'PASS' if passes(r) else '  no'} {arm}", line(ref, r), sep="\n")
            for name, keep in (("regression", regression), ("classes", set(df.dataset) - regression)):
                print(line(name, compare(df, arm, ref, keep)))
    if {"cat_default", "cat_td"} <= set(df.arm):
        df = A.race(df, "cats_race", ["cat_default", "cat_td"])
        for arm in ("S", "C", "sym", "D4", *REFS):
            print(f"  {arm:<10}", line("cats_race", compare(df, arm, "cats_race")).strip())


if __name__ == "__main__":
    main()
