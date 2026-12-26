"""Read the e1 (straight lines, generative start) screen by the rules written in LOG.md before launch."""
import argparse
import json
from pathlib import Path

import analyze as A
from verdict_c1 import compare, passes

REFS = {"S_line": ["S"], "S_line_raw": ["S"], "S_line_free": ["S", "S_line"], "S_line_pairs": ["S", "S_line"], "L_line": ["L"], "L_line_pairs": ["L"],
        "S_full": ["S", "S_line"], "S_node": ["S"], "S_full_node": ["S", "S_line_pairs"], "L_full_node": ["L", "L_line_pairs"],
        "S_nb": ["S"], "S_gen": ["S", "S_nb"], "S_gen0": ["S", "S_gen"], "S_nb_col": ["S"], "L_nb": ["L"], "S_line_nb": ["S", "S_line_pairs"]}
SMALL = 5000  # training rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="e1 results; add b1 or b2 results to see the distance to CatBoost")
    df = A.load(ap.parse_args().paths)
    rows = {r["name"]: 0.6 * r["n"] for r in json.loads((Path(__file__).parent / "splits.json").read_text())}
    print("tables", df.dataset.nunique(), "cells", df[df.arm == "S"].groupby(["dataset", "seed"]).ngroups)
    line = lambda ref, r: f"    vs {ref:<13}{r['mean']:+7.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] better on {r['win']:.0%} of {r['n']}, seeds {r['seeds']}, worst table {r['worst']:+.1f}"
    tables = set(df.dataset)
    regression = set(df.dataset[df.task == "regression"])
    small = {t for t in tables if rows.get(t, SMALL) < SMALL}
    for arm, refs in REFS.items():
        r = compare(df, arm, refs[0])
        print(f"{'PASS' if passes(r) else '  no'} {arm}", *(line(ref, compare(df, arm, ref)) for ref in refs), sep="\n")
        for name, keep in (("regression", regression), ("classes", tables - regression), ("small", small), ("large", tables - small)):
            if keep:
                print(line(name, compare(df, arm, refs[0], keep)))
    print("starting models alone, for reading only")
    for arm in ("nb_alone", "gen_alone"):
        print(line("S", compare(df, arm, "S")).replace("vs S", f"{arm} vs S"))
    if {"cat_default", "cat_td"} <= set(df.arm):
        df = A.race(df, "cats_race", ["cat_default", "cat_td"])
        for arm in ("S", "L", *REFS):
            print(f"  {arm:<13}", line("cats_race", compare(df, arm, "cats_race")).strip())


if __name__ == "__main__":
    main()
